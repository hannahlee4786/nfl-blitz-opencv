import numpy as np
import pytest

from camera_reconstruction.cache import WORLD_TO_FIELD
from camera_reconstruction.geometry import (
    camera_matrix,
    parameters_to_pose,
    pose_homography,
)
from camera_reconstruction.solve import _smooth_parameters, solve_camera_sequence
from camera_reconstruction.types import FieldCache


FRAME_SIZE = (1280, 720)
ACTIVE_AREA = (159, 1121)
PRINCIPAL_POINT = (639.5, 359.5)
FOCAL = 1100.0
FIELD_TO_WORLD = np.linalg.inv(WORLD_TO_FIELD)


def _homography(parameters, focal=FOCAL):
    rotation, translation = parameters_to_pose(np.asarray(parameters), 1.0)
    return pose_homography(
        camera_matrix(focal, PRINCIPAL_POINT), rotation, translation
    )


def _cache_from_field_homographies(homographies, statuses):
    image_to_world = np.stack(
        [FIELD_TO_WORLD @ np.linalg.inv(homography) for homography in homographies]
    )
    image_to_world.setflags(write=False)
    return FieldCache(image_to_world, tuple(statuses))


def _path(count, focals=None):
    parameters = np.asarray(
        [
            (83.0 - 0.3 * frame, 26.0 + 0.08 * frame, 16.0, 175.0 + 0.4 * frame, 27.0, 0.2)
            for frame in range(count)
        ]
    )
    parameters[:, 3] = (parameters[:, 3] + 180.0) % 360.0 - 180.0
    if focals is None:
        focals = np.full(count, FOCAL)
    homographies = np.stack(
        [_homography(parameters[index], focals[index]) for index in range(count)]
    )
    return parameters, homographies


def _angle_difference(first, second):
    return (np.asarray(first) - np.asarray(second) + 180.0) % 360.0 - 180.0


def test_recovers_fixed_lens_physical_path_and_goal_line_coordinates():
    truth, homographies = _path(25)
    cache = _cache_from_field_homographies(homographies, ["chained"] * 25)

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)

    assert not result.lens_changes
    assert len(result.frames) == 25
    assert result.frames[0].camera_x_yd == pytest.approx(truth[0, 0] - 10.0, abs=0.08)
    assert result.frames[0].camera_y_yd == pytest.approx(truth[0, 1], abs=0.08)
    assert result.frames[0].camera_height_yd == pytest.approx(truth[0, 2], abs=0.08)
    assert result.frames[0].focal_px == pytest.approx(FOCAL, rel=2e-3)
    assert result.frames[0].source == "measured"
    assert result.frames[0].status == "reliable"
    assert max(frame.reprojection_error_px for frame in result.frames) < 0.02
    assert np.allclose(
        _angle_difference(
            [frame.pan_deg for frame in result.frames], truth[:, 3]
        ),
        0.0,
        atol=0.08,
    )


def test_fills_stale_gap_from_neighboring_measured_poses():
    truth, homographies = _path(25)
    statuses = ["chained"] * 25
    statuses[10:15] = ["stale"] * 5
    cache = _cache_from_field_homographies(homographies, statuses)

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)

    assert [frame.source for frame in result.frames[10:15]] == ["filled"] * 5
    assert [frame.status for frame in result.frames[10:15]] == ["uncertain"] * 5
    assert np.allclose(
        [frame.camera_x_yd for frame in result.frames[10:15]],
        truth[10:15, 0] - 10.0,
        atol=0.1,
    )


def test_rejects_sequence_with_no_measured_field_frames():
    _, homographies = _path(5)
    cache = _cache_from_field_homographies(homographies, ["stale"] * 5)

    with pytest.raises(RuntimeError, match="trusted|measured"):
        solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)


def test_rejects_physically_impossible_camera_before_smoothing():
    _, homographies = _path(25)
    homographies[12] = _homography((800.0, 26.0, 16.0, 175.0, 27.0, 0.0))
    cache = _cache_from_field_homographies(homographies, ["chained"] * 25)

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)

    assert result.frames[12].source == "rejected"
    assert result.frames[12].status == "uncertain"
    assert -130.0 <= result.frames[12].camera_x_yd <= 230.0


def test_rejects_single_frame_camera_jump_that_is_still_inside_bounds():
    _, homographies = _path(25)
    homographies[12] = _homography((120.0, 26.0, 16.0, 175.0, 27.0, 0.0))
    cache = _cache_from_field_homographies(homographies, ["chained"] * 25)

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)

    assert result.frames[12].source == "rejected"
    assert abs(result.frames[12].camera_x_yd - result.frames[11].camera_x_yd) < 2.0


def test_lost_tail_coasts_for_ten_frames_then_holds():
    _, homographies = _path(40)
    statuses = ["chained"] * 20 + ["stale"] * 20
    cache = _cache_from_field_homographies(homographies, statuses)

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)
    xyz = np.asarray(
        [
            (frame.camera_x_yd, frame.camera_y_yd, frame.camera_height_yd)
            for frame in result.frames
        ]
    )

    assert not np.allclose(xyz[20], xyz[19])
    assert np.allclose(xyz[30:], xyz[29])


def test_single_accepted_pose_holds_stationary_through_stale_frames():
    _, homographies = _path(4)
    cache = _cache_from_field_homographies(
        homographies,
        ["fresh", "stale", "stale", "stale"],
    )

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)
    parameters = np.asarray(
        [
            (
                frame.camera_x_yd,
                frame.camera_y_yd,
                frame.camera_height_yd,
                frame.pan_deg,
                frame.tilt_deg,
                frame.roll_deg,
            )
            for frame in result.frames
        ]
    )

    assert np.allclose(parameters, parameters[0], atol=1e-8)
    assert [frame.source for frame in result.frames] == [
        "measured",
        "filled",
        "filled",
        "filled",
    ]


def test_smoothed_and_coasted_poses_remain_inside_physical_bounds():
    count = 20
    raw = np.zeros((count, 6), dtype=np.float64)
    raw[0] = (190.0, 26.0, 100.0, 175.0, 1.0, 0.0)
    raw[1] = (210.0, 26.0, 100.0, 175.0, 89.0, 0.0)
    accepted = np.zeros(count, dtype=bool)
    accepted[:2] = True

    smoothed = _smooth_parameters(raw, accepted)

    assert np.all((-120.0 <= smoothed[:, 0]) & (smoothed[:, 0] <= 240.0))
    assert np.all((0.5 <= smoothed[:, 2]) & (smoothed[:, 2] <= 150.0))
    assert np.all((1.0 <= smoothed[:, 4]) & (smoothed[:, 4] <= 89.0))


def test_detects_gradual_lens_zoom():
    focals = np.linspace(800.0, 1000.0, 90)
    _, homographies = _path(90, focals=focals)
    cache = _cache_from_field_homographies(homographies, ["chained"] * 90)

    result = solve_camera_sequence(cache, FRAME_SIZE, 30.0, ACTIVE_AREA)

    solved = np.asarray([frame.focal_px for frame in result.frames])
    assert result.lens_changes
    assert np.allclose(solved[15:75], focals[15:75], rtol=0.015)
    assert result.frames[0].fov_deg > result.frames[-1].fov_deg
