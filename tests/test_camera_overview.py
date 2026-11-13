import numpy as np
import pytest

from camera_reconstruction.overview import (
    BACKGROUND_COLOR,
    CAMERA_COLOR,
    FIELD_COLOR,
    PATH_COLOR,
    VIEW_COLOR,
    _project,
    build_camera_overview,
    ground_points_in_view,
    render_camera_panel,
)
from camera_reconstruction.geometry import parameters_to_pose
from camera_reconstruction.solve import CameraPoseFrame, CameraSequence


def _frame(index, x, *, source="measured", status="reliable"):
    return CameraPoseFrame(
        frame_index=index,
        time_s=index / 30.0,
        camera_x_yd=x,
        camera_y_yd=26.0,
        camera_height_yd=16.0,
        pan_deg=175.0,
        tilt_deg=27.0,
        roll_deg=0.2,
        focal_px=1100.0,
        fov_deg=47.2,
        target_x_yd=x - 31.0,
        target_y_yd=28.7,
        confidence=0.9 if source == "measured" else 0.0,
        source=source,
        status=status,
        field_status="chained" if source == "measured" else "stale",
        reprojection_error_px=0.25 if source == "measured" else None,
    )


def _sequence(frames, *, up_sign=1):
    return CameraSequence(
        frames=tuple(frames),
        frame_size=(1280, 720),
        fps=30.0,
        principal_point=(639.5, 359.5),
        up_sign=up_sign,
        lens_changes=False,
    )


def test_panel_draws_fixed_field_camera_footprint_path_and_coordinate_label():
    sequence = _sequence((_frame(0, 73.0), _frame(1, 68.0)))
    overview = build_camera_overview(sequence, size=(640, 480))

    first = render_camera_panel(overview, 0)
    second = render_camera_panel(overview, 1)

    assert first.shape == (480, 640, 3)
    assert np.count_nonzero(np.all(overview.field_image == FIELD_COLOR, axis=2)) > 5_000
    assert np.any(np.all(first == VIEW_COLOR, axis=2))
    assert np.any(np.all(first == CAMERA_COLOR, axis=2))
    assert np.any(np.all(second == PATH_COLOR, axis=2))
    assert np.count_nonzero(np.all(first[:90, :500] == (0, 0, 0), axis=2)) > 1_000
    assert not np.array_equal(first, second)


def test_rejected_extreme_pose_cannot_zoom_field_out_of_overview():
    sequence = _sequence(
        (
            _frame(0, 73.0),
            _frame(1, 8_000.0, source="rejected", status="uncertain"),
            _frame(2, 68.0),
        )
    )

    overview = build_camera_overview(sequence, size=(640, 480))
    rejected_panel = render_camera_panel(overview, 1)

    assert np.count_nonzero(np.all(overview.field_image == FIELD_COLOR, axis=2)) > 5_000
    assert np.count_nonzero(np.all(rejected_panel == BACKGROUND_COLOR, axis=2)) < 640 * 480 * 0.8
    assert np.isfinite(overview.camera_centers).all()
    assert np.max(np.abs(overview.camera_centers[:, :2])) < 300.0


def test_mirrored_pose_is_displayed_above_the_field():
    sequence = _sequence((_frame(0, 73.0),), up_sign=-1)

    overview = build_camera_overview(sequence, size=(640, 480))
    panel = render_camera_panel(overview, 0)

    assert overview.camera_centers[0, 2] == pytest.approx(16.0, abs=1e-8)
    assert np.any(np.all(panel == CAMERA_COLOR, axis=2))


def test_players_are_drawn_on_the_field_in_their_team_color():
    overview = build_camera_overview(_sequence((_frame(0, 73.0),)), size=(640, 360))
    color = (0, 0, 255)
    x, y = 60.0, 26.0

    bare = render_camera_panel(overview, 0)
    panel = render_camera_panel(overview, 0, [(x, y, color)])

    pixels, _ = _project(overview.projection, np.asarray([(x, y, 0.0)]))
    column, row = np.round(pixels[0]).astype(int)
    assert tuple(panel[row, column]) == color
    assert tuple(bare[row, column]) != color


def test_no_players_leaves_the_panel_unchanged():
    overview = build_camera_overview(_sequence((_frame(0, 73.0),)), size=(640, 360))

    assert np.array_equal(
        render_camera_panel(overview, 0),
        render_camera_panel(overview, 0, []),
    )


def test_player_outside_the_projection_does_not_break_the_panel():
    overview = build_camera_overview(_sequence((_frame(0, 73.0),)), size=(640, 360))
    eye = overview.projection[2]

    panel = render_camera_panel(overview, 0, [(eye[0], eye[1], (0, 0, 255))])

    assert panel.shape == (360, 640, 3)


def test_ground_points_in_view_follow_the_camera_picture():
    sequence = _sequence((_frame(0, 73.0),))
    frame = sequence.frames[0]
    target = (frame.target_x_yd, frame.target_y_yd)
    behind = (frame.camera_x_yd + 30.0, frame.camera_y_yd)
    far_to_one_side = (frame.target_x_yd, frame.target_y_yd + 200.0)

    in_view = ground_points_in_view(sequence, 0, [target, behind, far_to_one_side])

    assert in_view.tolist() == [True, False, False]


def test_ground_points_in_view_accepts_a_frame_with_no_players():
    assert ground_points_in_view(_sequence((_frame(0, 73.0),)), 0, []).tolist() == []


def _handedness(points):
    first, second, third = np.asarray(points, dtype=float)
    return np.sign(np.cross(second - first, third - first))


@pytest.mark.parametrize("up_sign", [1, -1])
def test_panel_shows_the_field_with_the_same_handedness_as_the_gameplay(up_sign):
    sequence = _sequence((_frame(0, 73.0),), up_sign=up_sign)
    overview = build_camera_overview(sequence, size=(640, 480))
    triangle = np.asarray(((60.0, 20.0, 0.0), (50.0, 20.0, 0.0), (55.0, 35.0, 0.0)))
    frame = sequence.frames[0]

    rotation, translation = parameters_to_pose(
        np.asarray(
            (frame.camera_x_yd + 10.0, frame.camera_y_yd, frame.camera_height_yd,
             frame.pan_deg, frame.tilt_deg, frame.roll_deg)
        ),
        float(up_sign),
    )
    gameplay = (rotation @ triangle.T).T + translation
    panel, _in_front = _project(overview.projection, triangle)

    assert _handedness(panel) == _handedness(gameplay[:, :2] / gameplay[:, 2:3])
