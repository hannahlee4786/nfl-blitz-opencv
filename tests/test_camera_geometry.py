import cv2
import numpy as np
import pytest

from camera_reconstruction.geometry import (
    camera_matrix,
    find_up_sign,
    fit_pose,
    fit_shared_focal,
    focal_from_fov,
    fov_from_focal,
    parameters_to_pose,
    pose_homography,
    pose_to_parameters,
)


FRAME_SIZE = (1280, 720)
PRINCIPAL_POINT = (639.5, 359.5)
FOCAL = 1100.0


def _homography(parameters, up_sign=1.0, focal=FOCAL):
    rotation, translation = parameters_to_pose(np.asarray(parameters), up_sign)
    return pose_homography(
        camera_matrix(focal, PRINCIPAL_POINT), rotation, translation
    )


def _angle_difference(first, second):
    return (np.asarray(first) - np.asarray(second) + 180.0) % 360.0 - 180.0


@pytest.mark.parametrize("up_sign", [1.0, -1.0])
def test_camera_parameters_round_trip_through_a_proper_rotation(up_sign):
    parameters = np.array((80.0, 26.0, 16.0, 175.0, 27.0, 0.8))

    rotation, translation = parameters_to_pose(parameters, up_sign)
    recovered = pose_to_parameters(rotation, translation, up_sign)

    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert np.allclose(recovered, parameters, atol=1e-10)
    assert find_up_sign(rotation, translation) == up_sign


def test_planar_pose_fit_recovers_known_camera_location_and_angles():
    truth = np.array((80.0, 26.0, 16.0, 175.0, 27.0, 0.8))
    matrix = camera_matrix(FOCAL, PRINCIPAL_POINT)

    result = fit_pose(_homography(truth), matrix, FRAME_SIZE)

    assert result is not None
    rvec, tvec, error = result
    recovered = pose_to_parameters(cv2.Rodrigues(rvec)[0], tvec, 1.0)
    assert error < 1e-3
    assert np.allclose(recovered[:3], truth[:3], atol=1e-3)
    assert _angle_difference(recovered[3], truth[3]) == pytest.approx(0.0, abs=1e-3)
    assert np.allclose(recovered[4:], truth[4:], atol=1e-3)


def test_shared_focal_fit_recovers_known_lens():
    homographies = np.stack(
        [
            _homography((80.0, 26.0, 16.0, 175.0, 27.0, 0.0)),
            _homography((70.0, 20.0, 13.0, 165.0, 24.0, 0.3)),
            _homography((90.0, 32.0, 18.0, -175.0, 30.0, -0.5)),
        ]
    )

    focal, rms = fit_shared_focal(
        homographies, FRAME_SIZE, PRINCIPAL_POINT, initial_focal=800.0
    )

    assert focal == pytest.approx(FOCAL, rel=1e-3)
    assert rms < 0.01


def test_pose_fit_returns_none_when_too_little_field_is_visible():
    moved_offscreen = np.array(
        ((1.0, 0.0, 20 * FRAME_SIZE[0]), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ) @ _homography((80.0, 26.0, 16.0, 175.0, 27.0, 0.0))

    assert fit_pose(
        moved_offscreen,
        camera_matrix(FOCAL, PRINCIPAL_POINT),
        FRAME_SIZE,
    ) is None


def test_focal_and_horizontal_field_of_view_convert_both_ways():
    assert fov_from_focal(focal_from_fov(46.0, 962.0), 962.0) == pytest.approx(46.0)
