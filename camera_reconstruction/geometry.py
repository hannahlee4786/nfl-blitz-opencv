"""Pinhole geometry for turning field homographies into virtual cameras."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

FIELD_LENGTH = 120.0
FIELD_WIDTH = 53.333
MIN_GRID_POINTS = 8

GRID_POINTS = np.asarray(
    [
        (x, y)
        for x in np.arange(0.0, FIELD_LENGTH + 0.1, 5.0)
        for y in np.linspace(0.0, FIELD_WIDTH, 11)
    ],
    dtype=np.float64,
)

FOCAL_ONLY_FLAGS = (
    cv2.CALIB_USE_INTRINSIC_GUESS
    | cv2.CALIB_FIX_PRINCIPAL_POINT
    | cv2.CALIB_FIX_ASPECT_RATIO
    | cv2.CALIB_ZERO_TANGENT_DIST
    | cv2.CALIB_FIX_K1
    | cv2.CALIB_FIX_K2
    | cv2.CALIB_FIX_K3
)


def fov_from_focal(focal: float, picture_width: float) -> float:
    """Return horizontal field of view in degrees."""

    return float(np.degrees(2.0 * np.arctan(picture_width / (2.0 * focal))))


def focal_from_fov(fov: float, picture_width: float) -> float:
    """Return focal length in pixels for a horizontal field of view."""

    return float(picture_width / (2.0 * np.tan(np.radians(fov) / 2.0)))


def camera_matrix(
    focal: float,
    principal_point: tuple[float, float],
) -> NDArray[np.float64]:
    cx, cy = principal_point
    return np.asarray(((focal, 0.0, cx), (0.0, focal, cy), (0.0, 0.0, 1.0)))


def visible_grid_points(
    homography: NDArray[np.float64],
    frame_size: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return full-field samples whose homographic images are on screen."""

    width, height = frame_size
    projected = np.column_stack((GRID_POINTS, np.ones(len(GRID_POINTS)))) @ homography.T
    image_center = np.asarray((width / 2.0, height / 2.0, 1.0))
    center_on_field = np.linalg.inv(homography) @ image_center
    center_on_field /= center_on_field[2]
    front_sign = np.sign((homography @ center_on_field)[2])
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = projected[:, :2] / projected[:, 2:3]
    visible = (
        np.isfinite(pixels).all(axis=1)
        & (projected[:, 2] * front_sign > 0.0)
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    return GRID_POINTS[visible], pixels[visible]


def _object_points(field_points: NDArray[np.float64]) -> NDArray[np.float32]:
    return np.column_stack((field_points, np.zeros(len(field_points)))).astype(np.float32)


def fit_shared_focal(
    homographies: NDArray[np.float64],
    frame_size: tuple[int, int],
    principal_point: tuple[float, float],
    initial_focal: float,
) -> tuple[float, float]:
    """Fit one focal length to every homography that shows enough field."""

    objects: list[NDArray[np.float32]] = []
    images: list[NDArray[np.float32]] = []
    for homography in np.asarray(homographies, dtype=np.float64):
        field_points, screen_points = visible_grid_points(homography, frame_size)
        if len(field_points) < MIN_GRID_POINTS:
            continue
        objects.append(_object_points(field_points))
        images.append(screen_points.astype(np.float32))
    if not objects:
        raise ValueError("No homography shows enough of the field to fit a lens.")
    rms, intrinsics, _, _, _ = cv2.calibrateCamera(
        objects,
        images,
        frame_size,
        camera_matrix(initial_focal, principal_point),
        np.zeros(5),
        flags=FOCAL_ONLY_FLAGS,
    )
    return float(intrinsics[0, 0]), float(rms)


def fit_pose(
    homography: NDArray[np.float64],
    intrinsics: NDArray[np.float64],
    frame_size: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float] | None:
    """Fit a planar camera pose and RMS reprojection error."""

    field_points, screen_points = visible_grid_points(homography, frame_size)
    if len(field_points) < MIN_GRID_POINTS:
        return None
    objects = _object_points(field_points)
    images = screen_points.astype(np.float32)
    success, rvec, tvec = cv2.solvePnP(
        objects,
        images,
        intrinsics,
        None,
        flags=cv2.SOLVEPNP_IPPE,
    )
    if not success:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(objects, images, intrinsics, None, rvec, tvec)
    projected, _ = cv2.projectPoints(objects, rvec, tvec, intrinsics, None)
    error = float(
        np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - images) ** 2, axis=1)))
    )
    return rvec.reshape(3), tvec.reshape(3), error


def camera_center(
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> NDArray[np.float64]:
    return -rotation.T @ translation


def find_up_sign(
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> float:
    return 1.0 if camera_center(rotation, translation)[2] > 0.0 else -1.0


def pose_to_parameters(
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
    up_sign: float,
) -> NDArray[np.float64]:
    """Return camera x, y, height, pan, tilt, and roll."""

    down = np.asarray((0.0, 0.0, -up_sign))
    right, image_down, forward = rotation
    x, y, z = camera_center(rotation, translation)
    pan = np.degrees(np.arctan2(forward[1], forward[0]))
    tilt = np.degrees(np.arcsin(np.clip(forward @ down, -1.0, 1.0)))
    roll = np.degrees(np.arctan2(right @ down, image_down @ down))
    return np.asarray((x, y, up_sign * z, pan, tilt, roll), dtype=np.float64)


def parameters_to_pose(
    parameters: NDArray[np.float64],
    up_sign: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert x/y/height/pan/tilt/roll into world-to-camera pose."""

    x, y, height, pan_deg, tilt_deg, roll_deg = np.asarray(parameters, dtype=float)
    pan, tilt, roll = np.radians((pan_deg, tilt_deg, roll_deg))
    down = np.asarray((0.0, 0.0, -up_sign))
    forward = np.asarray(
        (
            np.cos(tilt) * np.cos(pan),
            np.cos(tilt) * np.sin(pan),
            0.0,
        )
    ) + np.sin(tilt) * down
    level_down = down - (down @ forward) * forward
    level_down /= np.linalg.norm(level_down)
    level_right = np.cross(level_down, forward)
    right = np.cos(roll) * level_right + np.sin(roll) * level_down
    image_down = -np.sin(roll) * level_right + np.cos(roll) * level_down
    rotation = np.asarray((right, image_down, forward))
    center = np.asarray((x, y, up_sign * height))
    return rotation, -rotation @ center


def pose_homography(
    intrinsics: NDArray[np.float64],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project the z=0 field plane into the image."""

    homography = intrinsics @ np.column_stack(
        (rotation[:, 0], rotation[:, 1], translation)
    )
    return homography / homography[2, 2]
