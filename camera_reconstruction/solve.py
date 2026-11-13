"""Solve and stabilize a physical virtual-camera path from field tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .cache import world_to_field_homographies
from .geometry import (
    camera_matrix,
    find_up_sign,
    fit_pose,
    fit_shared_focal,
    focal_from_fov,
    fov_from_focal,
    pose_to_parameters,
)
from .types import FieldCache

INITIAL_FOV_DEG = 46.0
FOCAL_WINDOW = 30
ZOOM_IMPROVEMENT = 0.30
SMOOTHING = 2.0
COAST_FRAMES = 10
MAX_STEP_YARDS = 25.0
# A field fit that no pinhole camera reproduces this closely, as a share of the
# picture width, is a lost field rather than a measurement. On Clips 1, 2 and 4
# good fits stay under 0.8% (about 10 px of 1356) and broken ones start at 1.2%.
MAX_REPROJECTION_SHARE = 0.01

# Deliberately generous limits: these reject numerical decompositions, not
# unusual but possible game-camera moves around a 120 x 53.333 yard field.
X_LIMITS = (-120.0, 240.0)
Y_LIMITS = (-120.0, 173.333)
HEIGHT_LIMITS = (0.5, 150.0)
TILT_LIMITS = (1.0, 89.0)
MAX_ABS_ROLL = 45.0


@dataclass(frozen=True)
class CameraPoseFrame:
    frame_index: int
    time_s: float
    camera_x_yd: float
    camera_y_yd: float
    camera_height_yd: float
    pan_deg: float
    tilt_deg: float
    roll_deg: float
    focal_px: float
    fov_deg: float
    target_x_yd: float
    target_y_yd: float
    confidence: float
    source: Literal["measured", "filled", "rejected"]
    status: Literal["reliable", "uncertain"]
    field_status: Literal["fresh", "chained", "stale"]
    reprojection_error_px: float | None


@dataclass(frozen=True)
class CameraSequence:
    frames: tuple[CameraPoseFrame, ...]
    frame_size: tuple[int, int]
    fps: float
    principal_point: tuple[float, float]
    up_sign: int
    lens_changes: bool


def _smooth_series(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    strength: float = SMOOTHING,
) -> NDArray[np.float64]:
    count = len(values)
    if count < 3:
        if weights.sum() == 0:
            return np.asarray(values, dtype=np.float64)
        return np.interp(
            np.arange(count), np.flatnonzero(weights), np.asarray(values)[weights > 0]
        )
    second_difference = np.diff(np.eye(count), 2, axis=0)
    system = np.diag(weights) + strength * second_difference.T @ second_difference
    return np.linalg.solve(system, weights * np.asarray(values, dtype=np.float64))


def _fit_focals(
    homographies: NDArray[np.float64],
    measured: NDArray[np.bool_],
    frame_size: tuple[int, int],
    principal_point: tuple[float, float],
    picture_width: float,
) -> tuple[NDArray[np.float64], bool]:
    trusted = np.flatnonzero(measured)
    shared, _ = fit_shared_focal(
        homographies[trusted],
        frame_size,
        principal_point,
        focal_from_fov(INITIAL_FOV_DEG, picture_width),
    )
    centers: list[float] = []
    window_focals: list[float] = []
    for start in range(0, len(homographies), FOCAL_WINDOW):
        frames = trusted[(trusted >= start) & (trusted < start + FOCAL_WINDOW)]
        if len(frames) < 5:
            continue
        fitted, _ = fit_shared_focal(
            homographies[frames], frame_size, principal_point, shared
        )
        centers.append(float(frames.mean()))
        window_focals.append(fitted)
    shared_values = np.full(len(homographies), shared)
    if len(window_focals) < 2:
        return shared_values, False
    varying = np.interp(np.arange(len(homographies)), centers, window_focals)

    def rms(focals: NDArray[np.float64]) -> float:
        errors = []
        for frame in trusted:
            pose = fit_pose(
                homographies[frame],
                camera_matrix(focals[frame], principal_point),
                frame_size,
            )
            if pose is not None:
                errors.append(pose[2])
        return float(np.sqrt(np.mean(np.square(errors)))) if errors else math.inf

    if rms(varying) >= (1.0 - ZOOM_IMPROVEMENT) * rms(shared_values):
        return shared_values, False
    return _smooth_series(varying, np.ones(len(varying))), True


def _fit_poses(
    homographies: NDArray[np.float64],
    frames: NDArray[np.int64],
    focals: NDArray[np.float64],
    principal_point: tuple[float, float],
    frame_size: tuple[int, int],
) -> tuple[list[tuple[NDArray[np.float64], NDArray[np.float64]] | None], NDArray[np.float64]]:
    count = len(homographies)
    errors = np.full(count, np.nan)
    poses: list[tuple[NDArray[np.float64], NDArray[np.float64]] | None] = [None] * count
    for frame in frames:
        pose = fit_pose(
            homographies[frame],
            camera_matrix(focals[frame], principal_point),
            frame_size,
        )
        if pose is None:
            continue
        rvec, translation, errors[frame] = pose
        poses[frame] = (cv2.Rodrigues(rvec)[0], translation)
    return poses, errors


def _physically_plausible(parameters: NDArray[np.float64]) -> bool:
    x, y, height, _pan, tilt, roll = parameters
    return bool(
        np.isfinite(parameters).all()
        and X_LIMITS[0] <= x <= X_LIMITS[1]
        and Y_LIMITS[0] <= y <= Y_LIMITS[1]
        and HEIGHT_LIMITS[0] <= height <= HEIGHT_LIMITS[1]
        and TILT_LIMITS[0] <= tilt <= TILT_LIMITS[1]
        and abs(roll) <= MAX_ABS_ROLL
    )


def _validate_temporal_path(
    parameters: NDArray[np.float64],
    valid: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    accepted = valid.copy()
    last_frame: int | None = None
    for frame in np.flatnonzero(valid):
        if last_frame is not None:
            gap = frame - last_frame
            distance = float(np.linalg.norm(parameters[frame, :3] - parameters[last_frame, :3]))
            if distance > MAX_STEP_YARDS * gap:
                accepted[frame] = False
                continue
        last_frame = int(frame)
    return accepted


def _hold_edge(
    parameters: NDArray[np.float64],
    trusted: int,
    step: int,
) -> None:
    held = trusted
    frame = trusted + step
    while 0 <= frame < len(parameters) and abs(frame - trusted) <= COAST_FRAMES:
        if not _physically_plausible(parameters[frame]):
            break
        held = frame
        frame += step
    if step > 0:
        parameters[held + 1 :] = parameters[held]
    else:
        parameters[:held] = parameters[held]


def _smooth_parameters(
    raw: NDArray[np.float64],
    accepted: NDArray[np.bool_],
) -> NDArray[np.float64]:
    trusted = np.flatnonzero(accepted)
    if len(trusted) == 1:
        return np.repeat(raw[trusted], len(raw), axis=0)

    weights = accepted.astype(np.float64)
    smoothed = np.zeros_like(raw)
    for column in range(raw.shape[1]):
        values = raw[:, column].copy()
        if column == 3:
            values[accepted] = np.degrees(
                np.unwrap(np.radians(values[accepted]))
            )
        smoothed[:, column] = _smooth_series(
            np.where(accepted, values, 0.0), weights
        )
    smoothed[:, 3] = (smoothed[:, 3] + 180.0) % 360.0 - 180.0
    _hold_edge(smoothed, int(trusted[-1]), 1)
    _hold_edge(smoothed, int(trusted[0]), -1)
    smoothed[:, 0] = np.clip(smoothed[:, 0], *X_LIMITS)
    smoothed[:, 1] = np.clip(smoothed[:, 1], *Y_LIMITS)
    smoothed[:, 2] = np.clip(smoothed[:, 2], *HEIGHT_LIMITS)
    smoothed[:, 4] = np.clip(smoothed[:, 4], *TILT_LIMITS)
    smoothed[:, 5] = np.clip(smoothed[:, 5], -MAX_ABS_ROLL, MAX_ABS_ROLL)
    return smoothed


def solve_camera_sequence(
    cache: FieldCache,
    frame_size: tuple[int, int],
    fps: float,
    active_area: tuple[int, int],
) -> CameraSequence:
    """Solve physical virtual-camera coordinates for every cached frame."""

    if fps <= 0.0:
        raise ValueError("Camera reconstruction requires a positive frame rate.")
    width, height = frame_size
    left, right = active_area
    if width <= 0 or height <= 0 or not (0 <= left < right <= width):
        raise ValueError("Invalid frame size or active picture area.")
    if not cache.statuses:
        raise ValueError("Camera reconstruction requires at least one frame.")

    homographies = world_to_field_homographies(cache)
    measured = np.asarray(
        [status in ("fresh", "chained") for status in cache.statuses], dtype=bool
    )
    if not measured.any():
        raise RuntimeError("No trusted measured field frame is available for camera solving.")

    principal_point = ((left + right) / 2.0 - 0.5, height / 2.0 - 0.5)
    picture_width = float(right - left)
    focals, lens_changes = _fit_focals(
        homographies, measured, frame_size, principal_point, picture_width
    )

    count = len(homographies)
    raw = np.zeros((count, 6), dtype=np.float64)
    fit_frames = np.flatnonzero(measured)
    poses, errors = _fit_poses(homographies, fit_frames, focals, principal_point, frame_size)
    with np.errstate(invalid="ignore"):
        explained = errors <= MAX_REPROJECTION_SHARE * picture_width
    if explained.any() and not explained[measured].all():
        # Broken fits must not steer the lens the good frames are solved with.
        focals, lens_changes = _fit_focals(
            homographies, explained, frame_size, principal_point, picture_width
        )
        poses, errors = _fit_poses(homographies, fit_frames, focals, principal_point, frame_size)

    pose_indices = [index for index in np.flatnonzero(explained) if poses[index] is not None]
    if not pose_indices:
        raise RuntimeError("No measured field frame produced a usable camera pose.")
    signs = [find_up_sign(*poses[index]) for index in pose_indices]  # type: ignore[arg-type]
    up_sign = 1.0 if np.mean(signs) >= 0.0 else -1.0
    raw_valid = np.zeros(count, dtype=bool)
    for frame in pose_indices:
        raw[frame] = pose_to_parameters(*poses[frame], up_sign)  # type: ignore[arg-type]
        raw_valid[frame] = _physically_plausible(raw[frame])
    accepted = _validate_temporal_path(raw, raw_valid)
    if not accepted.any():
        raise RuntimeError("Every measured camera pose was physically implausible.")

    parameters = _smooth_parameters(raw, accepted)
    records = []
    for frame, field_status in enumerate(cache.statuses):
        if accepted[frame]:
            source: Literal["measured", "filled", "rejected"] = "measured"
        elif measured[frame]:
            source = "rejected"
        else:
            source = "filled"
        x, y, camera_height, pan, tilt, roll = parameters[frame]
        reach = camera_height / np.tan(np.radians(tilt))
        target_x = x + reach * np.cos(np.radians(pan))
        target_y = y + reach * np.sin(np.radians(pan))
        error = None if not np.isfinite(errors[frame]) else float(errors[frame])
        base_confidence = 1.0 if field_status == "fresh" else 0.9
        confidence = (
            base_confidence * math.exp(-(error or 0.0) / 10.0)
            if source == "measured"
            else 0.0
        )
        records.append(
            CameraPoseFrame(
                frame_index=frame,
                time_s=float(frame / fps),
                camera_x_yd=float(x - 10.0),
                camera_y_yd=float(y),
                camera_height_yd=float(camera_height),
                pan_deg=float(pan),
                tilt_deg=float(tilt),
                roll_deg=float(roll),
                focal_px=float(focals[frame]),
                fov_deg=fov_from_focal(float(focals[frame]), picture_width),
                target_x_yd=float(target_x - 10.0),
                target_y_yd=float(target_y),
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                source=source,
                status="reliable" if source == "measured" else "uncertain",
                field_status=field_status,  # type: ignore[arg-type]
                reprojection_error_px=error,
            )
        )
    return CameraSequence(
        frames=tuple(records),
        frame_size=frame_size,
        fps=float(fps),
        principal_point=principal_point,
        up_sign=1 if up_sign > 0 else -1,
        lens_changes=lens_changes,
    )
