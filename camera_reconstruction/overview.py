"""Render a fixed, behind-the-camera overview of solved camera motion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .geometry import camera_center, camera_matrix, parameters_to_pose
from .solve import CameraSequence

FIELD_LENGTH = 120.0
FIELD_WIDTH = 53.333
UPPER_NUMBER_Y = 14.24
LOWER_NUMBER_Y = FIELD_WIDTH - UPPER_NUMBER_Y
SURROUND = 15.0
MAX_VIEW_DISTANCE = 120.0

BACKGROUND_COLOR = (30, 30, 30)
SURROUND_COLOR = (40, 55, 40)
FIELD_COLOR = (45, 100, 45)
END_ZONE_COLOR = (35, 75, 35)
LINE_COLOR = (225, 225, 225)
CAMERA_COLOR = (255, 210, 0)
UNCERTAIN_CAMERA_COLOR = (155, 155, 155)
VIEW_COLOR = (60, 190, 255)
PATH_COLOR = (255, 0, 255)
SHADOW_COLOR = (25, 60, 25)
WARNING_COLOR = (255, 180, 35)
PLAYER_OUTLINE_COLOR = (0, 0, 0)
# Slack around the picture edge, as a share of its width, so a foot on the edge
# still counts when the camera fit is a few pixels off.
IN_VIEW_MARGIN = 0.02

Projection = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class CameraOverview:
    sequence: CameraSequence
    size: tuple[int, int]
    parameters: NDArray[np.float64]
    matrices: tuple[NDArray[np.float64], ...]
    rotations: NDArray[np.float64]
    translations: NDArray[np.float64]
    camera_centers: NDArray[np.float64]
    shadows: NDArray[np.float64]
    views: tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...]
    projection: Projection
    field_image: NDArray[np.uint8]
    camera_size: float


def _frame_parameters(sequence: CameraSequence) -> NDArray[np.float64]:
    values = np.asarray(
        [
            (
                frame.camera_x_yd + 10.0,
                frame.camera_y_yd,
                frame.camera_height_yd,
                frame.pan_deg,
                frame.tilt_deg,
                frame.roll_deg,
            )
            for frame in sequence.frames
        ],
        dtype=np.float64,
    )
    valid = (
        np.isfinite(values).all(axis=1)
        & (values[:, 0] >= -120.0)
        & (values[:, 0] <= 240.0)
        & (values[:, 1] >= -120.0)
        & (values[:, 1] <= 173.333)
        & (values[:, 2] > 0.0)
        & (values[:, 2] <= 150.0)
        & (values[:, 4] > 0.0)
        & (values[:, 4] < 90.0)
    )
    valid_indices = np.flatnonzero(valid)
    if not len(valid_indices):
        raise ValueError("Camera overview has no physically valid pose to display.")
    sanitized = values.copy()
    for index in np.flatnonzero(~valid):
        nearest = valid_indices[np.argmin(np.abs(valid_indices - index))]
        sanitized[index] = values[nearest]
    sanitized.setflags(write=False)
    return sanitized


def _look_at(
    eye: NDArray[np.float64],
    target: NDArray[np.float64],
    up_sign: int,
) -> NDArray[np.float64]:
    """Aim the overview. up_sign keeps the field the same way round as the clip.

    A clip's field coordinates can be a mirror image of the real field, which
    the solver reports as up_sign -1. Without this, those clips draw backwards.
    """
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.asarray((0.0, 0.0, 1.0))
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.asarray((up_sign * right, np.cross(forward, right), forward))


def _project(
    projection: Projection,
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    matrix, rotation, eye = projection
    camera_points = (rotation @ (np.asarray(points, dtype=float) - eye).T).T
    in_front = camera_points[:, 2] > 1e-3
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = (matrix @ camera_points.T).T
        pixels = pixels[:, :2] / pixels[:, 2:3]
    return pixels, in_front


def _ground_rectangle(margin: float) -> NDArray[np.float64]:
    return np.asarray(
        (
            (-margin, -margin, 0.0),
            (FIELD_LENGTH + margin, -margin, 0.0),
            (FIELD_LENGTH + margin, FIELD_WIDTH + margin, 0.0),
            (-margin, FIELD_WIDTH + margin, 0.0),
        )
    )


def _create_projection(
    centers: NDArray[np.float64],
    rotations: NDArray[np.float64],
    size: tuple[int, int],
    up_sign: int,
) -> Projection:
    width, height = size
    scene = np.vstack((_ground_rectangle(0.0), centers))
    target = (scene.min(axis=0) + scene.max(axis=0)) / 2.0
    target[2] = 0.0
    heading = np.mean(rotations[:, 2], axis=0)
    heading[2] = 0.0
    if np.linalg.norm(heading) < 1e-6:
        heading = np.asarray((1.0, 0.0, 0.0))
    heading /= np.linalg.norm(heading)
    elevation = np.radians(30.0)
    intrinsics = camera_matrix(
        (width / 2.0) / np.tan(np.radians(45.0) / 2.0),
        (width / 2.0, height / 2.0),
    )
    low = np.asarray((width, height)) * 0.06
    high = np.asarray((width, height)) * 0.94
    distance = 10.0
    for _ in range(250):
        eye = target - distance * np.cos(elevation) * heading
        eye += np.asarray((0.0, 0.0, distance * np.sin(elevation)))
        projection = (intrinsics, _look_at(eye, target, up_sign), eye)
        pixels, in_front = _project(projection, scene)
        if in_front.all() and (pixels > low).all() and (pixels < high).all():
            return projection
        distance *= 1.05
    raise RuntimeError("Could not frame the field and camera path in the overview.")


def _follow_view_rays(
    intrinsics: NDArray[np.float64],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
    frame_size: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    width, height = frame_size
    corners = np.asarray(
        ((0.0, 0.0), (width - 1.0, 0.0), (width - 1.0, height - 1.0), (0.0, height - 1.0))
    )
    border = np.vstack(
        tuple(
            np.linspace(corners[index], corners[(index + 1) % 4], 20, endpoint=False)
            for index in range(4)
        )
    )
    center = camera_center(rotation, translation)
    inverse = np.linalg.inv(intrinsics)

    def follow(points):
        homogeneous = np.column_stack((points, np.ones(len(points))))
        rays = (rotation.T @ (inverse @ homogeneous.T)).T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            steps = -center[2] / rays[:, 2]
        hits = (steps > 0.0) & (steps < MAX_VIEW_DISTANCE)
        steps = np.where(hits, steps, MAX_VIEW_DISTANCE)
        return center + steps[:, None] * rays, hits

    ends, _ = follow(corners)
    outline, hits = follow(border)
    return ends, outline[hits]


def _pixel(point: NDArray[np.float64]) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))


def _polyline(panel, projection, points, color, thickness, closed=False):
    pixels, in_front = _project(projection, np.asarray(points))
    if in_front.all() and np.isfinite(pixels).all():
        cv2.polylines(
            panel,
            [np.round(pixels).astype(np.int32)],
            closed,
            color,
            thickness,
            cv2.LINE_AA,
        )


def _draw_field(projection: Projection, size: tuple[int, int]) -> NDArray[np.uint8]:
    width, height = size
    panel = np.full((height, width, 3), BACKGROUND_COLOR, dtype=np.uint8)

    def fill(points, color):
        pixels, visible = _project(projection, np.asarray(points))
        if visible.all():
            cv2.fillPoly(panel, [np.round(pixels).astype(np.int32)], color)

    fill(_ground_rectangle(SURROUND), SURROUND_COLOR)
    fill(_ground_rectangle(0.0), FIELD_COLOR)
    for start, end in ((0.0, 10.0), (110.0, 120.0)):
        fill(((start, 0.0, 0.0), (end, 0.0, 0.0), (end, FIELD_WIDTH, 0.0), (start, FIELD_WIDTH, 0.0)), END_ZONE_COLOR)
    for x in range(0, 121, 5):
        points = np.column_stack(
            (np.full(30, float(x)), np.linspace(0.0, FIELD_WIDTH, 30), np.zeros(30))
        )
        _polyline(panel, projection, points, LINE_COLOR, 2 if x % 10 == 0 else 1)
    for y in (0.0, FIELD_WIDTH):
        points = np.column_stack(
            (np.linspace(0.0, FIELD_LENGTH, 60), np.full(60, y), np.zeros(60))
        )
        _polyline(panel, projection, points, LINE_COLOR, 2)
    for x in range(20, 101, 10):
        label = str(50 - abs(x - 60))
        for y in (UPPER_NUMBER_Y, LOWER_NUMBER_Y):
            pixels, visible = _project(projection, np.asarray(((x, y, 0.0),)))
            if visible[0]:
                cv2.putText(panel, label, _pixel(pixels[0] - (10, -6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LINE_COLOR, 1, cv2.LINE_AA)
    return panel


def _draw_camera(panel: NDArray[np.uint8], overview: CameraOverview, index: int, color):
    width, height = overview.sequence.frame_size
    corners = np.asarray(((0.0, 0.0), (width - 1.0, 0.0), (width - 1.0, height - 1.0), (0.0, height - 1.0)))
    triangle = np.asarray(((0.25 * width, 0.0), (0.75 * width, 0.0), (0.5 * width, -0.3 * height)))
    rotation = overview.rotations[index]
    center = overview.camera_centers[index]
    inverse = np.linalg.inv(overview.matrices[index])

    def rays(points):
        homogeneous = np.column_stack((points, np.ones(len(points))))
        return (rotation.T @ (inverse @ homogeneous.T)).T

    picture = center + overview.camera_size * rays(corners)
    marker = center + overview.camera_size * rays(triangle)
    pixels, visible = _project(overview.projection, np.vstack(((center,), picture, marker)))
    if not visible.all():
        return
    apex, picture_pixels, marker_pixels = pixels[0], pixels[1:5], pixels[5:]
    for corner in picture_pixels:
        cv2.line(panel, _pixel(apex), _pixel(corner), color, 2, cv2.LINE_AA)
    cv2.polylines(panel, [np.round(picture_pixels).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    cv2.fillPoly(panel, [np.round(marker_pixels).astype(np.int32)], color)


def _draw_label(panel: NDArray[np.uint8], lines: tuple[str, ...], color):
    text_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for line in lines)
    cv2.rectangle(panel, (8, 8), (26 + text_width, 18 + 24 * len(lines)), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(panel, line, (16, 31 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _draw_players(
    panel: NDArray[np.uint8],
    projection: Projection,
    players: Sequence[tuple[float, float, tuple[int, int, int]]],
) -> None:
    ground = np.asarray([(x, y, 0.0) for x, y, _color in players])
    pixels, in_front = _project(projection, ground)
    radius = max(3, panel.shape[1] // 170)
    for pixel, drawable, (_x, _y, color) in zip(pixels, in_front, players, strict=True):
        if drawable and np.isfinite(pixel).all():
            cv2.circle(panel, _pixel(pixel), radius + 1, PLAYER_OUTLINE_COLOR, -1, cv2.LINE_AA)
            cv2.circle(panel, _pixel(pixel), radius, color, -1, cv2.LINE_AA)


def ground_points_in_view(
    sequence: CameraSequence,
    index: int,
    points: Sequence[tuple[float, float]],
) -> NDArray[np.bool_]:
    """Say which ground points (goal-line yards) this frame's pose can see."""

    if not len(points):
        return np.zeros(0, dtype=bool)
    frame = sequence.frames[index]
    rotation, translation = parameters_to_pose(
        np.asarray(
            (
                frame.camera_x_yd + 10.0,
                frame.camera_y_yd,
                frame.camera_height_yd,
                frame.pan_deg,
                frame.tilt_deg,
                frame.roll_deg,
            )
        ),
        float(sequence.up_sign),
    )
    ground = np.asarray(points, dtype=np.float64)
    field = np.column_stack((ground[:, 0] + 10.0, ground[:, 1], np.zeros(len(ground))))
    camera_points = (rotation @ field.T).T + translation
    in_front = camera_points[:, 2] > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        columns = sequence.principal_point[0] + frame.focal_px * camera_points[:, 0] / camera_points[:, 2]
        rows = sequence.principal_point[1] + frame.focal_px * camera_points[:, 1] / camera_points[:, 2]
    width = 2.0 * frame.focal_px * np.tan(np.radians(frame.fov_deg) / 2.0)
    margin = IN_VIEW_MARGIN * width
    center = sequence.principal_point[0]
    return (
        in_front
        & (np.abs(columns - center) <= width / 2.0 + margin)
        & (rows >= -margin)
        & (rows <= sequence.frame_size[1] - 1.0 + margin)
    )


def build_camera_overview(
    sequence: CameraSequence,
    *,
    size: tuple[int, int] = (960, 720),
) -> CameraOverview:
    """Prepare a fixed overview projection reusable for every frame."""

    if not sequence.frames:
        raise ValueError("Camera overview requires at least one pose.")
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError("Camera overview dimensions must be positive.")
    parameters = _frame_parameters(sequence)
    poses = [parameters_to_pose(row, float(sequence.up_sign)) for row in parameters]
    reflection = np.diag((1.0, 1.0, float(sequence.up_sign)))
    rotations = np.stack([pose[0] @ reflection for pose in poses])
    translations = np.stack([pose[1] for pose in poses])
    centers = np.stack(
        [camera_center(rotation, translation) for rotation, translation in zip(rotations, translations, strict=True)]
    )
    matrices = tuple(
        camera_matrix(frame.focal_px, sequence.principal_point)
        for frame in sequence.frames
    )
    views = tuple(
        _follow_view_rays(matrix, rotation, translation, sequence.frame_size)
        for matrix, rotation, translation in zip(matrices, rotations, translations, strict=True)
    )
    projection = _create_projection(centers, rotations, size, sequence.up_sign)
    field_image = _draw_field(projection, size)
    camera_size = 0.06 * np.linalg.norm(projection[2] - centers.mean(axis=0))
    shadows = centers.copy()
    shadows[:, 2] = 0.0
    return CameraOverview(sequence, size, parameters, matrices, rotations, translations, centers, shadows, views, projection, field_image, float(camera_size))


def render_camera_panel(
    overview: CameraOverview,
    index: int,
    players: Sequence[tuple[float, float, tuple[int, int, int]]] = (),
) -> NDArray[np.uint8]:
    """Render one camera panel for use by standalone or combined videos.

    ``players`` are (x, y, BGR color) in full-field yards, the same coordinates
    as the top-down map.
    """

    if index < 0 or index >= len(overview.sequence.frames):
        raise IndexError("Camera overview frame index is out of range.")
    panel = overview.field_image.copy()
    frame = overview.sequence.frames[index]
    corner_ends, outline = overview.views[index]
    clipped = None
    if len(outline) >= 3:
        _, clipped = cv2.intersectConvexConvex(
            outline[:, :2].astype(np.float32),
            _ground_rectangle(SURROUND)[:, :2].astype(np.float32),
        )
    if clipped is not None and len(clipped) >= 3:
        clipped = clipped.reshape(-1, 2)
        pixels, visible = _project(
            overview.projection,
            np.column_stack((clipped, np.zeros(len(clipped)))),
        )
        if visible.all():
            polygon = np.round(pixels).astype(np.int32)
            shaded = panel.copy()
            cv2.fillPoly(shaded, [polygon], VIEW_COLOR)
            panel = cv2.addWeighted(shaded, 0.35, panel, 0.65, 0.0)
            cv2.polylines(panel, [polygon], True, VIEW_COLOR, 2, cv2.LINE_8)
    if index > 0:
        _polyline(panel, overview.projection, overview.shadows[: index + 1], SHADOW_COLOR, 2)
        _polyline(panel, overview.projection, overview.camera_centers[: index + 1], PATH_COLOR, 2)
    color = CAMERA_COLOR if frame.status == "reliable" else UNCERTAIN_CAMERA_COLOR
    _polyline(panel, overview.projection, (overview.camera_centers[index], overview.shadows[index]), color, 1)
    for end in corner_ends:
        _polyline(panel, overview.projection, (overview.camera_centers[index], end), VIEW_COLOR, 1)
    _draw_camera(panel, overview, index, color)
    if len(players):
        _draw_players(panel, overview.projection, players)
    shown = overview.parameters[index]
    status_color = LINE_COLOR if frame.status == "reliable" else WARNING_COLOR
    _draw_label(
        panel,
        (
            f"Frame {frame.frame_index} | camera ({shown[0] - 10.0:.1f}, {shown[1]:.1f}, {shown[2]:.1f}) yd | fov {frame.fov_deg:.0f}",
            f"pan {shown[3]:+.0f} | tilt {shown[4]:.0f} | roll {shown[5]:+.1f} deg | {frame.status} / {frame.source}",
        ),
        status_color,
    )
    return panel
