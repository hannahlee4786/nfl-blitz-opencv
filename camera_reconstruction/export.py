"""Stable machine-readable exports for solved physical camera coordinates."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path

from .solve import CameraPoseFrame, CameraSequence

SCHEMA_VERSION = 1
CSV_FIELDS = (
    "schema_version",
    "frame",
    "time_s",
    "camera_x_yd",
    "camera_y_yd",
    "camera_height_yd",
    "pan_deg",
    "tilt_deg",
    "roll_deg",
    "focal_px",
    "fov_deg",
    "target_x_yd",
    "target_y_yd",
    "confidence",
    "source",
    "status",
    "field_status",
    "reprojection_error_px",
)


def _frame_dict(frame: CameraPoseFrame) -> dict[str, object]:
    values = asdict(frame)
    values["frame"] = values.pop("frame_index")
    return values


def export_camera_csv(path: Path, sequence: CameraSequence) -> None:
    """Write one flat, downstream-friendly physical pose record per frame."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for frame in sequence.frames:
            values = _frame_dict(frame)
            values["schema_version"] = SCHEMA_VERSION
            writer.writerow({field: values.get(field) for field in CSV_FIELDS})


def export_camera_json(
    path: Path,
    video_path: str,
    frame_size: tuple[int, int],
    sequence: CameraSequence,
) -> None:
    """Write versioned metadata plus the complete per-frame pose sequence."""

    if frame_size != sequence.frame_size:
        raise ValueError("Export frame size does not match the solved camera sequence.")
    width, height = frame_size
    data = {
        "schema_version": SCHEMA_VERSION,
        "video": video_path,
        "fps": sequence.fps,
        "image_width": width,
        "image_height": height,
        "coordinate_system": {
            "x": "yards from the x=0 goal line toward the opposite end zone",
            "y": "yards from the upper/far sideline",
            "z": "yards above the field",
        },
        "principal_point_px": list(sequence.principal_point),
        "up_sign": sequence.up_sign,
        "lens_changes": sequence.lens_changes,
        "frames": [_frame_dict(frame) for frame in sequence.frames],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
