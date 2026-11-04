"""Write gameplay beside the reusable fixed-field camera overview."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .overview import build_camera_overview, render_camera_panel
from .solve import CameraSequence


def write_camera_preview(
    video_path: Path,
    output_path: Path,
    sequence: CameraSequence,
) -> None:
    """Write a synchronized gameplay/camera MP4, failing on mismatched inputs."""

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (width, height) != sequence.frame_size:
        capture.release()
        raise ValueError(
            f"Video size {(width, height)} does not match solved size {sequence.frame_size}."
        )
    if frame_count > 0 and frame_count != len(sequence.frames):
        capture.release()
        raise ValueError(
            f"Video has {frame_count} frames but camera sequence has {len(sequence.frames)} frames."
        )
    if output_path.exists() and not output_path.is_file():
        capture.release()
        raise RuntimeError(f"Could not open video writer for {output_path}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.partial{output_path.suffix}")
    if temporary.exists():
        temporary.unlink()
    writer = cv2.VideoWriter(
        str(temporary),
        cv2.VideoWriter_fourcc(*"mp4v"),
        sequence.fps,
        (2 * width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video writer for {output_path}.")
    overview = build_camera_overview(sequence, size=(width, height))
    written = 0
    try:
        for index in range(len(sequence.frames)):
            ok, gameplay = capture.read()
            if not ok:
                raise RuntimeError(f"Input video ended before camera frame {index}.")
            camera = render_camera_panel(overview, index)
            writer.write(np.hstack((gameplay, camera)))
            written += 1
        if capture.read()[0]:
            raise ValueError("Input video contains more frames than the camera sequence.")
    except Exception:
        writer.release()
        capture.release()
        if temporary.exists():
            temporary.unlink()
        raise
    writer.release()
    capture.release()
    if written != len(sequence.frames) or not temporary.exists() or temporary.stat().st_size == 0:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError("Video writer did not produce the complete camera preview.")
    verification = cv2.VideoCapture(str(temporary))
    decoded = 0
    encoded_size = (
        int(verification.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(verification.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    while verification.read()[0]:
        decoded += 1
    verification.release()
    if decoded != len(sequence.frames) or encoded_size != (2 * width, height):
        temporary.unlink()
        raise RuntimeError("Video writer did not produce the complete camera preview.")
    temporary.replace(output_path)
