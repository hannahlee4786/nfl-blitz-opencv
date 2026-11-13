"""Command-line entry point for the standalone reverse-camera stage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

from .cache import load_field_cache
from .export import (
    SCHEMA_VERSION,
    export_camera_csv,
    export_camera_json,
    load_camera_json,
)
from .preview import write_camera_preview
from .solve import CameraSequence, solve_camera_sequence

BAR_BRIGHTNESS = 40
# Changing any of these changes the outputs, so it invalidates the cache.
STAGE_FILES = ("cache.py", "geometry.py", "overview.py", "preview.py", "solve.py")


@dataclass(frozen=True)
class VideoMetadata:
    frame_size: tuple[int, int]
    fps: float
    frame_count: int
    active_area: tuple[int, int]


def inspect_video(path: Path, sample_count: int = 10) -> VideoMetadata:
    """Read video dimensions, timing, count, and persistent side black bars."""

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0 or fps <= 0.0 or frame_count <= 0:
        capture.release()
        raise ValueError("Input video has invalid dimensions, FPS, or frame count.")
    brightest = np.zeros(width, dtype=np.uint8)
    for index in np.linspace(0, frame_count - 1, min(sample_count, frame_count)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Could not read sampled frame {int(index)} from {path}.")
        brightest = np.maximum(brightest, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).max(axis=0))
    capture.release()
    columns = np.flatnonzero(brightest > BAR_BRIGHTNESS)
    active_area = (0, width) if not len(columns) else (int(columns[0]), int(columns[-1]) + 1)
    return VideoMetadata((width, height), fps, frame_count, active_area)


@dataclass(frozen=True)
class CameraStageResult:
    sequence: CameraSequence
    reused: bool


def camera_fingerprint(video_path: Path, field_cache_path: Path) -> str:
    """Identify everything that decides the solved camera poses."""

    digest = hashlib.sha256()
    digest.update(f"{SCHEMA_VERSION}:{Path(video_path).stat().st_size}".encode())
    with np.load(field_cache_path, allow_pickle=False) as data:
        digest.update(np.asarray(data["A"]).tobytes())
        digest.update(np.asarray(data["status"]).tobytes())
    for name in STAGE_FILES:
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def _reusable_sequence(output_dir: Path, fingerprint: str) -> CameraSequence | None:
    if not all(
        (output_dir / name).is_file()
        for name in ("camera_poses.csv", "camera_preview.mp4", "camera_pose.json")
    ):
        return None
    try:
        return load_camera_json(output_dir / "camera_pose.json", fingerprint)
    except ValueError:
        return None


def run_camera_stage(
    video_path: Path,
    field_cache_path: Path,
    output_dir: Path,
    *,
    force: bool = False,
) -> CameraStageResult:
    """Solve, export, and render the camera, reusing a matching earlier run."""

    fingerprint = camera_fingerprint(video_path, field_cache_path)
    if not force:
        cached = _reusable_sequence(output_dir, fingerprint)
        if cached is not None:
            return CameraStageResult(cached, reused=True)
    metadata = inspect_video(video_path)
    cache = load_field_cache(field_cache_path, expected_frames=metadata.frame_count)
    sequence = solve_camera_sequence(
        cache,
        metadata.frame_size,
        metadata.fps,
        metadata.active_area,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_path = output_dir / "camera_pose.json"
    pose_path.unlink(missing_ok=True)
    export_camera_csv(output_dir / "camera_poses.csv", sequence)
    write_camera_preview(video_path, output_dir / "camera_preview.mp4", sequence)
    # Written last: this file is what marks the run complete for the cache.
    export_camera_json(
        pose_path,
        str(video_path),
        metadata.frame_size,
        sequence,
        fingerprint,
    )
    return CameraStageResult(sequence, reused=False)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Solve physical virtual-camera coordinates from field.npz."
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--field-cache", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Solve again even when the outputs already match these inputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = run_camera_stage(
            args.video, args.field_cache, args.out_dir, force=args.force
        )
    except Exception as error:  # CLI boundary turns tracebacks into actionable output.
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if result.reused:
        print(f"Reused solved camera poses in {args.out_dir}")
        return 0
    sequence = result.sequence
    measured = sum(frame.source == "measured" for frame in sequence.frames)
    rejected = sum(frame.source == "rejected" for frame in sequence.frames)
    filled = len(sequence.frames) - measured - rejected
    print(
        f"Solved {len(sequence.frames)} frames: measured={measured}, "
        f"filled={filled}, rejected={rejected}."
    )
    print(f"Wrote camera coordinates and preview to {args.out_dir}")
    return 0
