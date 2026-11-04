import csv
import subprocess
import sys

import cv2
import numpy as np

from camera_reconstruction.cache import WORLD_TO_FIELD
from camera_reconstruction.geometry import (
    camera_matrix,
    parameters_to_pose,
    pose_homography,
)


def _fixture(tmp_path, cache_frames=12):
    size = (320, 180)
    fps = 10.0
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for index in range(12):
        frame = np.full((size[1], size[0], 3), (60, 110 + index, 70), np.uint8)
        writer.write(frame)
    writer.release()

    principal = ((size[0] - 1) / 2, (size[1] - 1) / 2)
    field_to_world = np.linalg.inv(WORLD_TO_FIELD)
    matrices = []
    for index in range(cache_frames):
        parameters = np.asarray((83.0 - 0.2 * index, 26.0, 16.0, 175.0, 27.0, 0.0))
        rotation, translation = parameters_to_pose(parameters, 1.0)
        field_to_image = pose_homography(
            camera_matrix(280.0, principal), rotation, translation
        )
        matrices.append(field_to_world @ np.linalg.inv(field_to_image))
    cache = tmp_path / "field.npz"
    np.savez(
        cache,
        A=np.stack(matrices),
        status=np.asarray(["chained"] * cache_frames),
        stamp=1.0,
    )
    return video, cache


def test_module_cli_writes_coordinates_json_and_preview(tmp_path):
    video, cache = _fixture(tmp_path)
    output = tmp_path / "camera"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "camera_reconstruction",
            "--video",
            str(video),
            "--field-cache",
            str(cache),
            "--out-dir",
            str(output),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "12 frames" in result.stdout
    assert (output / "camera_poses.csv").is_file()
    assert (output / "camera_pose.json").is_file()
    assert (output / "camera_preview.mp4").is_file()
    with (output / "camera_poses.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 12
    preview = cv2.VideoCapture(str(output / "camera_preview.mp4"))
    assert int(preview.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    assert int(preview.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
    preview.release()


def test_module_cli_reports_cache_video_frame_mismatch(tmp_path):
    video, cache = _fixture(tmp_path, cache_frames=11)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "camera_reconstruction",
            "--video",
            str(video),
            "--field-cache",
            str(cache),
            "--out-dir",
            str(tmp_path / "camera"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "12" in result.stderr
    assert "11" in result.stderr
    assert not (tmp_path / "camera" / "camera_preview.mp4").exists()
