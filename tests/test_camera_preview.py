from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_reconstruction.preview import write_camera_preview
from camera_reconstruction.solve import CameraPoseFrame, CameraSequence


def _write_video(path: Path, count=4, size=(160, 90), fps=10.0):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
    )
    assert writer.isOpened()
    for index in range(count):
        frame = np.full((size[1], size[0], 3), (20 * index, 80, 120), np.uint8)
        writer.write(frame)
    writer.release()


def _sequence(count=4, size=(160, 90), fps=10.0):
    frames = []
    for index in range(count):
        frames.append(
            CameraPoseFrame(
                frame_index=index,
                time_s=index / fps,
                camera_x_yd=73.0 - index,
                camera_y_yd=26.0,
                camera_height_yd=16.0,
                pan_deg=175.0,
                tilt_deg=27.0,
                roll_deg=0.2,
                focal_px=140.0,
                fov_deg=59.5,
                target_x_yd=42.0 - index,
                target_y_yd=28.7,
                confidence=0.9,
                source="measured",
                status="reliable",
                field_status="chained",
                reprojection_error_px=0.25,
            )
        )
    return CameraSequence(
        frames=tuple(frames),
        frame_size=size,
        fps=fps,
        principal_point=((size[0] - 1) / 2, (size[1] - 1) / 2),
        up_sign=1,
        lens_changes=False,
    )


def test_preview_preserves_frame_count_and_places_equal_panels_side_by_side(tmp_path):
    video = tmp_path / "input.mp4"
    output = tmp_path / "camera_preview.mp4"
    _write_video(video)

    write_camera_preview(video, output, _sequence())

    capture = cv2.VideoCapture(str(output))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 90
    assert capture.read()[0]
    capture.set(cv2.CAP_PROP_POS_FRAMES, 3)
    assert capture.read()[0]
    capture.release()


def test_preview_rejects_video_size_or_frame_count_mismatch(tmp_path):
    video = tmp_path / "input.mp4"
    _write_video(video)

    with pytest.raises(ValueError, match="size"):
        write_camera_preview(
            video, tmp_path / "bad-size.mp4", _sequence(size=(320, 180))
        )
    with pytest.raises(ValueError, match="frames"):
        write_camera_preview(
            video, tmp_path / "bad-count.mp4", _sequence(count=3)
        )


def test_preview_reports_video_writer_failure(tmp_path):
    video = tmp_path / "input.mp4"
    _write_video(video)
    output_directory_named_like_video = tmp_path / "blocked.mp4"
    output_directory_named_like_video.mkdir()

    with pytest.raises(RuntimeError, match="writer"):
        write_camera_preview(
            video, output_directory_named_like_video, _sequence()
        )


def test_preview_rejects_partial_encoded_output(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    output = tmp_path / "camera_preview.mp4"
    _write_video(video)
    real_writer = cv2.VideoWriter

    class DroppingWriter:
        def __init__(self, *args, **kwargs):
            self.writer = real_writer(*args, **kwargs)
            self.calls = 0

        def isOpened(self):
            return self.writer.isOpened()

        def write(self, frame):
            if self.calls == 0:
                self.writer.write(frame)
            self.calls += 1

        def release(self):
            self.writer.release()

    monkeypatch.setattr(cv2, "VideoWriter", DroppingWriter)

    with pytest.raises(RuntimeError, match="complete"):
        write_camera_preview(video, output, _sequence())

    assert not output.exists()
