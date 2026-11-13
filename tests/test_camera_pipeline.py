"""The camera stage inside the full pipeline: caching, panels, and run order."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from camera_reconstruction import cli
from camera_reconstruction.export import load_camera_json
from pipeline import track_clip4 as tracker
from test_camera_cli import _fixture

ROOT = Path(__file__).resolve().parent.parent
TRACKER = ROOT / "pipeline" / "track_clip4.py"
PIPELINE = ROOT / "ml" / "run_pipeline.sh"


def _forbid_solve(*_args, **_kwargs):
    raise AssertionError("the camera was solved again")


def _rewrite_field_cache(path):
    with np.load(path) as data:
        matrices, status = data["A"].copy(), data["status"]
    matrices[3, 0, 2] += 0.25
    np.savez(path, A=matrices, status=status, stamp=1.0)


def test_pose_json_round_trips_into_the_solved_sequence(tmp_path):
    video, cache = _fixture(tmp_path)
    solved = cli.run_camera_stage(video, cache, tmp_path / "camera").sequence

    loaded = load_camera_json(tmp_path / "camera" / "camera_pose.json")

    assert loaded == solved


def test_pose_json_with_another_schema_is_rejected(tmp_path):
    video, cache = _fixture(tmp_path)
    cli.run_camera_stage(video, cache, tmp_path / "camera")
    path = tmp_path / "camera" / "camera_pose.json"
    data = json.loads(path.read_text())
    data["schema_version"] = 99
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="schema"):
        load_camera_json(path)


def test_unchanged_inputs_reuse_the_solved_camera(tmp_path, monkeypatch):
    video, cache = _fixture(tmp_path)
    output = tmp_path / "camera"
    first = cli.run_camera_stage(video, cache, output)
    assert first.reused is False

    monkeypatch.setattr(cli, "solve_camera_sequence", _forbid_solve)
    second = cli.run_camera_stage(video, cache, output)

    assert second.reused is True
    assert second.sequence == first.sequence


def test_changed_field_cache_solves_again(tmp_path):
    video, cache = _fixture(tmp_path)
    output = tmp_path / "camera"
    cli.run_camera_stage(video, cache, output)

    _rewrite_field_cache(cache)

    assert cli.run_camera_stage(video, cache, output).reused is False


def test_force_solves_again(tmp_path):
    video, cache = _fixture(tmp_path)
    output = tmp_path / "camera"
    cli.run_camera_stage(video, cache, output)

    assert cli.run_camera_stage(video, cache, output, force=True).reused is False


@pytest.mark.parametrize("name", ["camera_poses.csv", "camera_preview.mp4"])
def test_missing_output_solves_again(tmp_path, name):
    video, cache = _fixture(tmp_path)
    output = tmp_path / "camera"
    cli.run_camera_stage(video, cache, output)

    (output / name).unlink()

    result = cli.run_camera_stage(video, cache, output)
    assert result.reused is False
    assert (output / name).is_file()


def test_failed_preview_cannot_be_reused_later(tmp_path, monkeypatch):
    video, cache = _fixture(tmp_path)
    output = tmp_path / "camera"

    def fail(*_args, **_kwargs):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(cli, "write_camera_preview", fail)
    with pytest.raises(RuntimeError, match="encoder"):
        cli.run_camera_stage(video, cache, output)
    monkeypatch.undo()

    assert not (output / "camera_pose.json").exists()
    assert cli.run_camera_stage(video, cache, output).reused is False


def _panel_setup(tmp_path, monkeypatch):
    video, cache = _fixture(tmp_path)
    sequence = cli.run_camera_stage(video, cache, tmp_path / "camera").sequence
    monkeypatch.setattr(tracker, "CAMERA_SEQUENCE", sequence)
    monkeypatch.setattr(tracker, "_CAMERA_OVERVIEW", None)
    monkeypatch.setattr(tracker, "_TOPDOWN", None)
    return sequence


def test_three_panels_run_field_gameplay_camera(tmp_path, monkeypatch):
    _panel_setup(tmp_path, monkeypatch)
    frame = np.full((180, 320, 3), (10, 20, 200), np.uint8)

    combo = tracker.render_aligned(frame, [], [], "chained", frame_index=4)

    gameplay_width = 160
    map_width = tracker._TOPDOWN.base.shape[1]
    assert combo.shape == (90, map_width + gameplay_width + gameplay_width, 3)
    middle = combo[:, map_width : map_width + gameplay_width]
    assert np.array_equal(middle[10, 150], (10, 20, 200))
    assert not np.array_equal(combo[10, map_width + gameplay_width + 150], (10, 20, 200))


def test_camera_panel_follows_the_source_frame_index(tmp_path, monkeypatch):
    _panel_setup(tmp_path, monkeypatch)
    frame = np.zeros((180, 320, 3), np.uint8)

    early = tracker.render_aligned(frame, [], [], "chained", frame_index=0)
    late = tracker.render_aligned(frame, [], [], "chained", frame_index=11)

    assert not np.array_equal(early, late)


def test_without_camera_poses_the_video_keeps_two_panels(monkeypatch):
    monkeypatch.setattr(tracker, "CAMERA_SEQUENCE", None)
    monkeypatch.setattr(tracker, "_TOPDOWN", None)
    frame = np.full((180, 320, 3), (10, 20, 200), np.uint8)

    combo = tracker.render_aligned(frame, [], [], "chained", frame_index=4)

    assert combo.shape[1] == 160 + tracker._TOPDOWN.base.shape[1]
    assert np.array_equal(combo[10, 150], (10, 20, 200))


def _tracker_inputs(tmp_path):
    """A small clip whose field cache already matches its calibration."""
    video, cache = _fixture(tmp_path)
    calibration = tmp_path / "calibration.npz"
    np.savez(calibration, frame_index=0)
    with np.load(cache) as data:
        np.savez(
            cache,
            A=data["A"],
            status=data["status"],
            stamp=os.path.getmtime(calibration),
        )
    boxes = tmp_path / "boxes.csv"
    with boxes.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "id", "team", "x", "y", "w", "h", "conf"])
        for frame in range(12):
            writer.writerow([frame, 1, "blue", 120, 70, 16, 34, 0.9])
    return video, cache, calibration, boxes


def _run_tracker(*arguments):
    return subprocess.run(
        [sys.executable, str(TRACKER), *map(str, arguments)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_field_only_stops_before_rendering(tmp_path):
    video, _cache, calibration, _boxes = _tracker_inputs(tmp_path)

    result = _run_tracker(
        "--video", video, "--out-dir", tmp_path,
        "--field-calibration", calibration, "--field-only",
    )

    assert result.returncode == 0, result.stderr
    assert "loaded field-tracked homographies" in result.stdout
    assert not (tmp_path / "tracked_players.mp4").exists()
    assert not (tmp_path / "positions.csv").exists()


def test_field_only_without_calibration_is_fatal(tmp_path):
    video, _cache, _calibration, _boxes = _tracker_inputs(tmp_path)

    result = _run_tracker("--video", video, "--out-dir", tmp_path, "--field-only")

    assert "FATAL" in result.stdout


def test_tracker_writes_a_three_panel_video(tmp_path):
    video, cache, calibration, boxes = _tracker_inputs(tmp_path)
    cli.run_camera_stage(video, cache, tmp_path)

    result = _run_tracker(
        "--video", video, "--out-dir", tmp_path,
        "--field-calibration", calibration, "--player-boxes", boxes,
        "--camera-pose", tmp_path / "camera_pose.json",
    )

    assert result.returncode == 0, result.stderr + result.stdout
    assert "FATAL" not in result.stdout
    output = cv2.VideoCapture(str(tmp_path / "tracked_players.mp4"))
    assert int(output.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    assert int(output.get(cv2.CAP_PROP_FRAME_WIDTH)) > 2 * 160
    output.release()


def test_tracker_refuses_poses_from_an_older_field_fit(tmp_path):
    video, cache, calibration, boxes = _tracker_inputs(tmp_path)
    cli.run_camera_stage(video, cache, tmp_path)
    with np.load(cache) as data:
        matrices, status, stamp = data["A"].copy(), data["status"], data["stamp"]
    matrices[3, 0, 2] += 0.25
    np.savez(cache, A=matrices, status=status, stamp=stamp)

    result = _run_tracker(
        "--video", video, "--out-dir", tmp_path,
        "--field-calibration", calibration, "--player-boxes", boxes,
        "--camera-pose", tmp_path / "camera_pose.json",
    )

    assert "FATAL" in result.stdout
    assert not (tmp_path / "tracked_players.mp4").exists()


FAKE_PYTHON = """#!/bin/bash
# Records every pipeline step instead of running it.
echo "$*" >> "$FAKE_LOG"
case "$*" in
  *ml/detect_all.py*) touch "$NFL_ML_CACHE/det/clip_yolo11m.motion.npy" ;;
  *"--field-only"*) [ -n "${FAKE_FIELD_FATAL:-}" ] && echo "FATAL: no field calibration" ;;
  *"-m camera_reconstruction"*) [ -n "${FAKE_CAMERA_FAILS:-}" ] && exit 1 ;;
esac
exit 0
"""


def _run_pipeline(tmp_path, **environment):
    python = tmp_path / "fake_python"
    python.write_text(FAKE_PYTHON)
    python.chmod(0o755)
    log = tmp_path / "calls.log"
    video = tmp_path / "clip.mp4"
    video.touch()
    env = {
        **os.environ,
        "NFL_PYTHON": str(python),
        "NFL_ML_HOME": str(tmp_path / "ml"),
        "NFL_ML_CACHE": str(tmp_path / "ml" / "cache"),
        "FAKE_LOG": str(log),
        **environment,
    }
    result = subprocess.run(
        ["bash", str(PIPELINE), str(video), str(tmp_path / "out"), "--team-names", "A,B"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, log.read_text().splitlines()


def _tracker_calls(calls):
    return [call for call in calls if "pipeline/track_clip4.py" in call]


def test_pipeline_runs_field_then_camera_then_video(tmp_path):
    result, calls = _run_pipeline(tmp_path)

    assert result.returncode == 0, result.stderr
    field = next(i for i, call in enumerate(calls) if "--field-only" in call)
    camera = next(i for i, call in enumerate(calls) if "-m camera_reconstruction" in call)
    final = next(i for i, call in enumerate(calls) if "--camera-pose" in call)
    assert field < camera < final
    assert f"--field-cache {tmp_path}/out/field.npz" in calls[camera]
    assert f"--camera-pose {tmp_path}/out/camera_pose.json" in calls[final]
    assert all("--team-names A,B" in call for call in _tracker_calls(calls))


def test_pipeline_keeps_the_player_output_when_the_camera_fails(tmp_path):
    result, calls = _run_pipeline(tmp_path, FAKE_CAMERA_FAILS="1")

    assert result.returncode == 0, result.stderr
    assert "WARNING" in result.stdout + result.stderr
    final = _tracker_calls(calls)[-1]
    assert "--field-only" not in final
    assert "--camera-pose" not in final


def test_pipeline_stops_when_the_field_cannot_be_tracked(tmp_path):
    result, calls = _run_pipeline(tmp_path, FAKE_FIELD_FATAL="1")

    assert result.returncode != 0
    assert not any("-m camera_reconstruction" in call for call in calls)
    assert len(_tracker_calls(calls)) == 1


def test_camera_view_shows_the_same_players_as_the_map(tmp_path, monkeypatch):
    _panel_setup(tmp_path, monkeypatch)
    frame = np.zeros((720, 1280, 3), np.uint8)
    track = {"id": 7, "team": "red", "pos": (60.0, 26.0), "trail": []}

    empty = tracker.render_aligned(frame, [], [], "chained", frame_index=4)
    filled = tracker.render_aligned(frame, [track], [], "chained", frame_index=4)

    camera_start = empty.shape[1] - 640
    difference = np.any(empty[:, camera_start:] != filled[:, camera_start:], axis=2)
    assert difference.any()
    assert np.any(np.all(filled[:, camera_start:] == (0, 0, 255), axis=2))


def test_changing_the_camera_drawing_renders_the_preview_again(tmp_path, monkeypatch):
    video, cache = _fixture(tmp_path)
    before = cli.camera_fingerprint(video, cache)
    drawing = Path(cli.__file__).with_name("overview.py")
    original = Path.read_bytes

    def edited(path):
        data = original(path)
        return data + b"# edited" if path == drawing else data

    monkeypatch.setattr(Path, "read_bytes", edited)

    assert cli.camera_fingerprint(video, cache) != before
