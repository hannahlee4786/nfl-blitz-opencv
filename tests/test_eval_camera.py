import importlib.util
from pathlib import Path

import pytest

from camera_reconstruction.solve import CameraPoseFrame, CameraSequence

SPEC = importlib.util.spec_from_file_location(
    "eval_camera", Path(__file__).resolve().parent.parent / "tools" / "eval_camera.py"
)
eval_camera = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eval_camera)


def _row(x, source="measured", error="2.0"):
    return {
        "camera_x_yd": x, "camera_y_yd": 5.0, "camera_height_yd": 11.0,
        "pan_deg": 179.0 if x < 2 else -179.0, "fov_deg": 50.0,
        "source": source, "reprojection_error_px": error,
    }


def test_scores_gaps_steps_and_pan_across_the_wraparound():
    rows = [
        _row(0.0),
        _row(1.0, "filled", ""),
        _row(2.0, "filled", ""),
        _row(5.0, "rejected", "30.0"),
        _row(6.0),
    ]

    score = eval_camera.score_poses(rows)

    assert score["frames"] == 5
    assert score["measured"] == pytest.approx(0.4)
    assert score["rejected"] == 1
    assert score["longest_gap"] == 3
    assert score["max_step_yd"] == pytest.approx(3.0)
    assert score["worst_step_frame"] == 2
    assert score["max_jolt_yd"] == pytest.approx(2.0)
    assert score["max_pan_step_deg"] == pytest.approx(2.0)
    assert score["max_reprojection_px"] == pytest.approx(30.0)


def _frame(index, source):
    return CameraPoseFrame(
        frame_index=index, time_s=index / 30.0, camera_x_yd=73.0, camera_y_yd=26.0,
        camera_height_yd=16.0, pan_deg=175.0, tilt_deg=27.0, roll_deg=0.0,
        focal_px=1100.0, fov_deg=47.2, target_x_yd=42.0, target_y_yd=28.7,
        confidence=0.0, source=source,
        status="reliable" if source == "measured" else "uncertain",
        field_status="chained", reprojection_error_px=None,
    )


def test_players_in_view_are_split_by_how_far_the_pose_can_be_trusted():
    sequence = CameraSequence(
        frames=(_frame(0, "measured"), _frame(1, "filled")),
        frame_size=(1280, 720), fps=30.0, principal_point=(639.5, 359.5),
        up_sign=1, lens_changes=False,
    )
    rows = [
        {"frame": "0", "x_yd": "42.0", "y_yd": "28.7"},
        {"frame": "1", "x_yd": "42.0", "y_yd": "28.7"},
        {"frame": "1", "x_yd": "103.0", "y_yd": "28.7"},
    ]

    score = eval_camera.score_players(rows, sequence)

    assert score == {"measured": 1.0, "uncertain": 0.5}


def test_players_in_view_are_blank_for_frames_with_no_players():
    sequence = CameraSequence(
        frames=(_frame(0, "measured"),),
        frame_size=(1280, 720), fps=30.0, principal_point=(639.5, 359.5),
        up_sign=1, lens_changes=False,
    )

    assert eval_camera.score_players([], sequence) == {"measured": None, "uncertain": None}


def test_players_without_a_field_position_are_not_counted():
    sequence = CameraSequence(
        frames=(_frame(0, "measured"),),
        frame_size=(1280, 720), fps=30.0, principal_point=(639.5, 359.5),
        up_sign=1, lens_changes=False,
    )
    rows = [
        {"frame": "0", "x_yd": "42.0", "y_yd": "28.7"},
        {"frame": "0", "x_yd": "", "y_yd": ""},
    ]

    assert eval_camera.score_players(rows, sequence)["measured"] == 1.0
