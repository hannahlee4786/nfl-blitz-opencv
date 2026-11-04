import csv
import json

import pytest

from camera_reconstruction.export import export_camera_csv, export_camera_json
from camera_reconstruction.solve import CameraPoseFrame, CameraSequence


CSV_FIELDS = [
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
]


def _sequence():
    values = [
        dict(
            frame_index=0,
            time_s=0.0,
            camera_x_yd=73.0,
            camera_y_yd=26.0,
            camera_height_yd=16.0,
            pan_deg=175.0,
            tilt_deg=27.0,
            roll_deg=0.2,
            focal_px=1100.0,
            fov_deg=47.2,
            target_x_yd=41.6,
            target_y_yd=28.7,
            confidence=0.9,
            source="measured",
            status="reliable",
            field_status="chained",
            reprojection_error_px=0.25,
        ),
        dict(
            frame_index=1,
            time_s=1 / 30,
            camera_x_yd=72.7,
            camera_y_yd=26.1,
            camera_height_yd=16.0,
            pan_deg=175.4,
            tilt_deg=27.0,
            roll_deg=0.2,
            focal_px=1100.0,
            fov_deg=47.2,
            target_x_yd=41.3,
            target_y_yd=28.6,
            confidence=0.0,
            source="filled",
            status="uncertain",
            field_status="stale",
            reprojection_error_px=None,
        ),
    ]
    return CameraSequence(
        frames=tuple(CameraPoseFrame(**value) for value in values),
        frame_size=(1280, 720),
        fps=30.0,
        principal_point=(639.5, 359.5),
        up_sign=1,
        lens_changes=False,
    )


def test_csv_exports_exact_flat_every_frame_contract(tmp_path):
    path = tmp_path / "camera_poses.csv"

    export_camera_csv(path, _sequence())

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == CSV_FIELDS
    assert len(rows) == 2
    assert rows[0]["frame"] == "0"
    assert float(rows[0]["camera_x_yd"]) == pytest.approx(73.0)
    assert rows[0]["source"] == "measured"
    assert rows[1]["status"] == "uncertain"
    assert rows[1]["reprojection_error_px"] == ""


def test_json_is_versioned_and_uses_player_coordinate_convention(tmp_path):
    path = tmp_path / "camera_pose.json"

    export_camera_json(path, "data/input/clip.mp4", (1280, 720), _sequence())

    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    assert data["video"] == "data/input/clip.mp4"
    assert data["fps"] == 30.0
    assert data["image_width"] == 1280
    assert data["image_height"] == 720
    assert data["coordinate_system"] == {
        "x": "yards from the x=0 goal line toward the opposite end zone",
        "y": "yards from the upper/far sideline",
        "z": "yards above the field",
    }
    assert data["principal_point_px"] == [639.5, 359.5]
    assert data["up_sign"] == 1
    assert data["lens_changes"] is False
    assert len(data["frames"]) == 2
    assert data["frames"][0]["camera_x_yd"] == pytest.approx(73.0)
    assert data["frames"][1]["source"] == "filled"
    assert data["frames"][1]["reprojection_error_px"] is None


def test_csv_and_json_agree_on_every_numeric_pose_value(tmp_path):
    csv_path = tmp_path / "camera_poses.csv"
    json_path = tmp_path / "camera_pose.json"
    sequence = _sequence()

    export_camera_csv(csv_path, sequence)
    export_camera_json(json_path, "clip.mp4", sequence.frame_size, sequence)

    with csv_path.open(newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    json_rows = json.loads(json_path.read_text())["frames"]
    numeric = [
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
    ]
    for csv_row, json_row in zip(csv_rows, json_rows, strict=True):
        assert int(csv_row["frame"]) == json_row["frame"]
        for field in numeric:
            assert float(csv_row[field]) == pytest.approx(json_row[field])
