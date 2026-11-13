"""Score solved camera paths: how much is measured, and how smooth it stays.

    .venv/bin/python tools/eval_camera.py data/output/clip1 data/output/clip4

Each argument is a pipeline output directory holding camera_poses.csv. There is
no ground truth for the game camera, so these are consistency checks:

  measured      share of frames with a trusted field fit
  longest gap   longest run of frames with a filled-in pose
  max step      largest frame-to-frame camera move in yards
  max jolt      largest frame-to-frame change in that move, in yards. A spike
                here is a visible snap in the camera path.
  reproj        median and largest distance between the fitted field and the
                solved camera's field, in pixels
  in view       share of tracked players the solved camera can see, on frames
                with a measured pose / an uncertain pose

Player positions come from the same field fit as the camera, so the measured
share is close to 100% by construction. Only the uncertain share can show the
camera and the players disagreeing, and on those frames the player positions
may be the wrong half of that disagreement.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from camera_reconstruction.export import load_camera_json
from camera_reconstruction.overview import ground_points_in_view


def load_poses(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def score_poses(rows):
    """Consistency numbers for one clip's camera_poses.csv rows."""
    position = np.asarray(
        [[float(row[name]) for name in ("camera_x_yd", "camera_y_yd", "camera_height_yd")]
         for row in rows])
    pan = np.degrees(np.unwrap(np.radians([float(row["pan_deg"]) for row in rows])))
    measured = np.asarray([row["source"] == "measured" for row in rows])
    longest_gap = gap = 0
    for good in measured:
        gap = 0 if good else gap + 1
        longest_gap = max(longest_gap, gap)
    steps = np.diff(position, axis=0)
    speed = np.linalg.norm(steps, axis=1)
    jolt = np.linalg.norm(np.diff(steps, axis=0), axis=1)
    errors = np.asarray(
        [float(row["reprojection_error_px"]) for row in rows
         if row["reprojection_error_px"] not in ("", None)])
    return {
        "frames": len(rows),
        "measured": float(measured.mean()),
        "rejected": sum(row["source"] == "rejected" for row in rows),
        "longest_gap": longest_gap,
        "max_step_yd": float(speed.max(initial=0.0)),
        "worst_step_frame": int(speed.argmax()) if len(speed) else 0,
        "max_jolt_yd": float(jolt.max(initial=0.0)),
        "worst_jolt_frame": int(jolt.argmax()) + 1 if len(jolt) else 0,
        "max_pan_step_deg": float(np.abs(np.diff(pan)).max(initial=0.0)),
        "height_range_yd": (float(position[:, 2].min()), float(position[:, 2].max())),
        "fov_range_deg": (
            min(float(row["fov_deg"]) for row in rows),
            max(float(row["fov_deg"]) for row in rows),
        ),
        "median_reprojection_px": float(np.median(errors)) if len(errors) else None,
        "max_reprojection_px": float(errors.max()) if len(errors) else None,
    }


def score_players(rows, sequence):
    """Share of tracked players in view, split by whether the pose is measured."""
    by_frame = {}
    for row in rows:
        if row["x_yd"] == "" or row["y_yd"] == "":
            continue
        point = (float(row["x_yd"]), float(row["y_yd"]))
        by_frame.setdefault(int(row["frame"]), []).append(point)
    seen = {"measured": 0, "uncertain": 0}
    total = {"measured": 0, "uncertain": 0}
    for index, points in by_frame.items():
        group = "measured" if sequence.frames[index].source == "measured" else "uncertain"
        seen[group] += int(ground_points_in_view(sequence, index, points).sum())
        total[group] += len(points)
    return {group: seen[group] / total[group] if total[group] else None for group in seen}


def _share(value):
    return "n/a" if value is None else f"{value:.1%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args()
    print("clip | frames | measured | rejected | longest gap | max step yd | "
          "max jolt yd | max pan deg | height yd | fov deg | reproj px med/max | "
          "in view measured/uncertain")
    for output in args.outputs:
        s = score_poses(load_poses(output / "camera_poses.csv"))
        in_view = "n/a"
        positions = output / "positions.csv"
        if positions.is_file():
            shares = score_players(
                load_poses(positions), load_camera_json(output / "camera_pose.json"))
            in_view = f"{_share(shares['measured'])}/{_share(shares['uncertain'])}"
        reprojection = "n/a"
        if s["median_reprojection_px"] is not None:
            reprojection = f"{s['median_reprojection_px']:.2f}/{s['max_reprojection_px']:.2f}"
        print(f"{output.name} | {s['frames']} | {s['measured']:.1%} | {s['rejected']} | "
              f"{s['longest_gap']} | {s['max_step_yd']:.2f} @{s['worst_step_frame']} | "
              f"{s['max_jolt_yd']:.2f} @{s['worst_jolt_frame']} | "
              f"{s['max_pan_step_deg']:.2f} | "
              f"{s['height_range_yd'][0]:.1f}-{s['height_range_yd'][1]:.1f} | "
              f"{s['fov_range_deg'][0]:.1f}-{s['fov_range_deg'][1]:.1f} | {reprojection} | "
              f"{in_view}")


if __name__ == "__main__":
    main()
