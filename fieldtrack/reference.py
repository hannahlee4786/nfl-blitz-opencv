"""Build a reusable field reference from one trusted calibration.

The bundle contains the calibrated video frame and its field homography, so
later clips do not need to know which numbered clip originally supplied it.

    python -m fieldtrack.reference VIDEO
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from fieldtrack.calibrate import calibration_path


DEFAULT_REFERENCE = Path("data/calibration/field_reference.npz")


def _read_frame(video, frame_index):
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index} of {video}")
    return frame


def write_reference_bundle(output, frame, calibration, source_video=""):
    """Write a compact reference bundle from a frame and loaded calibration."""
    ok, encoded = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
    if not ok:
        raise RuntimeError("Could not encode the field reference frame.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        reference_frame_jpeg=encoded,
        homography=np.asarray(calibration["homography"], np.float64),
        field_points=np.asarray(calibration["field_points"], np.float32),
        screen_points=np.asarray(calibration["screen_points"], np.float32),
        inlier_mask=np.asarray(calibration["inlier_mask"], np.uint8),
        source_video=np.array(str(source_video)),
        source_frame=np.array(int(calibration["frame_index"])),
    )
    return output


def create_reference(video, calibration=None, output=DEFAULT_REFERENCE,
                     force=False):
    video = Path(video)
    calibration = Path(calibration or calibration_path(video))
    output = Path(output)
    if output.exists() and not force:
        raise RuntimeError(f"Field reference already exists: {output} (pass --force to replace it)")
    if not calibration.exists():
        raise RuntimeError(f"Missing trusted calibration: {calibration}")
    loaded = np.load(calibration)
    frame = _read_frame(video, int(loaded["frame_index"]))
    return write_reference_bundle(output, frame, loaded, video)


def load_reference(path=DEFAULT_REFERENCE):
    """Return (frame, homography, field_points, source) from a bundle."""
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"Missing field reference: {path}")
    loaded = np.load(path)
    if "reference_frame_jpeg" not in loaded:
        raise RuntimeError(
            f"{path} is a clip calibration, not a field reference bundle. "
            "Build one with python -m fieldtrack.reference VIDEO.")
    frame = cv2.imdecode(
        np.asarray(loaded["reference_frame_jpeg"], np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Could not decode the frame stored in {path}")
    source = str(loaded["source_video"]) if "source_video" in loaded else ""
    return (
        frame,
        np.asarray(loaded["homography"], np.float64),
        np.asarray(loaded["field_points"], np.float32),
        source,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", help="Video with a trusted calibration.")
    parser.add_argument("--calibration", default=None,
                        help="Trusted .npz; default data/calibration/<video>.npz.")
    parser.add_argument("--output", default=str(DEFAULT_REFERENCE),
                        help=f"Reference bundle (default {DEFAULT_REFERENCE}).")
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing field reference.")
    args = parser.parse_args(argv)
    output = create_reference(
        args.video, args.calibration, args.output, args.force)
    print(f"Saved reusable field reference {output}")


if __name__ == "__main__":
    main()
