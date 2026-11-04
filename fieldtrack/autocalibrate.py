"""Automatically transfer a trusted field calibration to another clip.

The yard lines alone determine field perspective, but they do not identify
which repeated five-yard line is which.  This initializer resolves that
ambiguity by matching fixed field texture and paint to a reusable field
reference.  After one trusted calibration, other cuts from the same game can
therefore be initialized without clicks.

    python -m fieldtrack.autocalibrate TARGET

The output has the same format as ``fieldtrack.calibrate`` and is validated
against the painted yard lines before it is written.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fieldtrack.calibrate import calibration_path
from fieldtrack.field_model import create_field_grid
from fieldtrack.overlay import draw_calibration_points, draw_field_grid
from fieldtrack.refine import refine
from fieldtrack.reference import DEFAULT_REFERENCE, load_reference


@dataclass
class Match:
    """A projective screen-to-screen match and its quality measurements."""

    homography: np.ndarray
    matches: int
    inliers: int
    inlier_ratio: float
    median_error: float
    coverage_x: float
    coverage_y: float

    @property
    def score(self):
        coverage = max(0.05, min(self.coverage_x, self.coverage_y))
        return self.inliers * self.inlier_ratio * coverage / (1.0 + self.median_error)


@dataclass
class AutoCalibration:
    output: Path
    preview: Path
    frame_index: int
    match: Match
    line_residual: float
    line_points: int


def _read_frame(video, frame_index):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index} of {video}")
    return frame


def _frame_count(video):
    capture = cv2.VideoCapture(str(video))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return count


def feature_mask(frame):
    """Pixels likely to be fixed field texture rather than HUD or letterbox.

    The grass is expanded enough to retain boundaries of white paint, yard
    numbers, and the midfield logo.  Colored players remain mostly excluded;
    any that survive are rejected by the screen-to-screen RANSAC fit.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grass = (
        (hue >= 25)
        & (hue <= 112)
        & (saturation >= 25)
        & (value >= 25)
    ).astype(np.uint8) * 255
    mask = cv2.dilate(grass, np.ones((25, 25), np.uint8))

    # Screen-fixed graphics can match perfectly while the camera moves, so
    # they must never contribute to the camera homography.
    mask[: int(0.19 * height), : int(0.31 * width)] = 0
    mask[int(0.84 * height):, :] = 0
    mask[int(0.78 * height): int(0.96 * height), int(0.82 * width):] = 0
    return mask


def _features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector = cv2.SIFT_create(
        nfeatures=6000,
        contrastThreshold=0.02,
        edgeThreshold=15,
    )
    return detector.detectAndCompute(gray, feature_mask(frame))


def match_frames(reference_frame, target_frame, ratio=0.72):
    """Estimate the projective mapping reference-screen -> target-screen."""
    reference_points, reference_desc = _features(reference_frame)
    target_points, target_desc = _features(target_frame)
    if reference_desc is None or target_desc is None:
        return None

    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        reference_desc, target_desc, k=2)
    good = [first for first, second in pairs
            if first.distance < ratio * second.distance]
    if len(good) < 8:
        return None

    source = np.float32(
        [reference_points[item.queryIdx].pt for item in good])
    target = np.float32(
        [target_points[item.trainIdx].pt for item in good])
    homography, inlier_mask = cv2.findHomography(
        source, target, cv2.RANSAC, 3.0, maxIters=4000, confidence=0.995)
    if homography is None or inlier_mask is None:
        return None

    inlier = inlier_mask.reshape(-1).astype(bool)
    count = int(inlier.sum())
    if count < 4:
        return None
    prediction = cv2.perspectiveTransform(
        source[inlier].reshape(-1, 1, 2), homography)[:, 0, :]
    error = np.linalg.norm(prediction - target[inlier], axis=1)
    target_height, target_width = target_frame.shape[:2]
    covered = target[inlier]
    coverage_x = float(np.ptp(covered[:, 0]) / max(target_width, 1))
    coverage_y = float(np.ptp(covered[:, 1]) / max(target_height, 1))
    homography = homography.astype(np.float64)
    homography /= homography[2, 2]
    return Match(
        homography=homography,
        matches=len(good),
        inliers=count,
        inlier_ratio=count / len(good),
        median_error=float(np.median(error)),
        coverage_x=coverage_x,
        coverage_y=coverage_y,
    )


def _acceptable(match):
    """Reject a coincidental match on one small repeated patch of paint."""
    return (
        match is not None
        and match.inliers >= 30
        and match.inlier_ratio >= 0.18
        and match.median_error <= 2.5
        and match.coverage_x >= 0.22
        and match.coverage_y >= 0.12
    )


def _candidate_frames(video, max_frames, step):
    count = _frame_count(video)
    stop = min(count, max(1, int(max_frames)))
    frames = list(range(0, stop, max(1, int(step))))
    if stop and (stop - 1) not in frames:
        frames.append(stop - 1)
    return frames


def infer_reference_calibration(reference_video):
    return calibration_path(reference_video)


def autocalibrate(target_video, reference_source=DEFAULT_REFERENCE,
                  reference_calibration=None,
                  output=None, max_frames=90, step=10, force=False):
    """Create a click-compatible calibration for *target_video*.

    The best early target frame is matched to the calibrated reference frame.
    Its transferred field fit is then refined and checked against painted
    lines.  No output is written when any confidence gate fails.
    """
    target_video = Path(target_video)
    reference_source = Path(reference_source or DEFAULT_REFERENCE)
    output = Path(output or calibration_path(target_video))
    if output.exists() and not force:
        raise RuntimeError(f"Calibration already exists: {output} (pass --force to replace it)")

    if reference_source.suffix.lower() == ".npz":
        reference_frame, reference_homography, reference_field_points, _ = (
            load_reference(reference_source))
        reference_description = str(reference_source)
    else:
        reference_video = reference_source
        reference_calibration = Path(
            reference_calibration or infer_reference_calibration(reference_video))
        if not reference_calibration.exists():
            raise RuntimeError(
                f"Missing trusted reference calibration: {reference_calibration}")
        reference = np.load(reference_calibration)
        reference_index = int(reference["frame_index"])
        reference_frame = _read_frame(reference_video, reference_index)
        reference_homography = np.asarray(reference["homography"], np.float64)
        reference_field_points = np.asarray(reference["field_points"], np.float32)
        reference_description = str(reference_video)

    candidates = []
    for frame_index in _candidate_frames(target_video, max_frames, step):
        target_frame = _read_frame(target_video, frame_index)
        match = match_frames(reference_frame, target_frame)
        if not _acceptable(match):
            continue
        transferred = match.homography @ reference_homography
        fitted, residual, line_points = refine(transferred, target_frame)
        if not np.isfinite(residual) or line_points < 60 or residual > 8.0:
            continue
        score = match.score
        candidate = (score, frame_index, target_frame, match,
                     fitted, float(residual), int(line_points))
        candidates.append(candidate)

    if not candidates:
        raise RuntimeError(
            "No trustworthy automatic calibration found. Try a wider reference "
            "clip or use python -m fieldtrack.calibrate for this clip.")

    # Starting early matters because the field tracker only moves forward and
    # marks every earlier frame stale.  Keep the earliest candidate whose
    # match is still close to the best observed quality; a weak opening
    # close-up will not beat a later wide frame through this gate.
    best_score = max(item[0] for item in candidates)
    strong = [item for item in candidates if item[0] >= 0.70 * best_score]
    best = min(strong, key=lambda item: item[1])

    _, frame_index, target_frame, match, fitted, residual, line_points = best
    field_points = reference_field_points
    projected = cv2.perspectiveTransform(
        field_points.reshape(-1, 1, 2), fitted.astype(np.float64))[:, 0, :]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        homography=fitted,
        field_points=field_points,
        screen_points=projected.astype(np.float32),
        inlier_mask=np.ones((len(field_points), 1), np.uint8),
        frame_index=frame_index,
        automatic=np.array(True),
        reference_source=np.array(reference_description),
        match_inliers=np.array(match.inliers),
        match_ratio=np.array(match.inlier_ratio),
        match_error=np.array(match.median_error),
        line_residual=np.array(residual),
    )
    preview = output.with_suffix(".preview.png")
    image = draw_field_grid(target_frame, create_field_grid(), fitted)
    image = draw_calibration_points(image, projected)
    cv2.imwrite(str(preview), image)
    return AutoCalibration(
        output=output,
        preview=preview,
        frame_index=frame_index,
        match=match,
        line_residual=residual,
        line_points=line_points,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", help="Target video to calibrate.")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE),
                        help=("Reusable field reference, or a video with a "
                              "trusted calibration. Default: "
                              f"{DEFAULT_REFERENCE}."))
    parser.add_argument("--reference-calibration", default=None,
                        help="Trusted .npz; default data/calibration/<reference>.npz.")
    parser.add_argument("--output", default=None,
                        help="Output .npz; default data/calibration/<video>.npz.")
    parser.add_argument("--max-frames", type=int, default=90,
                        help="Search this many frames from the start (default 90).")
    parser.add_argument("--step", type=int, default=10,
                        help="Test every Nth frame (default 10).")
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing target calibration.")
    args = parser.parse_args(argv)

    result = autocalibrate(
        args.video,
        args.reference,
        args.reference_calibration,
        args.output,
        args.max_frames,
        args.step,
        args.force,
    )
    match = result.match
    print(
        f"auto calibration frame {result.frame_index}: "
        f"{match.inliers}/{match.matches} feature inliers "
        f"({match.inlier_ratio:.2f}), median {match.median_error:.2f}px, "
        f"coverage {match.coverage_x:.2f}x{match.coverage_y:.2f}")
    print(
        f"painted-line check: {result.line_points} points, "
        f"median residual {result.line_residual:.2f}px")
    print(f"Saved {result.output} and {result.preview}")


if __name__ == "__main__":
    main()
