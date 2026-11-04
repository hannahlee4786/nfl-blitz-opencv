import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from fieldtrack.autocalibrate import feature_mask, match_frames
from fieldtrack.reference import load_reference, write_reference_bundle


class AutoCalibrationTests(unittest.TestCase):
    def synthetic_field(self):
        rng = np.random.default_rng(401)
        image = np.full((480, 720, 3), (72, 112, 55), np.uint8)
        for row in (90, 145, 215, 305, 415):
            cv2.line(image, (20, row), (700, row), (225, 225, 225), 4)
        # Unique field-fixed texture makes the expected screen warp observable;
        # repeated yard lines alone intentionally cannot establish an offset.
        for _ in range(450):
            x = int(rng.integers(25, 695))
            y = int(rng.integers(35, 420))
            radius = int(rng.integers(1, 5))
            shade = int(rng.integers(35, 210))
            cv2.circle(image, (x, y), radius,
                       (shade // 2, shade, shade // 2), -1)
        cv2.putText(image, "50", (315, 260), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (240, 240, 240), 4, cv2.LINE_AA)
        return image

    def test_feature_mask_excludes_hud_and_bottom_banner(self):
        image = self.synthetic_field()
        mask = feature_mask(image)
        self.assertEqual(mask[10, 10], 0)
        self.assertEqual(mask[-10, image.shape[1] // 2], 0)
        self.assertGreater(mask[image.shape[0] // 2, image.shape[1] // 2], 0)

    def test_recovers_projective_screen_transfer(self):
        reference = self.synthetic_field()
        truth = np.array([
            [0.98, 0.018, 13.0],
            [-0.012, 1.01, 7.0],
            [0.000025, -0.000035, 1.0],
        ], np.float64)
        target = cv2.warpPerspective(
            reference, truth, (reference.shape[1], reference.shape[0]))
        match = match_frames(reference, target)
        self.assertIsNotNone(match)
        self.assertGreater(match.inliers, 100)

        points = np.array([
            [100, 100], [600, 100], [600, 380], [100, 380], [360, 240],
        ], np.float32).reshape(-1, 1, 2)
        expected = cv2.perspectiveTransform(points, truth)
        actual = cv2.perspectiveTransform(points, match.homography)
        error = np.linalg.norm(expected[:, 0] - actual[:, 0], axis=1)
        self.assertLess(float(np.median(error)), 1.0)

    def test_round_trips_reusable_reference_bundle(self):
        frame = self.synthetic_field()
        calibration = {
            "homography": np.eye(3),
            "field_points": np.array([[30, 14], [30, 38]], np.float32),
            "screen_points": np.array([[100, 100], [500, 100]], np.float32),
            "inlier_mask": np.ones((2, 1), np.uint8),
            "frame_index": np.array(7),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "field_reference.npz"
            write_reference_bundle(output, frame, calibration, "trusted.mov")
            decoded, homography, field_points, source = load_reference(output)
        self.assertEqual(decoded.shape, frame.shape)
        self.assertTrue(np.allclose(homography, np.eye(3)))
        self.assertTrue(np.array_equal(field_points, calibration["field_points"]))
        self.assertEqual(source, "trusted.mov")


if __name__ == "__main__":
    unittest.main()
