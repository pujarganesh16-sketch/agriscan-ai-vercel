import unittest
import numpy as np
from PIL import Image

from app import image_quality_report, _uncertainty


class EnhancedMetricTests(unittest.TestCase):
    def test_quality_report_exposes_additional_image_observations(self):
        image = Image.new("RGB", (320, 240), (45, 125, 65))
        report = image_quality_report(image)
        required = {
            "width", "height", "brightness", "contrast", "sharpness_indicator",
            "green_fraction", "grayscale_entropy_bits", "mean_red", "mean_green",
            "mean_blue", "mean_saturation", "dark_pixel_fraction",
            "highlight_pixel_fraction",
        }
        self.assertTrue(required.issubset(report.keys()))
        self.assertEqual(report["width"], 320)
        self.assertEqual(report["height"], 240)
        for key in required - {"width", "height"}:
            self.assertTrue(np.isfinite(float(report[key])), key)

    def test_uncertainty_metrics_are_bounded(self):
        result = _uncertainty(np.array([0.70, 0.20, 0.10], dtype=float))
        self.assertGreaterEqual(result["top_two_margin"], 0.0)
        self.assertLessEqual(result["top_two_margin"], 1.0)
        self.assertGreaterEqual(result["normalized_entropy"], 0.0)
        self.assertLessEqual(result["normalized_entropy"], 1.0)


if __name__ == "__main__":
    unittest.main()
