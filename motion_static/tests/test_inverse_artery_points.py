"""Artery segment points: one pixel per segment, naming by depth, pixel rendering and the breath mean."""
import unittest

import numpy as np
import torch

from motion_static.evaluation import inverse_artery_points as ap
from motion_static.tests.test_inverse_evaluate import _Field, _Partitions


class SegmentPointTests(unittest.TestCase):
    def test_one_pixel_per_segment(self):
        # Segment 1: a wide vessel, rows 2-6 x columns 2-6 at every phase; its deepest pixel (4, 4)
        # wins the tie among the pixels with mean indicator 1. Segment 2: a one-pixel vessel at row 10
        # moving across columns 10, 11, 11 with half volume at column 12 in the last phase; column 11
        # has the highest mean indicator (2/3).
        artery = np.zeros((14, 16, 3))
        artery[2:7, 2:7, :] = 1.
        artery[10, 10, 0] = artery[10, 11, 1] = artery[10, 11, 2] = 1.
        artery[10, 12, 2] = 0.5
        points = ap.artery_segment_points(artery)
        self.assertEqual([(p["row"], p["col"]) for p in points], [(4, 4), (10, 11)])
        self.assertEqual([p["phases_wholly_inside"] for p in points], [3, 2])
        self.assertAlmostEqual(points[1]["mean_indicator"], 2 / 3)
        self.assertEqual(points[1]["segment_pixels"], 3)

    def test_named_from_the_shallowest(self):
        points = [dict(row=1, col=1), dict(row=5, col=5), dict(row=2, col=8)]
        depth = np.zeros((10, 10)); depth[1, 1], depth[5, 5], depth[2, 8] = 3., 1., 2.
        named = ap.name_by_depth(points, depth)
        self.assertEqual({name: (p["row"], p["col"]) for name, p in named.items()},
                         {"A": (5, 5), "B": (2, 8), "C": (1, 1)})


class RenderPixelTests(unittest.TestCase):
    def test_pixels_equal_whole_frames(self):
        x, y, t = np.arange(6) * 0.5, np.arange(4) * 0.25, np.linspace(-1, 1, 5)
        rows, cols = np.array([3, 0, 3]), np.array([1, 4, 5])
        expected = x[cols][None, :] + 10 * y[rows][None, :] + 100 * t[:, None]
        for model in (_Field(), _Partitions(x, y)):
            with self.subTest(type(model).__name__):
                values = ap.render_pixels(model, x, y, rows, cols, t, torch.device("cpu"))
                np.testing.assert_allclose(values, expected, rtol=1e-6, atol=1e-5)


class BreathMeanTests(unittest.TestCase):
    def test_centred_mean_over_one_period(self):
        curve = np.arange(10.)
        smooth = ap.breath_mean(curve, 4)
        self.assertTrue(np.isnan(smooth[:2]).all() and np.isnan(smooth[-1]))
        np.testing.assert_allclose(smooth[2:9], np.arange(7) + 1.5)  # mean of frames i-2 .. i+1


if __name__ == "__main__":
    unittest.main()
