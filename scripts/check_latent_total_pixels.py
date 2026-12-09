#!/usr/bin/env python3
"""Checks for Scale Latent to Total Pixels' size math.

Run: python scripts/check_latent_total_pixels.py
"""

from __future__ import annotations

import unittest

from _harness import load

tp = load("latent._total_pixels")


class Size(unittest.TestCase):
    def test_matches_core_formula_at_step_one(self):
        # Core: round(w * sqrt(mp*1024^2 / (w*h))), 1024x1024 at 1 MP stays put.
        self.assertEqual(tp.target_pixels(1024, 1024, 1.0, 1), (1024, 1024))
        self.assertEqual(tp.target_pixels(512, 512, 1.0, 1), (1024, 1024))

    def test_keeps_aspect_and_budget(self):
        w, h = tp.target_pixels(832, 1216, 2.0, 16, 8)
        self.assertAlmostEqual(w / h, 832 / 1216, delta=0.02)
        self.assertAlmostEqual(w * h / 1024**2, 2.0, delta=0.05)

    def test_sides_snap_to_steps_and_ratio(self):
        for steps, ratio in ((1, 8), (16, 8), (64, 8), (24, 16), (10, 8)):
            w, h = tp.target_pixels(1000, 700, 1.3, steps, ratio)
            for side in (w, h):
                self.assertEqual(side % steps, 0, (steps, ratio))
                self.assertEqual(side % ratio, 0, (steps, ratio))

    def test_never_below_one_step(self):
        self.assertEqual(tp.target_pixels(4096, 64, 0.01, 64, 8), (832, 64))

    def test_pixel_step_is_lcm(self):
        self.assertEqual(tp.pixel_step(16, 8), 16)
        self.assertEqual(tp.pixel_step(24, 16), 48)
        self.assertEqual(tp.pixel_step(1, 16), 16)


if __name__ == "__main__":
    unittest.main()
