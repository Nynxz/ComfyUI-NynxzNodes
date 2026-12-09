#!/usr/bin/env python3
"""Checks for Two Stage Sigmas — the high/low split meets at one sigma with no gap or overlap.

Run: python scripts/check_two_stage_sigmas.py
"""

from __future__ import annotations

import unittest

import torch
from _harness import load

two = load("sampling._two_stage")


def simple(steps: int, shift: float = 1.0) -> torch.Tensor:
    """A flow-style schedule: linear t, shifted, ending at 0."""
    t = torch.linspace(1.0, 0.0, steps + 1)
    return shift * t / (1 + (shift - 1) * t)


def reference(high, low, pct):
    """`_build_sigma_pair` from Auryg/Krea-2-Two-Stage-Sampler@15aa493, on given schedules."""
    end = max(1, min(len(high) - 2, round((len(high) - 1) * pct / 100.0)))
    sigma = high[end].clone()
    if float(sigma) >= float(low[0]):
        raise ValueError("outside")
    candidates = [i for i in range(1, len(low) - 1) if float(low[i - 1]) > float(sigma)]
    if not candidates:
        raise ValueError("no candidate")
    start = min(candidates, key=lambda i: abs(float(low[i]) - float(sigma)))
    out = low[start:].clone()
    out[0] = sigma
    return high[: end + 1].clone(), out


class Split(unittest.TestCase):
    def test_single_schedule_splits_in_place(self):
        s = two.split(simple(50), None, 50)
        self.assertEqual(s.high.numel() - 1, 25)
        self.assertEqual(s.low.numel() - 1, 25)
        self.assertEqual(float(s.high[-1]), float(s.low[0]))

    def test_two_schedules_meet_at_the_handoff(self):
        for pct in (5, 25, 33, 50, 70, 95):
            s = two.split(simple(50, 3.0), simple(24, 3.0), pct)
            self.assertEqual(float(s.high[-1]), s.switch_sigma)
            self.assertEqual(float(s.low[0]), s.switch_sigma)
            self.assertTrue(bool((s.low[1:] < s.low[:-1]).all()), pct)
            self.assertEqual(float(s.low[-1]), 0.0)

    def test_low_resumes_at_nearest_step(self):
        # 50% of 50 steps is sigma 0.5; 24 steps has 0.5 at index 12.
        s = two.split(simple(50), simple(24), 50)
        self.assertEqual(s.low_start, 12)
        self.assertEqual(s.low.numel() - 1, 12)

    def test_zero_gives_everything_to_low(self):
        s = two.split(simple(50), simple(24), 0)
        self.assertEqual(s.high.numel(), 1)
        self.assertEqual(s.low.numel() - 1, 24)
        self.assertEqual(float(s.high[0]), float(s.low[0]))

    def test_hundred_gives_everything_to_high(self):
        s = two.split(simple(50), simple(24), 100)
        self.assertEqual(s.high.numel() - 1, 50)
        self.assertEqual(s.low.numel(), 1)

    def test_zero_runs_the_low_schedule_whole(self):
        low = simple(24, 3.0)
        s = two.split(simple(50, 3.0), low, 0)
        self.assertTrue(torch.equal(s.low, low))

    def test_each_stage_keeps_a_step_short_of_the_ends(self):
        s = two.split(simple(8), simple(24), 97)
        self.assertEqual(s.high.numel() - 1, 7)
        self.assertGreaterEqual(s.low.numel() - 1, 1)
        s = two.split(simple(50), simple(24), 0.5)
        self.assertEqual(s.high.numel() - 1, 1)

    def test_handoff_above_low_schedule_is_an_error(self):
        with self.assertRaises(ValueError):
            two.split(simple(50), torch.tensor([0.5, 0.25, 0.0]), 10)

    def test_matches_reference_handoff(self):
        for hs, ls in ((1, 1), (3, 3), (3, 1.15), (1.15, 1.15), (2, 3)):
            for hn, ln in ((50, 24), (30, 8), (20, 20), (50, 50), (8, 30)):
                for pct in range(1, 100):
                    high, low = simple(hn, hs), simple(ln, ls)
                    try:
                        want = reference(high, low, pct)
                    except ValueError:
                        with self.assertRaises(ValueError):
                            two.split(high, low, pct)
                        continue
                    got = two.split(high, low, pct)
                    self.assertTrue(torch.equal(want[0], got.high), (hs, ls, hn, ln, pct))
                    self.assertTrue(torch.equal(want[1], got.low), (hs, ls, hn, ln, pct))

    def test_rejects_rising_schedule(self):
        with self.assertRaises(ValueError):
            two.split(torch.tensor([0.0, 1.0]), None, 50)

    def test_resize_ends_high_at_zero_and_low_at_handoff(self):
        plain = two.split(simple(50, 3.0), simple(24, 3.0), 12)
        s = two.split(simple(50, 3.0), simple(24, 3.0), 12, high_to_zero=True)
        self.assertTrue(torch.equal(s.high[:-1], plain.high[:-1]))
        self.assertEqual(float(s.high[-1]), 0.0)
        self.assertTrue(torch.equal(s.low, plain.low))
        self.assertEqual(float(s.low[0]), s.switch_sigma)

    def test_inputs_are_left_alone(self):
        low = simple(24)
        before = low.clone()
        two.split(simple(50), low, 50)
        self.assertTrue(torch.equal(low, before))


if __name__ == "__main__":
    unittest.main()
