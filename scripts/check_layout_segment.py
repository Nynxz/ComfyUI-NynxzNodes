#!/usr/bin/env python3
"""Box-cropped SAM3 segmentation checks (`nodes/fresco/_segment.py`).

Verifies SAM3 only sees the bounding box's cropped pixels (never the full canvas), click points
translate cleanly to crop-local pixel coordinates, and empty detections return None.
"""

from __future__ import annotations

import json
import sys
import types
import unittest

import torch
from _harness import ROOT, load

segment_mod = load("fresco._segment")


class SegmentCropTests(unittest.TestCase):
    def test_text_capture_crops_to_bounding_box_before_sam3(self):
        # Image with bright red subject on left (x < 50) and bright blue subject on right (x >= 50)
        image = torch.zeros((1, 100, 100, 3), dtype=torch.float32)
        image[0, :, :50, 0] = 1.0
        image[0, :, 50:, 2] = 1.0

        seen = {}
        fake_detect = types.ModuleType(f"{ROOT}.sam3._detect")
        fake_prompt = types.ModuleType(f"{ROOT}.sam3._prompt")
        fake_prompt.parse = lambda s: [s]

        def detect(model, clip, crop, terms):
            seen["shape"] = tuple(crop.shape)
            seen["blue_mean"] = float(crop[..., 2].mean())
            seen["red_mean"] = float(crop[..., 0].mean())
            seen["terms"] = terms
            h, w = crop.shape[1], crop.shape[2]
            m = torch.zeros((1, h, w), dtype=torch.float32)
            m[0, 10:40, 10:40] = 1.0
            return m, []

        fake_detect.detect = detect
        sam3_pkg = types.ModuleType(f"{ROOT}.sam3")
        sam3_pkg.__path__ = []
        sam3_pkg._detect = fake_detect
        sam3_pkg._prompt = fake_prompt

        prev = {
            k: sys.modules.get(k)
            for k in (f"{ROOT}.sam3", f"{ROOT}.sam3._detect", f"{ROOT}.sam3._prompt")
        }
        sys.modules[f"{ROOT}.sam3"] = sam3_pkg
        sys.modules[f"{ROOT}.sam3._detect"] = fake_detect
        sys.modules[f"{ROOT}.sam3._prompt"] = fake_prompt
        try:
            layer = {"x": 0.5, "y": 0.2, "w": 0.5, "h": 0.6, "capture": "person", "points": []}
            out = segment_mod.segment(object(), object(), image, layer)
        finally:
            for k, v in prev.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        # SAM3 only ever received the right-hand box crop (60x50), pure blue, zero red!
        self.assertEqual(seen["shape"], (1, 60, 50, 3))
        self.assertAlmostEqual(seen["blue_mean"], 1.0)
        self.assertAlmostEqual(seen["red_mean"], 0.0)
        self.assertIsNotNone(out)
        self.assertEqual(tuple(out.shape), (100, 100))
        # Mask placed back at [top=20..80, left=50..100], zero on the left half
        self.assertEqual(float(out[:, :50].sum()), 0.0)
        self.assertEqual(float(out[30:60, 60:90].mean()), 1.0)

    def test_click_points_translate_to_crop_coords_and_drop_outside(self):
        image = torch.zeros((1, 100, 200, 3), dtype=torch.float32)
        seen = {}

        class FakeSAM3Detect:
            @staticmethod
            def execute(model, crop, positive_coords=None, negative_coords=None):
                seen["shape"] = tuple(crop.shape)
                seen["pos"] = json.loads(positive_coords) if positive_coords else []
                seen["neg"] = json.loads(negative_coords) if negative_coords else []
                m = torch.ones((1, crop.shape[1], crop.shape[2]), dtype=torch.float32)
                return types.SimpleNamespace(result=[m])

        comfy_extras = types.ModuleType("comfy_extras")
        comfy_extras.__path__ = []
        nodes_sam3 = types.ModuleType("comfy_extras.nodes_sam3")
        nodes_sam3.SAM3_Detect = FakeSAM3Detect
        prev = {k: sys.modules.get(k) for k in ("comfy_extras", "comfy_extras.nodes_sam3")}
        sys.modules["comfy_extras"] = comfy_extras
        sys.modules["comfy_extras.nodes_sam3"] = nodes_sam3
        try:
            # Box covers x in [100..200], y in [20..80] -> 60x100 crop
            layer = {
                "x": 0.5,
                "y": 0.2,
                "w": 0.5,
                "h": 0.6,
                "capture": "",
                "points": [
                    {"x": 0.75, "y": 0.5, "include": True},  # px=(150, 50) -> crop=(50, 30)
                    {"x": 0.6, "y": 0.3, "include": False},  # px=(120, 30) -> crop=(20, 10)
                    {"x": 0.1, "y": 0.5, "include": True},  # outside box -> dropped
                ],
            }
            out = segment_mod.segment(object(), None, image, layer)
        finally:
            for k, v in prev.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        self.assertEqual(seen["shape"], (1, 60, 100, 3))
        self.assertEqual(seen["pos"], [{"x": 50.0, "y": 30.0}])
        self.assertEqual(seen["neg"], [{"x": 20.0, "y": 10.0}])
        self.assertIsNotNone(out)
        self.assertEqual(float(out[20:80, 100:200].mean()), 1.0)
        self.assertEqual(float(out[:, :100].sum()), 0.0)

    def test_empty_sam3_mask_returns_none(self):
        image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        fake_detect = types.ModuleType(f"{ROOT}.sam3._detect")
        fake_prompt = types.ModuleType(f"{ROOT}.sam3._prompt")
        fake_prompt.parse = lambda s: [s]
        fake_detect.detect = lambda m, c, crop, terms: (
            torch.zeros((1, crop.shape[1], crop.shape[2]), dtype=torch.float32),
            [],
        )
        sam3_pkg = types.ModuleType(f"{ROOT}.sam3")
        sam3_pkg.__path__ = []
        sam3_pkg._detect = fake_detect
        sam3_pkg._prompt = fake_prompt

        prev = {
            k: sys.modules.get(k)
            for k in (f"{ROOT}.sam3", f"{ROOT}.sam3._detect", f"{ROOT}.sam3._prompt")
        }
        sys.modules[f"{ROOT}.sam3"] = sam3_pkg
        sys.modules[f"{ROOT}.sam3._detect"] = fake_detect
        sys.modules[f"{ROOT}.sam3._prompt"] = fake_prompt
        try:
            layer = {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5, "capture": "dog", "points": []}
            out = segment_mod.segment(object(), object(), image, layer)
        finally:
            for k, v in prev.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
