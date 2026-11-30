#!/usr/bin/env python3
"""Path guard checks for `nodes/_paths.py` (including symlinks/junctions and Windows drives)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from _harness import load


def _install_folder_paths(base: Path):
    inp = base / "input"
    out = base / "output"
    tmp = base / "temp"
    for d in (inp, out, tmp):
        d.mkdir(parents=True, exist_ok=True)
    dirs = {"input": str(inp), "output": str(out), "temp": str(tmp)}

    mod = types.ModuleType("folder_paths")
    mod.get_input_directory = lambda: dirs["input"]
    mod.get_output_directory = lambda: dirs["output"]
    mod.get_temp_directory = lambda: dirs["temp"]

    def get_annotated_filepath(name: str) -> str:
        folder = "input"
        rel = name
        if name.endswith("]") and " [" in name:
            rel, tag = name.rsplit(" [", 1)
            folder = tag[:-1]
        return os.path.join(dirs[folder], rel)

    mod.get_annotated_filepath = get_annotated_filepath
    return mod, inp, out, tmp


class MediaPathTests(unittest.TestCase):
    def test_symlinked_subfolder_outside_input_is_allowed_while_traversal_is_blocked(self):
        with tempfile.TemporaryDirectory() as root_str, tempfile.TemporaryDirectory() as other_str:
            root = Path(root_str)
            other = Path(other_str)
            target_file = other / "linked.png"
            target_file.write_bytes(b"png")

            mod, inp, out, _ = _install_folder_paths(root)
            (inp / "plain.png").write_bytes(b"png")
            (out / "rendered.png").write_bytes(b"png")
            os.symlink(other, inp / "junction")

            prev = sys.modules.get("folder_paths")
            sys.modules["folder_paths"] = mod
            try:
                paths = load("_paths")
                paths.folder_paths = mod

                # Normal file & annotated output file work
                self.assertEqual(paths.media_file("plain.png"), str(inp / "plain.png"))
                self.assertEqual(
                    paths.media_file("rendered.png [output]"), str(out / "rendered.png")
                )

                # Symlinked / junctioned subfolder inside input/ resolves cleanly
                self.assertEqual(
                    paths.media_file("junction/linked.png"), str(inp / "junction" / "linked.png")
                )

                # Traversal, absolute paths, backslashes, and null bytes stay blocked
                self.assertIsNone(paths.media_file("../secret.png"))
                self.assertIsNone(paths.media_file("junction/../../secret.png"))
                self.assertIsNone(paths.media_file(str(target_file)))
                self.assertIsNone(paths.media_file("plain.png\0"))
                self.assertIsNone(paths.media_file("sub\\plain.png"))
            finally:
                if prev is None:
                    sys.modules.pop("folder_paths", None)
                else:
                    sys.modules["folder_paths"] = prev

    def test_is_within_handles_windows_cross_drive_value_error(self):
        with tempfile.TemporaryDirectory() as root_str:
            mod, _, _, _ = _install_folder_paths(Path(root_str))
            prev = sys.modules.get("folder_paths")
            sys.modules["folder_paths"] = mod
            try:
                paths = load("_paths")
                with mock.patch.object(
                    os.path, "commonpath", side_effect=ValueError("Paths don't have the same drive")
                ):
                    self.assertFalse(paths._is_within("C:\\ComfyUI\\input", "D:\\refs\\a.png"))
            finally:
                if prev is None:
                    sys.modules.pop("folder_paths", None)
                else:
                    sys.modules["folder_paths"] = prev


if __name__ == "__main__":
    unittest.main(verbosity=2)
