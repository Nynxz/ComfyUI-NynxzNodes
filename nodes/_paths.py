"""Files a workflow names, kept inside ComfyUI's input, output and temp folders.

A widget value comes from whoever shared the workflow, and a custom widget type isn't checked
against a list of files the way a stock combo is, so the pack checks where a name leads itself
instead of trusting each ComfyUI version's own guard.
"""

from __future__ import annotations

import os

import folder_paths


def _roots() -> list[str]:
    roots: list[str] = []
    for d in (
        folder_paths.get_input_directory(),
        folder_paths.get_output_directory(),
        folder_paths.get_temp_directory(),
    ):
        for candidate in (os.path.abspath(d), os.path.realpath(d)):
            if candidate not in roots:
                roots.append(candidate)
    return roots


def _is_within(root: str, path: str) -> bool:
    """Whether `path` is `root` or inside it; returns False across Windows drives instead of raising."""
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives (Windows)
        return False


def media_file(annotated: str) -> str | None:
    """The file an annotated name (`sub/a.png`, `a.png [output]`) names, or None when it's
    missing, absolute, climbs out with `..`, or escapes the input, output and temp folders.

    Containment is checked on normalized lexical paths (`abspath`) rather than `realpath` so
    user-created symlinks and Windows directory junctions inside `input/`/`output/`/`temp/`
    (including junctions pointing to another drive) keep working, while `..`, absolute paths,
    drive prefixes, and null bytes remain blocked.
    """
    if not annotated:
        return None
    name = str(annotated).strip()
    if "\0" in name:
        return None
    bare = name.rsplit(" [", 1)[0] if name.endswith("]") else name
    drive, _ = os.path.splitdrive(bare)
    if drive or os.path.isabs(bare) or "\\" in bare or ".." in bare.replace("\\", "/").split("/"):
        return None
    try:
        path = folder_paths.get_annotated_filepath(name)
    except Exception:  # noqa: BLE001 - a malformed name is just not a file
        return None
    if not path:
        return None
    norm = os.path.abspath(path)
    inside = any(_is_within(root, norm) for root in _roots())
    return norm if inside and os.path.isfile(norm) else None
