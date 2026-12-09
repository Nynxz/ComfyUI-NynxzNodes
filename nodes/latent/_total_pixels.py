"""Target size for scaling to a pixel budget — pure math, no ComfyUI imports.

Same formula as core's Scale Image to Total Pixels, worked in pixels (latent size x the VAE's
spatial ratio) so `megapixels` and `resolution_steps` mean the same thing on an image or a latent.
"""

from __future__ import annotations

import math


def pixel_step(resolution_steps: int, ratio: int) -> int:
    """Snap granularity in pixels: a multiple of `resolution_steps` the latent grid can hold."""
    return math.lcm(max(1, int(resolution_steps)), max(1, int(ratio)))


def target_pixels(
    width: int, height: int, megapixels: float, resolution_steps: int, ratio: int = 1
) -> tuple[int, int]:
    """`(width, height)` in pixels with about `megapixels` x 1024^2 pixels, aspect kept, each side
    a multiple of `pixel_step` (at least one step)."""
    step = pixel_step(resolution_steps, ratio)
    scale = math.sqrt(megapixels * 1024 * 1024 / (width * height))
    w = max(step, round(width * scale / step) * step)
    h = max(step, round(height * scale / step) * step)
    return int(w), int(h)
