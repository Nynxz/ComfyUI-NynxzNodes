"""Scale Latent to Total Pixels — core's Scale Image to Total Pixels, for a LATENT."""

from __future__ import annotations

import comfy.utils
from comfy_api.latest import io

from .. import _categories
from .._base import NynxzNode
from ._total_pixels import target_pixels

UPSCALE_METHODS = ["nearest-exact", "bilinear", "area", "bicubic", "bislerp"]
DEFAULT_RATIO = 8
#: Channel counts of latents whose VAE downscales 16x (Flux 2, Wan 2.2); others are 8x.
RATIO_BY_CHANNELS = {128: 16, 48: 16}


def _ratio(latent: dict) -> int:
    """VAE spatial ratio: the latent's own record (empty latents carry one, samplers drop it),
    else guessed from its channel count."""
    ratio = latent.get("downscale_ratio_spacial")
    if isinstance(ratio, (int, float)) and ratio > 0:
        return int(ratio)
    return RATIO_BY_CHANNELS.get(int(latent["samples"].shape[1]), DEFAULT_RATIO)


class NynxzScaleLatentToTotalPixels(NynxzNode):
    CATEGORY = _categories.LATENT

    @classmethod
    def define_schema(cls) -> io.Schema:
        return cls.make_schema(
            node_id="Latent.ScaleToTotalPixels",
            display_name="Scale Latent to Total Pixels",
            description="Scales a latent so its decoded image has about `megapixels` million "
            "pixels, aspect kept, each side snapped to `resolution_steps` pixels. Sizes are in "
            "pixels: the VAE's spatial ratio comes from the latent, else its channel count "
            "(16x for Flux 2 and Wan 2.2, 8x otherwise).",
            inputs=[
                io.Latent.Input("samples"),
                io.Combo.Input("upscale_method", options=UPSCALE_METHODS, default="nearest-exact"),
                io.Float.Input("megapixels", default=1.0, min=0.01, max=16.0, step=0.01),
                io.Int.Input(
                    "resolution_steps",
                    default=16,
                    min=1,
                    max=256,
                    advanced=True,
                    tooltip="Snap each side to a multiple of this many pixels. Rounded up to a "
                    "multiple of the VAE's spatial ratio so the latent stays whole.",
                ),
            ],
            outputs=[io.Latent.Output("latent", display_name="LATENT")],
        )

    @classmethod
    def execute(cls, samples, upscale_method, megapixels, resolution_steps) -> io.NodeOutput:
        latent = samples["samples"]
        ratio = _ratio(samples)
        width, height = target_pixels(
            latent.shape[-1] * ratio,
            latent.shape[-2] * ratio,
            megapixels,
            resolution_steps,
            ratio,
        )
        out = samples.copy()
        out["samples"] = comfy.utils.common_upscale(
            latent, width // ratio, height // ratio, upscale_method, "disabled"
        )
        return io.NodeOutput(out)
