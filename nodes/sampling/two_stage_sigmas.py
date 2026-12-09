"""Two Stage Sigmas — split one or two sigma schedules into high and low stages at a percent."""

from __future__ import annotations

from comfy_api.latest import io

from .. import _categories
from .._base import NynxzNode
from ._two_stage import split


class NynxzTwoStageSigmas(NynxzNode):
    CATEGORY = _categories.SAMPLING

    @classmethod
    def define_schema(cls) -> io.Schema:
        return cls.make_schema(
            node_id="Sampling.TwoStageSigmas",
            display_name="Two Stage Sigmas",
            description="Splits sampling into a high and a low stage at `switch_at` percent of the "
            "high schedule's steps. Wire a second schedule into low_sigmas to run the low stage "
            "at its own step count: it starts at its step nearest the handoff sigma, snapped to "
            "it, so the stages meet exactly. Without it, the high schedule is split in two.",
            inputs=[
                io.Sigmas.Input(
                    "high_sigmas",
                    tooltip="Schedule for the high (early, noisy) stage, e.g. simple at 50 steps.",
                ),
                io.Float.Input(
                    "switch_at",
                    default=50.0,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    tooltip="Percent of the high schedule's steps run by the high stage. 0 = the "
                    "low stage does everything, 100 = the high stage does everything.",
                ),
                io.Sigmas.Input(
                    "low_sigmas",
                    optional=True,
                    tooltip="Optional schedule for the low (late) stage, e.g. simple at 24 steps. "
                    "Use the same model sampling/shift as the high schedule so they line up. "
                    "Unwired, the rest of high_sigmas is used.",
                ),
                io.Boolean.Input(
                    "resize_between_stages",
                    default=False,
                    advanced=True,
                    tooltip="Turn on when the latent is resized between the stages. The high stage "
                    "then ends at sigma 0, returning a clean latent: resize that, and sample the "
                    "low stage with noise ON and the same seed. Off: it ends at the handoff, and "
                    "the low stage continues from its noisy output with noise off.",
                ),
            ],
            outputs=[
                io.Sigmas.Output("high_out", display_name="high_sigmas"),
                io.Sigmas.Output("low_out", display_name="low_sigmas"),
            ],
        )

    @classmethod
    def execute(
        cls, high_sigmas, switch_at, low_sigmas=None, resize_between_stages=False
    ) -> io.NodeOutput:
        s = split(high_sigmas, low_sigmas, switch_at, resize_between_stages)
        return io.NodeOutput(s.high, s.low)
