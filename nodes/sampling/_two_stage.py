"""Splitting two sigma schedules at one handoff sigma — pure torch, no ComfyUI imports.

The high schedule is cut at `switch_at` percent of its steps; the sigma there is the handoff. The
low schedule picks up at its own step nearest that sigma, with that step snapped to the handoff so
the two stages meet exactly.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class Split(NamedTuple):
    high: torch.Tensor
    low: torch.Tensor
    switch_sigma: float
    switch_step: int  # steps the high stage runs
    low_start: int  # index in the low schedule the low stage starts from; -1 when it has none


def _schedule(sigmas: torch.Tensor, name: str) -> torch.Tensor:
    s = sigmas.detach().flatten().float().cpu()
    if s.numel() < 2:
        raise ValueError(f"{name} needs at least one step (two sigmas), got {s.numel()}.")
    if bool((s[1:] > s[:-1]).any()):
        raise ValueError(f"{name} must run from high sigma to low.")
    return s


def switch_index(steps: int, switch_at: float) -> int:
    """High-stage step count for `switch_at` percent (0..100) of `steps`. Strictly between 0 and
    100 it is clamped to [1, steps - 1], so each stage keeps at least one step."""
    pct = float(switch_at)
    if pct <= 0.0:
        return 0
    if pct >= 100.0:
        return steps
    return min(max(round(steps * pct / 100.0), 1), max(steps - 1, 1))


def low_start_index(low: torch.Tensor, sigma: float) -> int:
    """Index of the low step to start from: among non-terminal steps after the first whose previous
    sigma is above `sigma`, the one nearest `sigma` (first on a tie)."""
    if sigma >= float(low[0]):
        raise ValueError(
            "The handoff sigma is at or above the start of low_sigmas. Build both schedules with "
            "the same model sampling/shift, or move switch_at later."
        )
    candidates = [i for i in range(1, low.numel() - 1) if float(low[i - 1]) > sigma]
    if not candidates:
        raise ValueError(
            "low_sigmas has no step to hand off to here. Give it more steps or move switch_at "
            "earlier."
        )
    return min(candidates, key=lambda i: abs(float(low[i]) - sigma))


def split(
    high_sigmas: torch.Tensor,
    low_sigmas: torch.Tensor | None,
    switch_at: float,
    high_to_zero: bool = False,
) -> Split:
    """`high_sigmas` up to the handoff, and `low_sigmas` (or the rest of `high_sigmas`) from it.

    At 0 the low schedule runs whole; at 100 the high one does and low is just its last sigma.
    `high_to_zero` ends the high stage at sigma 0 instead of the handoff, so it returns a clean
    latent to resize and re-noise at the handoff.
    """
    high = _schedule(high_sigmas, "high_sigmas")
    low = None if low_sigmas is None else _schedule(low_sigmas, "low_sigmas")
    steps = high.numel() - 1
    end = switch_index(steps, switch_at)

    if end == 0:
        whole = high if low is None else low
        return Split(whole[:1].clone(), whole.clone(), float(whole[0]), 0, 0)
    if end == steps:
        return Split(high.clone(), high[-1:].clone(), float(high[-1]), steps, -1)

    sigma = high[end].clone()
    high_out = high[: end + 1].clone()
    if high_to_zero:
        high_out[-1] = 0.0
    if low is None:
        return Split(high_out, high[end:].clone(), float(sigma), end, end)

    start = low_start_index(low, float(sigma))
    low_out = low[start:].clone()
    low_out[0] = sigma
    return Split(high_out, low_out, float(sigma), end, start)
