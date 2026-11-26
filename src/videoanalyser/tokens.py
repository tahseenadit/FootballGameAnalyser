"""Visual-token planning estimates: N_visual ~= H*W / P^2."""

from __future__ import annotations

import math

from .config import SchedulerConfig, TokenModel


def estimate_visual_tokens(
    height: int,
    width: int,
    patch_size: int = 14,
    merge: int = 1,
    extra_tokens: int = 0,
) -> int:
    """Estimate visual tokens for one image before model-specific resizing.

    Partial patches are counted as whole patches (ceil), which matches how most
    encoders pad. ``merge`` divides by merge**2 for spatial patch merging.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if patch_size <= 0 or merge <= 0:
        raise ValueError("patch_size and merge must be positive")
    patches = math.ceil(height / patch_size) * math.ceil(width / patch_size)
    return math.ceil(patches / (merge * merge)) + extra_tokens


def tokens_per_frame(height: int, width: int, model: TokenModel) -> int:
    if model.tokens_per_frame_override is not None:
        return model.tokens_per_frame_override
    return estimate_visual_tokens(
        height, width, model.patch_size, model.merge, model.extra_tokens_per_image
    )


def request_cost(n_frames: int, frame_tokens: int, sched: SchedulerConfig) -> int:
    """Tokens one request occupies: visual + prompt + generated output (KV cache)."""
    return n_frames * frame_tokens + sched.prompt_tokens_estimate + sched.max_output_tokens


def max_frames_in_budget(budget: int, height: int, width: int, patch_size: int = 14) -> int:
    """Theoretical upper bound counting only image patches (as in the study table)."""
    return budget // estimate_visual_tokens(height, width, patch_size)
