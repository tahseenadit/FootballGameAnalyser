from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TokenModel:
    """Planning estimate of visual tokens per frame.

    N_visual ~= ceil(H / P) * ceil(W / P) / merge**2

    ``patch_size`` is the vision encoder patch size P. ``merge`` is any spatial
    patch merging the model applies after the encoder (e.g. Qwen2-VL merges
    2x2 patches, so merge=2). Use ``experiments/measure_visual_tokens.py`` to
    replace this estimate with measured numbers for your model, then pass the
    measured value via ``tokens_per_frame_override``.
    """

    patch_size: int = 14
    merge: int = 1
    extra_tokens_per_image: int = 2  # e.g. <vision_start>/<vision_end> markers
    tokens_per_frame_override: int | None = None


@dataclass
class SamplerConfig:
    fps: float = 2.0  # sampled frames per second of source video
    width: int = 224  # downscaled width (pixels)
    height: int | None = None  # None -> keep aspect ratio
    realtime: bool = False  # pace output to wall clock (simulate a live camera)
    max_frames: int | None = None


@dataclass
class SchedulerConfig:
    # Approach B: one frame per request. Set frames_per_request to 2 or 3 to
    # send consecutive frames in one prompt (motion-aware mode).
    frames_per_request: int = 1
    max_concurrent_requests: int = 4
    visual_token_budget: int = 4096  # max visual+text tokens in flight
    max_output_tokens: int = 8
    prompt_tokens_estimate: int = 24  # text prompt + chat template overhead
    request_timeout_s: float = 30.0


@dataclass
class PipelineConfig:
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    tokens: TokenModel = field(default_factory=TokenModel)
    queue_size: int = 10
    temporal_window: int = 8  # number of ordered descriptions the temporal stage reads
