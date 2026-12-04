"""VideoAnalyser: sampler -> bounded queue -> token-budget VLM scheduler -> temporal stage."""

from .config import PipelineConfig, SamplerConfig, SchedulerConfig, TokenModel
from .frames import Frame, FrameDescription
from .frame_queue import DropOldestQueue
from .tokens import estimate_visual_tokens, max_frames_in_budget

__all__ = [
    "PipelineConfig",
    "SamplerConfig",
    "SchedulerConfig",
    "TokenModel",
    "Frame",
    "FrameDescription",
    "DropOldestQueue",
    "estimate_visual_tokens",
    "max_frames_in_budget",
]
__version__ = "0.1.0"
