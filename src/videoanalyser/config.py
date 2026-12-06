from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SamplerConfig:
    fps: float = 2.0  # sampled frames per second of source video
    width: int = 224  # downscaled width (pixels)
    height: int | None = None  # None -> keep aspect ratio
    realtime: bool = False  # pace output to wall clock (simulate a live camera)
    max_frames: int | None = None
