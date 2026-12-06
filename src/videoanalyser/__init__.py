"""Live football analyser: share a match, see passes, dribbles and interceptions as they happen."""

from .config import SamplerConfig
from .frame_queue import DropOldestQueue
from .frames import Frame

__all__ = ["DropOldestQueue", "Frame", "SamplerConfig"]
__version__ = "0.2.0"
