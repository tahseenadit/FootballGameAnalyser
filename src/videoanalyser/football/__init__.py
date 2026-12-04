"""Football event detection: players + ball -> teams -> possession -> pass / dribble / interception.

Rule-based on purpose: once positions are known, these events are distance and
time thresholds, which run in microseconds and give the same answer every time.
An LLM can optionally turn detected events into commentary (see ``commentary``).
"""

from .ball import BallState, BallTracker
from .config import FootballConfig
from .events import Event, EventKind, PossessionDetector
from .geometry import GroundMapper
from .teams import TeamClassifier
from .types import Detection

__all__ = [
    "BallState",
    "BallTracker",
    "Detection",
    "Event",
    "EventKind",
    "FootballConfig",
    "GroundMapper",
    "PossessionDetector",
    "TeamClassifier",
]
