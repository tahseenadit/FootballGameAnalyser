"""Football event detection: players + ball -> teams -> possession -> pass / dribble / interception.

yolo11n finds the players on the whole frame and the ball in a 2x zoom window on
the ball's predicted path. The shortest player-to-ball line in each frame decides
the label: same player = dribble, same team = pass, other team = interception.
"""

from .ball import BallState, BallTracker
from .config import FootballConfig
from .events import Event, EventKind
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
    "TeamClassifier",
]
