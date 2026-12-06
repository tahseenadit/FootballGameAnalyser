"""Pass / dribble / interception events and the player positions they are judged from."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum



class EventKind(str, Enum):
    PASS = "pass"
    DRIBBLE = "dribble"
    INTERCEPTION = "interception"


@dataclass(frozen=True)
class PlayerPos:
    track_id: int
    team: str
    ground: tuple[float, float]
    sure: bool = True  # team backed by enough agreeing jersey-colour votes


@dataclass(frozen=True)
class Event:
    kind: EventKind
    t: float  # when the event was confirmed
    t_start: float  # when it began (ball release / start of carry)
    from_id: int | None
    to_id: int | None
    from_team: str | None
    to_team: str | None
    distance_m: float = 0.0
    peak_speed_mps: float = 0.0

    @property
    def text(self) -> str:
        if self.kind is EventKind.DRIBBLE:
            return f"Dribble: Team {self.from_team} #{self.from_id} ({self.distance_m:.0f} m)"
        if self.kind is EventKind.PASS:
            return f"Pass: Team {self.from_team} #{self.from_id} -> #{self.to_id} ({self.distance_m:.0f} m)"
        return f"Interception: Team {self.to_team} #{self.to_id} wins it from #{self.from_id}"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind.value,
            "t": round(self.t, 3),
            "t_start": round(self.t_start, 3),
            "from_id": self.from_id,
            "to_id": self.to_id,
            "from_team": self.from_team,
            "to_team": self.to_team,
            "distance_m": round(self.distance_m, 2),
            "peak_speed_mps": round(self.peak_speed_mps, 2),
            "text": self.text,
        }
