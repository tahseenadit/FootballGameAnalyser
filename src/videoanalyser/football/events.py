"""Possession state machine that turns positions into pass / dribble / interception.

Each frame:

1. The candidate possessor is the nearest team-assigned player whose feet are
   within ``possess_dist_m`` of the ball.
2. A candidate becomes the *holder* after ``possess_min_s`` (or
   ``interception_min_s`` if they are on the other team from the previous
   holder, so a brief deflection is not an interception).
3. On a change of holder:
   * same team, and the ball travelled fast or far enough -> PASS
   * other team -> INTERCEPTION
4. While a player holds the ball, if it travels ``dribble_min_dist_m`` from
   where they received it -> DRIBBLE (once per possession).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .ball import BallState
from .config import EventThresholds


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


@dataclass
class _Holder:
    player: PlayerPos
    since: float
    ball_at_start: tuple[float, float]
    dribbled: bool = False


class PossessionDetector:
    def __init__(self, thresholds: EventThresholds | None = None) -> None:
        self.th = thresholds or EventThresholds()
        self.holder: _Holder | None = None
        self._candidate: tuple[PlayerPos, float] | None = None
        self._last_holder: _Holder | None = None
        self._release_t: float | None = None
        self._release_pos: tuple[float, float] | None = None
        self._peak_speed = 0.0
        self.events: list[Event] = []

    def update(self, t: float, players: list[PlayerPos], ball: BallState | None) -> list[Event]:
        if ball is None:
            self._candidate = None
            return []
        self._peak_speed = max(self._peak_speed, ball.speed_mps)
        nearest = self._nearest(players, ball.ground)
        out: list[Event] = []

        if nearest is None:
            self._candidate = None
            if self.holder is not None:
                self._release(t, ball.ground)
            elif self._release_t is not None and t - self._release_t > self.th.max_loose_s:
                self._last_holder = None  # chain broken: ball loose too long
            return out

        if self.holder is not None and nearest.track_id == self.holder.player.track_id:
            self._candidate = None
            self.holder.player = nearest
            out += self._check_dribble(t, ball)
            self.events += out
            return out

        # A different player is near the ball.
        if self._candidate is None or self._candidate[0].track_id != nearest.track_id:
            self._candidate = (nearest, t)
        prev = self.holder or self._last_holder
        need = self.th.possess_min_s
        if prev is not None and prev.player.team != nearest.team:
            need = self.th.interception_min_s
        if t - self._candidate[1] + 1e-9 < need:
            return out

        # Candidate confirmed as new holder.
        if self.holder is not None:
            self._release(self._candidate[1], ball.ground)
        out += self._change_of_possession(t, nearest, ball)
        self.holder = _Holder(nearest, t, ball.ground)
        self._candidate = None
        self._last_holder = None
        self._release_t = None
        self._peak_speed = 0.0
        self.events += out
        return out

    @property
    def holder_id(self) -> int | None:
        return self.holder.player.track_id if self.holder else None

    # -- helpers ---------------------------------------------------------------

    def _nearest(self, players: list[PlayerPos], ball: tuple[float, float]) -> PlayerPos | None:
        best, best_d = None, self.th.possess_dist_m
        for p in players:
            d = math.dist(p.ground, ball)
            if d <= best_d:
                best, best_d = p, d
        return best

    def _release(self, t: float, ball_pos: tuple[float, float]) -> None:
        self._last_holder = self.holder
        self.holder = None
        self._release_t = t
        self._release_pos = ball_pos

    def _check_dribble(self, t: float, ball: BallState) -> list[Event]:
        h = self.holder
        if h.dribbled:
            return []
        dist = math.dist(h.ball_at_start, ball.ground)
        if dist < self.th.dribble_min_dist_m:
            return []
        h.dribbled = True
        p = h.player
        return [Event(EventKind.DRIBBLE, t, h.since, p.track_id, p.track_id, p.team, p.team, dist, ball.speed_mps)]

    def _change_of_possession(self, t: float, new: PlayerPos, ball: BallState) -> list[Event]:
        prev = self._last_holder
        if prev is None or prev.player.track_id == new.track_id:
            return []
        if self._release_t is not None and t - self._release_t > self.th.max_loose_s:
            return []
        dist = math.dist(prev.player.ground, new.ground)  # passer at release -> receiver
        t0 = self._release_t if self._release_t is not None else t
        p = prev.player
        if p.team == new.team:
            if self._peak_speed < self.th.pass_min_speed_mps and dist < self.th.pass_min_dist_m:
                return []
            return [Event(EventKind.PASS, t, t0, p.track_id, new.track_id, p.team, new.team, dist, self._peak_speed)]
        return [Event(EventKind.INTERCEPTION, t, t0, p.track_id, new.track_id, p.team, new.team, dist, self._peak_speed)]
