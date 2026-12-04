"""Quick event rules: decide from a few consecutive frames, as a viewer would.

For every analysed frame the *owner* is the nearest team-assigned player to
the ball (feet within ``own_dist_m``). Positions are camera-compensated.

* **Dribble**: the same player owns the ball, and over the last
  ``window_s`` (~0.5 s) the ball and that player both moved the same way.
* **Pass**: ownership moves to another player of the same team, at least
  ``pass_min_dist_m`` from where the previous owner was.
* **Interception**: ownership moves to a player of the other team.

A new owner must be seen in ``confirm_frames`` consecutive frames (2 by
default, ~0.2 s at 10 FPS), which filters single-frame detection noise. A new
track ID right where the previous owner was (same team) is treated as the
same player, because trackers sometimes re-number a player.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .ball import BallState
from .config import QuickThresholds
from .events import Event, EventKind, PlayerPos


@dataclass
class _Owner:
    player: PlayerPos
    since: float
    last_t: float
    history: deque = field(default_factory=deque)  # (t, ball_xy, player_xy)


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def _norm(v):
    return math.hypot(v[0], v[1])


class QuickEventDetector:
    def __init__(self, th: QuickThresholds | None = None) -> None:
        self.th = th or QuickThresholds()
        self.owner: _Owner | None = None
        self._cand: tuple[PlayerPos, int] | None = None
        self._last_dribble: dict[int, float] = {}
        self.events: list[Event] = []

    @property
    def holder_id(self) -> int | None:
        return self.owner.player.track_id if self.owner else None

    def update(self, t: float, players: list[PlayerPos], ball: BallState | None) -> list[Event]:
        if ball is None:
            self._cand = None
            return []
        near = self._nearest(players, ball.ground)
        if near is None:
            self._cand = None
            return []
        out: list[Event] = []
        o = self.owner
        if o is not None and near.track_id == o.player.track_id:
            self._cand = None
            o.player, o.last_t = near, t
            out += self._dribble(t, ball.ground, near)
        else:
            n = self._cand[1] + 1 if self._cand and self._cand[0].track_id == near.track_id else 1
            self._cand = (near, n)
            if n >= self.th.confirm_frames:
                out += self._change_owner(t, near, ball)
                self._cand = None
        self.events += out
        return out

    # ------------------------------------------------------------------

    def _nearest(self, players: list[PlayerPos], ball) -> PlayerPos | None:
        best, best_d = None, self.th.own_dist_m
        for p in players:
            d = math.dist(p.ground, ball)
            if d <= best_d:
                best, best_d = p, d
        return best

    def _dribble(self, t: float, ball_xy, p: PlayerPos) -> list[Event]:
        h = self.owner.history
        h.append((t, ball_xy, p.ground))
        while len(h) > 1 and t - h[0][0] > self.th.window_s:
            h.popleft()
        if t - h[0][0] < self.th.window_s * 0.6:  # need a little time span to measure motion
            return []
        bv, pv = _sub(ball_xy, h[0][1]), _sub(p.ground, h[0][2])
        bd, pd = _norm(bv), _norm(pv)
        if bd < self.th.dribble_ball_min_m or pd < self.th.dribble_player_min_m:
            return []
        if (bv[0] * pv[0] + bv[1] * pv[1]) / (bd * pd) < self.th.dribble_min_cos:
            return []
        if t - self._last_dribble.get(p.track_id, -1e9) < self.th.dribble_cooldown_s:
            return []
        self._last_dribble[p.track_id] = t
        return [Event(EventKind.DRIBBLE, t, h[0][0], p.track_id, p.track_id, p.team, p.team, bd, bd / (t - h[0][0]))]

    def _change_owner(self, t: float, new: PlayerPos, ball: BallState) -> list[Event]:
        old = self.owner
        self.owner = _Owner(new, t, t)
        if old is None or t - old.last_t > self.th.max_gap_s:
            return []
        prev = old.player
        dist = math.dist(prev.ground, new.ground)
        if prev.team == new.team:
            if dist < self.th.same_player_dist_m:  # tracker re-numbered the same player
                self.owner = _Owner(new, old.since, t, old.history)
                return []
            if dist < self.th.pass_min_dist_m:
                return []
            kind = EventKind.PASS
        else:
            kind = EventKind.INTERCEPTION
        return [Event(kind, t, old.last_t, prev.track_id, new.track_id, prev.team, new.team, dist, ball.speed_mps)]
