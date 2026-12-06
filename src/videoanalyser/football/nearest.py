"""Shortest-line rules: draw a line from every player to the ball in each frame.

The player with the shortest line is the one closest to the ball. Lengths are
in metres on the pitch (camera pan removed). Comparing frames:

* **Interception**: the shortest line now belongs to a player of the other
  team than the player who had it over the previous few frames, and that line
  is very short (``intercept_m``, 0.5 m): the opponent is right on the ball.
  An opponent who is merely the closest player, e.g. while a pass rolls past
  them, does not intercept.
* **Dribble**: the shortest line belongs to the same player as in the
  previous frame, and it is almost 0 (``touch_m``) in both frames, while the
  ball moves with them: over the last ``dribble_window_s`` on the ball, the
  ball moved at least ``dribble_move_m`` and the player half that. Standing on
  the ball, or a ball rolling into a still player's feet, is not a dribble.
* **Pass**: otherwise, when the shortest line moves to another player of the
  same team.

To keep one-frame detection noise from creating events, a new player must
have the shortest line for ``confirm_frames`` frames in a row, and that line
must be at most ``receive_m`` long (while the ball is in flight, the nearest
player is not receiving it), and their team must be sure (several agreeing
jersey-colour votes, see ``TeamClassifier.sure``): a player whose team is
still a guess, e.g. a freshly re-numbered track or a crop mixing two kits,
cannot turn a pass into an interception. The change is decided once the
team is sure, a few frames later. A new track ID right where the previous player
was counts as the same player, because trackers sometimes re-number players.
"""

from __future__ import annotations

import math
from collections import deque

from .ball import BallState
from .config import NearestThresholds
from .events import Event, EventKind, PlayerPos


class NearestLineDetector:
    def __init__(self, th: NearestThresholds | None = None) -> None:
        self.th = th or NearestThresholds()
        self.carrier: PlayerPos | None = None  # who had the shortest line over the previous frames
        self._carrier_t = -1e9
        self._prev: tuple[int, float] | None = None  # previous frame's (shortest-line id, length)
        self._run: deque = deque()  # (t, ball xy, player xy) while the same player stays on the ball
        self._cand: tuple[PlayerPos, int] | None = None
        self._last_dribble: dict[int, float] = {}
        self.nearest: tuple[int, float] | None = None  # this frame's (id, length), for drawing
        # Per-frame label for the shortest-line player's box: (track id, "pass" | "interception" | "dribble")
        self.frame_label: tuple[int, str] | None = None
        self._change_label: tuple[int, str, float] | None = None  # (id, kind, t) of the last pass/interception
        self.events: list[Event] = []

    @property
    def holder_id(self) -> int | None:
        return self.carrier.track_id if self.carrier else None

    def update(self, t: float, players: list[PlayerPos], ball: BallState | None) -> list[Event]:
        teamed = [p for p in players if p.team is not None]
        if ball is None or not teamed:
            self._prev = self.nearest = self.frame_label = None
            self._cand = None
            return []
        if not ball.observed and not self.th.use_held_ball:
            # The ball was not seen this frame; the tracker only holds its last position.
            # Keep the last decision and label until the ball is seen again.
            return []
        lines = sorted(((math.dist(p.ground, ball.ground), p) for p in teamed), key=lambda x: x[0])
        d, near = lines[0]
        self.nearest = (near.track_id, d)
        out: list[Event] = []

        prev, self._prev = self._prev, (near.track_id, d)
        on_ball = prev is not None and prev[0] == near.track_id and d <= self.th.touch_m and prev[1] <= self.th.touch_m
        if not on_ball:
            self._run.clear()
        else:
            self._run.append((t, ball.ground, near.ground))
            while len(self._run) > 1 and t - self._run[1][0] >= self.th.dribble_window_s:
                self._run.popleft()
            t0, b0, p0 = self._run[0]
            moved, ran = math.dist(ball.ground, b0), math.dist(near.ground, p0)
            if (t - t0 >= self.th.dribble_window_s * 0.8 and moved >= self.th.dribble_move_m
                    and ran >= self.th.dribble_move_m / 2
                    and t - self._last_dribble.get(near.track_id, -1e9) >= self.th.dribble_cooldown_s):
                self._last_dribble[near.track_id] = t
                out.append(Event(EventKind.DRIBBLE, t, t0, near.track_id, near.track_id, near.team, near.team, moved,
                                 moved / (t - t0)))

        c = self.carrier
        if c is not None and near.track_id == c.track_id:
            self.carrier, self._carrier_t, self._cand = near, t, None
        elif d <= self._reach(near) and near.sure:  # a team guess from 1-2 crops can't make an event
            n = self._cand[1] + 1 if self._cand and self._cand[0].track_id == near.track_id else 1
            self._cand = (near, n)
            if n >= self.th.confirm_frames:
                out += self._change(t, near, ball)
                self._cand = None
        else:
            self._cand = None
        self.frame_label = self._label(t, near, d)
        self.events += out
        return out

    def _reach(self, near: PlayerPos) -> float:
        """How short the line must be for ``near`` to take the ball: an opponent of the current
        carrier must be right on it (``intercept_m``); a team-mate within ``receive_m`` will do."""
        c = self.carrier
        if c is not None and near.team != c.team:
            return min(self.th.intercept_m, self.th.receive_m)
        return self.th.receive_m

    def _label(self, t: float, near: PlayerPos, d: float) -> tuple[int, str] | None:
        """Shortest line moved to the same colour = pass, to the other colour = interception,
        stayed with the same player = dribble. A pass/interception label stays ``label_hold_s``
        so it can be seen, then the receiver's box shows dribble while they keep the ball."""
        c = self.carrier
        if c is None or near.track_id != c.track_id or d > self.th.receive_m:
            return None  # ball in flight, or a new player not confirmed yet
        cl = self._change_label
        if cl is not None and cl[0] == near.track_id and t - cl[2] < self.th.label_hold_s:
            return (near.track_id, cl[1])
        return (near.track_id, EventKind.DRIBBLE.value)

    def _change(self, t: float, new: PlayerPos, ball: BallState) -> list[Event]:
        old, old_t = self.carrier, self._carrier_t
        self.carrier, self._carrier_t = new, t
        if old is None or t - old_t > self.th.max_gap_s:
            return []
        dist = math.dist(old.ground, new.ground)
        if new.team != old.team:
            kind = EventKind.INTERCEPTION
        elif dist < self.th.same_player_dist_m:  # same player, new track id
            return []
        else:
            kind = EventKind.PASS
        self._change_label = (new.track_id, kind.value, t)
        return [Event(kind, t, old_t, old.track_id, new.track_id, old.team, new.team, dist, ball.speed_mps)]
