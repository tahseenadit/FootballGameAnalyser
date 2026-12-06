"""Delayed view with a slow, accurate detector: detect every Nth frame, fill in the frames between.

With the video shown seconds late, the frames between two detected keyframes can wait until
the next keyframe is done and then be filled in from both sides, which is much more accurate
than guessing ahead:

* players: each tracked player's box moves in a straight line from keyframe A to keyframe B
  (matched by tracker id); a player seen in only one of them stays on that keyframe's half;
* ball: the ball moves in a straight line between its keyframe positions, if the jump is
  physically possible; otherwise the frames between get no ball and the ball tracker holds it.

Optional ``fill`` detections (a fast detector such as yolo11n on every frame) replace the
straight lines for players, and give the ball its real position between keyframes when a fill
candidate lies close to the keyframe path. The keyframe detector always wins on the ball.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from ..frames import Frame
from .types import Detection


def _lerp_box(a, b, f: float) -> tuple[float, float, float, float]:
    return tuple(x + (y - x) * f for x, y in zip(a, b))  # type: ignore[return-value]


def _centre(d: Detection) -> tuple[float, float]:
    x1, y1, x2, y2 = d.bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def best_ball(dets: list[Detection]) -> Detection | None:
    balls = [d for d in dets if d.cls == "ball"]
    return max(balls, key=lambda d: d.conf) if balls else None


def player_height(dets: list[Detection]) -> float | None:
    hs = [d.bbox[3] - d.bbox[1] for d in dets if d.is_player]
    return statistics.median(hs) if hs else None


@dataclass
class _Pending:
    frame: Frame
    fill: list[Detection] | None = None


@dataclass
class KeyframeFiller:
    """Collects the frames between keyframes and releases them, filled in, when the next keyframe arrives.

    ``max_ball_jump`` is in player heights per keyframe gap (~1.8 m each): 4 at a 0.15 s gap
    allows about 48 m/s, faster than any shot. ``snap`` is how close (in player heights) a fill
    ball must be to the keyframe path to be used instead of the straight line.
    """

    max_ball_jump: float = 4.0
    snap: float = 0.5
    players_from_fill: bool = False  # True when fill detections carry their own player tracks
    _key: tuple[Frame, list[Detection]] | None = None
    _between: list[_Pending] = field(default_factory=list)

    @property
    def waiting(self) -> int:
        return len(self._between)

    def add_between(self, frame: Frame, fill: list[Detection] | None = None) -> list[tuple[Frame, list[Detection]]]:
        """A frame that is not a keyframe. Released with the next keyframe (or at once before the first)."""
        if self._key is None:  # nothing to interpolate from yet: use what there is
            return [(frame, list(fill or []))]
        self._between.append(_Pending(frame, fill))
        return []

    def add_key(self, frame: Frame, dets: list[Detection]) -> list[tuple[Frame, list[Detection]]]:
        """A detected keyframe: returns the frames since the last keyframe, filled in, then this one."""
        out = []
        if self._key is not None:
            a_frame, a = self._key
            for p in self._between:
                span = frame.timestamp - a_frame.timestamp
                f = (p.frame.timestamp - a_frame.timestamp) / span if span > 0 else 0.5
                f = min(max(f, 0.0), 1.0)
                out.append((p.frame, self._fill(a, dets, f, p.fill)))
        self._between = []
        self._key = (frame, dets)
        out.append((frame, dets))
        return out

    def _fill(self, a: list[Detection], b: list[Detection], f: float, fill: list[Detection] | None) -> list[Detection]:
        if self.players_from_fill and fill is not None:
            players = [d for d in fill if d.is_player]
        else:
            players = self._players(a, b, f)
        return players + self._ball(a, b, f, fill, player_height(a) or player_height(b))

    @staticmethod
    def _players(a: list[Detection], b: list[Detection], f: float) -> list[Detection]:
        pa = {d.track_id: d for d in a if d.is_player and d.track_id is not None}
        pb = {d.track_id: d for d in b if d.is_player and d.track_id is not None}
        out = []
        for tid, da in pa.items():
            db = pb.get(tid)
            if db is not None:
                out.append(Detection(da.cls, _lerp_box(da.bbox, db.bbox, f), min(da.conf, db.conf), tid))
            elif f < 0.5:
                out.append(da)
        out += [db for tid, db in pb.items() if tid not in pa and f >= 0.5]
        return out

    def _ball(self, a, b, f: float, fill, ph: float | None) -> list[Detection]:
        ba, bb = best_ball(a), best_ball(b)
        if ba is None or bb is None:
            # The keyframe detector lost the ball on one side: keep the fill detector's candidates
            # (the analyser still filters them), or nothing, and let the ball tracker hold it.
            return [d for d in fill if d.cls == "ball"] if fill else []
        (ax, ay), (bx, by) = _centre(ba), _centre(bb)
        unit = ph or 40.0
        if ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5 > self.max_ball_jump * unit:
            return [d for d in fill if d.cls == "ball"] if fill else []  # two different "balls"
        box = _lerp_box(ba.bbox, bb.bbox, f)
        if fill:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            near = [d for d in fill if d.cls == "ball"
                    and ((_centre(d)[0] - cx) ** 2 + (_centre(d)[1] - cy) ** 2) ** 0.5 <= self.snap * unit]
            if near:  # the fast detector saw it right where the path says: use its real position
                d = min(near, key=lambda d: (_centre(d)[0] - cx) ** 2 + (_centre(d)[1] - cy) ** 2)
                return [Detection("ball", d.bbox, max(d.conf, min(ba.conf, bb.conf)))]
        return [Detection("ball", box, min(ba.conf, bb.conf))]


def merge_ball(players_from: list[Detection], ball_from: list[Detection]) -> list[Detection]:
    """Keyframe in fill mode: players from the fast detector (stable track ids), ball from the keyframe
    one; the fast detector's ball candidates only when the keyframe detector saw no ball at all."""
    balls = [d for d in ball_from if d.cls == "ball"] or [d for d in players_from if d.cls == "ball"]
    return [d for d in players_from if d.is_player] + balls
