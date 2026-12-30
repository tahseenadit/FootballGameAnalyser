"""Runs the context model next to the analyser: frames in, answers a little later.

Every analysed frame is stored as a ``Snapshot``. A frame is judged once frames up to
``lookahead_s`` after it have been analysed too: those are the frames that were waiting in the
queue behind it. Boxes and labels are never held back; the context of frame t arrives as a
second message, in time for the delayed view. With no delay ``lookahead_s`` is 0 and only the
past is used.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..events import EventKind
from ..tactics import Perspective, TacticsConfig

WEIGHTS = Path(__file__).with_name("context.pt")
DEFENDING = {"build_up": "high block", "create": "medium block", "finish": "low block", "transition": "defending transition",
             "quick_break": "defending quick break", "direct": "defending direct play", "set_play": "defending set play",
             "chaotic": "chaotic", "disruption": "disruption"}  # SkillCorner pairs each attacking phase with one of these


def lookahead_for(delay_s: float, longest_s: float = 3.0, margin_s: float = 2.0) -> float:
    """How far past a frame may be waited for when the page shows it ``delay_s`` late."""
    return min(longest_s, max(0.0, delay_s - margin_s))


@dataclass(frozen=True)
class View:
    """Frame pixels -> metres relative to the camera's line of sight (pinhole camera, see tactics.Perspective)."""

    a: float  # player height in px = a * row + b
    b: float
    cx: float
    focal: float
    height_m: float = 1.8
    flat: float | None = None  # px per metre when there is no perspective fit ...
    depth_ratio: float = 0.3  # ... and how much shorter a metre is in depth

    @classmethod
    def of(cls, p: Perspective, width: int, px_per_m: float | None, cfg: TacticsConfig) -> "View":
        if p.ready:
            return cls(p.a, p.b, width / 2, p.f, p.H)
        return cls(0, 0, width / 2, 1, cfg.player_height_m, px_per_m or 1.0, cfg.flat_depth_ratio)

    def ground(self, x: float, y: float) -> tuple[float, float]:
        if self.flat is not None:
            return (x - self.cx) / self.flat, -y / (self.flat * self.depth_ratio)
        h = max(2.0, self.a * y + self.b)
        return (x - self.cx) * self.height_m / h, self.focal * self.height_m / h

    def pixel(self, gx: float, gy: float) -> tuple[float, float]:
        if self.flat is not None:
            return gx * self.flat + self.cx, -gy * self.flat * self.depth_ratio
        h = self.focal * self.height_m / max(gy, 1e-3)
        return gx * h / self.height_m + self.cx, (h - self.b) / self.a


@dataclass
class Snapshot:
    t: float
    view: View
    pan: tuple[float, float]
    feet: dict[int, tuple[float, float]]  # pixels
    team: dict[int, str]
    xy: dict[int, tuple[float, float]]  # metres
    vel: dict[int, tuple[float, float]]
    direction: dict[str, int]
    skill: dict[int, tuple[int, int]]  # completed, attempted so far
    ball: tuple[float, float] | None = None  # metres; None = not seen in this frame
    ball_px: tuple[float, float] | None = None
    ball_vel: tuple[float, float] = (0.0, 0.0)
    carrier: int | None = None  # by the shortest-line rule


@dataclass
class ContextEngine:
    weights: str | Path = WEIGHTS
    device: str = "cpu"  # small model: moving it to a GPU costs more than it saves
    lookahead_s: float = 0.0
    every_s: float = 0.2  # judge a frame at most this often
    tactics: TacticsConfig = field(default_factory=TacticsConfig)

    def __post_init__(self) -> None:
        from .model import OFFSETS, ContextModel

        self.model = ContextModel.load(self.weights, self.device)
        self.keep_s = -OFFSETS[0] + 5.0 + self.lookahead_s
        self.history: deque[Snapshot] = deque()
        self._next_t = -math.inf  # frames before this were judged or skipped
        self._done, self._tried = Counter(), Counter()
        self._phase: tuple[float, np.ndarray] | None = None
        self._formation: dict[str, np.ndarray] = {}
        self.last_ms = 0.0

    # -- in ------------------------------------------------------------------------------------
    def add(self, r, analyzer) -> None:
        """Remember one analysed frame (``FrameResult`` + the analyser that made it)."""
        t = r.frame.timestamp
        if self.history and t <= self.history[-1].t:  # sharing restarted
            self.history.clear()
            self._next_t, self._phase = -math.inf, None
        for e in r.events:
            if e.kind in (EventKind.PASS, EventKind.INTERCEPTION) and e.from_id is not None:
                self._tried[e.from_id] += 1
                self._done[e.from_id] += e.kind is EventKind.PASS
        tac = analyzer.tactics
        view = View.of(tac.perspective, r.frame.width, analyzer.mapper.px_per_m, analyzer.cfg.tactics)
        known = [(d.track_id, team, d.foot) for d, team in r.players if team is not None and d.track_id is not None]
        s = Snapshot(t, view, tuple(analyzer.mapper.offset), {i: f for i, _, f in known}, {i: k for i, k, _ in known},
                     {i: view.ground(*f) for i, _, f in known}, {}, {k: tac.attack_dir(k) for k in {k for _, k, _ in known}},
                     {i: (self._done[i], self._tried[i]) for i, _, _ in known}, carrier=r.tactics.get("carrier"))
        old = self._near(t - 0.5, 0.25)
        if old is not None:
            for i, f in s.feet.items():
                if i in old.feet:
                    v = self._speed(s, f, old, old.feet[i])
                    if math.hypot(*v) <= 12:  # faster = the tracker or the camera jumped
                        s.vel[i] = v
        if r.ball is not None and r.ball.observed:
            s.ball, s.ball_px = view.ground(*r.ball.pixel), r.ball.pixel
            old = self._near(t - 0.3, 0.15)
            if old is not None and old.ball_px is not None:
                v = self._speed(s, r.ball.pixel, old, old.ball_px)
                s.ball_vel = v if math.hypot(*v) <= 35 else (0.0, 0.0)
        self.history.append(s)
        while self.history[0].t < t - self.keep_s:
            self.history.popleft()

    @staticmethod
    def _speed(s: Snapshot, now_px, old: Snapshot, old_px) -> tuple[float, float]:
        """Metres per second; the camera's own movement between the two frames is taken out."""
        a = s.view.ground(*now_px)
        b = s.view.ground(old_px[0] + s.pan[0] - old.pan[0], old_px[1] + s.pan[1] - old.pan[1])
        return (a[0] - b[0]) / (s.t - old.t), (a[1] - b[1]) / (s.t - old.t)

    def _near(self, t: float, tolerance: float) -> Snapshot | None:
        times = [s.t for s in self.history]
        i = bisect_left(times, t)
        best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t), default=None)
        return self.history[best] if best is not None and abs(times[best] - t) <= tolerance else None

    # -- out -----------------------------------------------------------------------------------
    def due(self, flush: bool = False) -> Snapshot | None:
        """The next frame whose later frames have arrived; None when there is nothing to judge yet."""
        if not self.history:
            return None
        ready = math.inf if flush else self.history[-1].t - self.lookahead_s + 1e-6
        for s in self.history:
            if s.t >= self._next_t and s.t <= ready:
                self._next_t = s.t + self.every_s - 0.01
                if len(s.xy) >= 4:  # close-ups and replays say nothing about the game
                    return s
        return None

    def window(self, now: Snapshot) -> tuple[dict, list[int], list[Snapshot | None]]:
        """The judged frame, the past and the queued frames as model input (batch of one)."""
        from .data import SLOTS, skill_features
        from .model import FUTURE, OFFSETS

        snaps: list[Snapshot | None] = []
        for o in OFFSETS:
            if o == 0:
                snaps.append(now)
                continue
            limit = FUTURE[-1] if self.lookahead_s >= FUTURE[-1] else self.lookahead_s
            s = self._near(now.t + o, max(0.15, 0.08 * abs(o))) if o <= limit + 1e-6 else None
            snaps.append(s if s is not None and s is not now and (s.t - now.t) * o > 0 else None)
        names = sorted({k for s in snaps if s for k in s.team.values()})
        # The two teams: "A" and "B"; anything else never gets here (referees have no team).
        side = {k: i for i, k in enumerate(names[:2])}
        count = Counter(i for s in snaps if s for i in s.xy)
        ids = sorted(now.xy, key=lambda i: -count[i])
        ids = (ids + [i for i, _ in count.most_common() if i not in now.xy])[:SLOTS]
        T = len(OFFSETS)
        b = {"xy": np.zeros((T, SLOTS, 2), np.float32), "vel": np.zeros((T, SLOTS, 2), np.float32),
             "vel_ok": np.zeros((T, SLOTS), bool), "ok": np.zeros((T, SLOTS), bool), "team": np.zeros((T, SLOTS), np.int64),
             "direction": np.zeros((T, SLOTS), np.float32), "skill": np.zeros((T, SLOTS, 2), np.float32),
             "ball": np.zeros((T, 2), np.float32), "ball_vel": np.zeros((T, 2), np.float32), "ball_ok": np.zeros(T, bool),
             "dt": np.array(OFFSETS, np.float32), "frame_ok": np.zeros(T, bool)}
        for k, s in enumerate(snaps):
            if s is None:
                continue
            b["dt"][k], b["frame_ok"][k] = s.t - now.t, bool(s.xy)
            if s.ball is not None:
                b["ball"][k], b["ball_vel"][k], b["ball_ok"][k] = s.ball, s.ball_vel, True
            for j, i in enumerate(ids):
                if i not in s.xy or s.team[i] not in side:
                    continue
                b["ok"][k, j], b["xy"][k, j], b["team"][k, j] = True, s.xy[i], side[s.team[i]]
                b["direction"][k, j] = now.direction.get(s.team[i], 0)
                if i in s.vel:
                    b["vel"][k, j], b["vel_ok"][k, j] = s.vel[i], True
                b["skill"][k, j] = skill_features(*map(float, now.skill.get(i, (0, 0))))
        return b, ids, snaps

    def judge(self, now: Snapshot, window: tuple | None = None) -> dict:
        """Everything both attentions say about one frame, ready for JSON."""
        import torch

        from .model import FORMATIONS, NOW, PHASES

        t0 = time.perf_counter()
        b, ids, snaps = window or self.window(now)
        batch = {k: torch.as_tensor(v[None]).to(self.device) for k, v in b.items()}
        names = sorted({k for s in snaps if s for k in s.team.values()})[:2]
        with torch.inference_mode():
            x, fr = self.model.encode(batch)
            hold = fr["holder"][NOW].softmax(-1).cpu().numpy()
            best = int(hold[:-1].argmax())
            # The rule knows best while the ball is seen; the model answers when it is not.
            passer = ids.index(now.carrier) if now.carrier in ids and b["ok"][NOW, ids.index(now.carrier)] else None
            if passer is None and hold[best] >= 0.4:
                passer = best
            out = self.model.judge(x, batch, None if passer is None else torch.tensor([passer], device=self.device))
        a = out["attacking"][0].softmax(-1).cpu().numpy()
        res: dict = {"t": now.t, "frames": {"past": sum(s is not None for s in snaps[:NOW]),
                                            "queued": sum(s is not None for s in snaps[NOW + 1:])}}
        res["holder"] = {"id": ids[best] if hold[best] >= 0.4 else None, "p": round(float(hold[best]), 3)}
        if now.ball is None:
            g = fr["ball"][NOW].cpu().numpy()
            res["ball_guess"] = [round(v, 1) for v in now.view.pixel(float(g[0]), float(g[1]))]
        c, shape = self.tactics, fr["shape"][NOW].cpu().numpy()
        res["teams"] = {}
        for k, name in enumerate(names):
            if not any(v == name for v in now.team.values()):
                continue
            L, W = float(shape[k, 0]), float(shape[k, 1])
            style = ("compact" if L <= c.compact_length_m and W <= c.compact_width_m
                     else "spread wide" if L >= c.stretched_length_m or W > c.compact_width_m + 10 else "balanced")
            res["teams"][name] = {"length_m": round(L), "width_m": round(W), "style": style}
        if len(names) == 2:
            res["attacking"] = {n: round(float(p), 3) for n, p in zip(names, a)}
            p = out["phase"][0].softmax(-1).cpu().numpy()
            if self._phase is not None and 0 < now.t - self._phase[0] < 2:  # steady over about a second
                w = min(1.0, (now.t - self._phase[0]) / 0.8)
                p = self._phase[1] + w * (p - self._phase[1])
            self._phase = (now.t, p)
            name = PHASES[int(p.argmax())]
            res["phase"] = {"attack": name.replace("_", " "), "defence": DEFENDING[name], "p": round(float(p.max()), 3)}
            if a.max() >= 0.7:  # formations were learned from defending teams only
                d = names[1 - int(a.argmax())]
                q = out["formation"][0, 1 - int(a.argmax())].softmax(-1).cpu().numpy()
                old = self._formation.get(d)
                self._formation[d] = q if old is None else old + 0.2 * (q - old)
            res["formation"] = {k: {"name": "-".join(FORMATIONS[int(q.argmax())]), "p": round(float(q.max()), 3)}
                                for k, q in self._formation.items()}
        if passer is not None and "pass_outcome" in out:
            o = out["pass_outcome"][0].softmax(-1).cpu().numpy()
            w = out["lane_opponents"][0].cpu().numpy()
            mates = np.flatnonzero(out["mates"][0].cpu().numpy())
            if len(mates):
                choice = out["pass_target"][0].softmax(-1).cpu().numpy()
                res["passes"] = {"from": ids[passer], "options": sorted((
                    {"to": ids[j], "completed": round(float(o[j, 0]), 3), "intercepted": round(float(o[j, 1]), 3),
                     "likely": round(float(choice[j]), 3), "threat": ids[int(w[j].argmax())] if w[j].max() > 0 else None}
                    for j in mates), key=lambda q: -q["likely"])}
        self.last_ms = (time.perf_counter() - t0) * 1e3
        return res
