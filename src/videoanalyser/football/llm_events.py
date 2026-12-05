"""Let an LLM decide pass / dribble / interception from batches of position numbers.

Every analysed frame contributes one line of numbers: time, ball position and
each player's id, team and position, in metres on the pitch (camera pan
removed). Every ``stride_s`` seconds the last ``window_s`` seconds of lines
(sub-sampled to ``llm_fps``) are sent to a text LLM, which answers with the
events as JSON. Windows overlap a little so an event on a boundary is not
missed; duplicates are dropped.

Any OpenAI-compatible endpoint works (local vLLM, Ollama, LM Studio, OpenAI,
...). Only numbers are sent, never images. Calls run in the background, so the
LLM's latency (typically 0.5-3 s) is absorbed by the page's delayed view.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass

from .ball import BallState
from .events import Event, EventKind, PlayerPos

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You label on-ball events in football (soccer) tracking data.

Input: one line per video frame, in time order.
  t=<seconds> ball=(x,y) or ball=none  near=#<id> <metres from ball>  then players as #<id><team>(x,y)
Coordinates are approximate metres on the pitch (camera motion removed); positions are noisy and a
player's id can occasionally change. Teams are A and B.

Events:
- dribble: one player keeps the ball close (within about 2 m) while player and ball move together
  at least about 1 m.
- pass: the ball leaves one player and is next controlled by a teammate (same team).
- interception: the ball leaves one player and is next controlled by an opponent (other team).

Report only events that clearly happen within these frames. Reply with JSON only:
{"events": [{"kind": "pass" | "dribble" | "interception", "t": <time the event completes>,
             "from_id": <id>, "to_id": <id>}]}
For a dribble, to_id equals from_id. Use {"events": []} if nothing happened."""


@dataclass
class _Frame:
    t: float
    ball: tuple[float, float] | None
    players: list[PlayerPos]


class LLMEventDetector:
    def __init__(
        self,
        backend,
        window_s: float = 2.5,
        stride_s: float = 2.0,
        llm_fps: float = 5.0,
        max_players: int = 22,
        radius_m: float = 30.0,
        max_tokens: int = 300,
        own_dist_m: float = 2.0,
    ) -> None:
        self.backend = backend
        self.window_s, self.stride_s, self.llm_fps = window_s, stride_s, llm_fps
        self.max_players, self.radius_m, self.max_tokens, self.own_dist_m = max_players, radius_m, max_tokens, own_dist_m
        self._frames: list[_Frame] = []
        self._next_t: float | None = None
        self._last_sampled = -1e9
        self._context: str = "unknown"
        self.events: list[Event] = []
        self.calls = 0

    # -- collecting -------------------------------------------------------------

    def add(self, t: float, players: list[PlayerPos], ball: BallState | None) -> list[_Frame] | None:
        """Record one frame. Returns a batch of frames when one is due for the LLM, else None."""
        if t - self._last_sampled >= 1.0 / self.llm_fps - 1e-6:
            self._frames.append(_Frame(t, ball.ground if ball is not None else None, list(players)))
            self._last_sampled = t
        if self._next_t is None:
            self._next_t = t + self.window_s
        if t < self._next_t:
            return None
        self._next_t = t + self.stride_s
        batch = [f for f in self._frames if f.t >= t - self.window_s]
        self._frames = [f for f in self._frames if f.t >= t - self.window_s]
        return batch or None

    def build_messages(self, batch: list[_Frame]) -> list[dict]:
        lines = [self._line(f) for f in batch]
        user = f"Ball owner just before these frames: {self._context}.\nFrames:\n" + "\n".join(lines)
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def _line(self, f: _Frame) -> str:
        ps = f.players
        if f.ball is not None:
            ps = sorted((p for p in ps if math.dist(p.ground, f.ball) <= self.radius_m),
                        key=lambda p: math.dist(p.ground, f.ball))
        ps = ps[: self.max_players]
        ball = f"({f.ball[0]:.1f},{f.ball[1]:.1f})" if f.ball is not None else "none"
        near = ""
        if f.ball is not None and ps:
            near = f" near=#{ps[0].track_id} {math.dist(ps[0].ground, f.ball):.1f}m"
        players = " ".join(f"#{p.track_id}{p.team}({p.ground[0]:.1f},{p.ground[1]:.1f})" for p in ps)
        return f"t={f.t:.2f} ball={ball}{near} {players}"

    # -- deciding ---------------------------------------------------------------

    async def decide(self, batch: list[_Frame]) -> list[Event]:
        """Ask the LLM about one batch; returns new (validated, de-duplicated) events."""
        messages = self.build_messages(batch)
        self._update_context(batch)
        self.calls += 1
        if hasattr(self.backend, "chat"):
            res = await self.backend.chat(messages, self.max_tokens, json_mode=True)
        else:  # any VLMBackend: fold the system prompt into the user prompt
            res = await self.backend.generate([], messages[0]["content"] + "\n\n" + messages[1]["content"],
                                              self.max_tokens)
        events = self.parse(res.text, batch)
        new = [e for e in events if not self._duplicate(e)]
        self.events += new
        return new

    def parse(self, text: str, batch: list[_Frame]) -> list[Event]:
        data = _loads(text)
        items = data.get("events", []) if isinstance(data, dict) else data if isinstance(data, list) else []
        t0, t1 = batch[0].t, batch[-1].t
        out: list[Event] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            try:
                kind = EventKind(str(it.get("kind", "")).lower())
                fid = int(it["from_id"])
                tid = int(it.get("to_id", fid) if it.get("to_id") is not None else fid)
                t = float(it.get("t", t1))
            except (ValueError, KeyError, TypeError):
                continue
            t = min(max(t, t0), t1)
            pf, pt = self._find(batch, fid, t), self._find(batch, tid, t)
            if pf is None or pt is None:
                continue  # ids not in the data: hallucinated
            if kind is EventKind.DRIBBLE:
                tid, pt = fid, pf
            elif fid == tid:
                continue
            elif kind is EventKind.PASS and pf.team != pt.team:
                kind = EventKind.INTERCEPTION  # trust the numbers for team membership
            elif kind is EventKind.INTERCEPTION and pf.team == pt.team:
                kind = EventKind.PASS
            dist = math.dist(pf.ground, pt.ground)
            out.append(Event(kind, t, t0, fid, tid, pf.team, pt.team, dist, 0.0))
        return out

    # -- helpers ----------------------------------------------------------------

    @staticmethod
    def _find(batch: list[_Frame], pid: int, t: float) -> PlayerPos | None:
        best, best_dt = None, 1e9
        for f in batch:
            for p in f.players:
                if p.track_id == pid and abs(f.t - t) < best_dt:
                    best, best_dt = p, abs(f.t - t)
        return best

    def _duplicate(self, e: Event) -> bool:
        return any(o.kind == e.kind and o.from_id == e.from_id and o.to_id == e.to_id and abs(o.t - e.t) < 1.0
                   for o in self.events[-20:])

    def _update_context(self, batch: list[_Frame]) -> None:
        for f in reversed(batch):
            if f.ball is None or not f.players:
                continue
            p = min(f.players, key=lambda p: math.dist(p.ground, f.ball))
            if math.dist(p.ground, f.ball) <= self.own_dist_m:
                self._context = f"#{p.track_id} team {p.team}"
                return
        self._context = "unknown"


def _loads(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    log.warning("LLM reply is not JSON: %.200s", text)
    return {}
