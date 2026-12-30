"""Per-frame analysis (sync, testable) and the async real-time runner."""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Iterable

import numpy as np
from PIL import Image

from ..frame_queue import DropOldestQueue, QueueClosed
from ..frames import Frame
from ..sampler import FrameSampler
from .ball import BallState, BallTracker, pitch_mask, plausible_ball
from .camera import CameraMotion
from .config import FootballConfig
from .detector import Detector
from .events import Event, PlayerPos
from .geometry import GroundMapper
from .nearest import NearestLineDetector
from .overlay import VideoWriter, draw_frame
from .tactics import TacticsAnalyzer
from .teams import TeamClassifier
from .types import Detection

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    frame: Frame
    players: list[tuple[Detection, str | None]]
    ball: BallState | None
    events: list[Event]
    holder_id: int | None
    positions: list[PlayerPos] = field(default_factory=list)  # teamed players, pitch metres
    tactics: dict = field(default_factory=dict)  # see tactics.py


class FootballAnalyzer:
    """detections -> teams -> ground positions -> ball path -> shortest-line labels."""

    def __init__(self, cfg: FootballConfig | None = None, mapper: GroundMapper | None = None,
                 teams: TeamClassifier | None = None) -> None:
        self.cfg = cfg or FootballConfig()
        self.mapper = mapper or GroundMapper(player_height_m=self.cfg.player_height_m)
        self.teams = teams or TeamClassifier(warmup=self.cfg.team_warmup_samples)
        c = self.cfg
        self.ball = BallTracker(max_gap_s=c.ball_max_gap_s, coast_s=c.ball_coast_s, gate_m=c.ball_gate_m,
                                gate_grow_mps=c.ball_gate_grow_mps)
        self.possession = NearestLineDetector(c.nearest)
        self.camera = CameraMotion() if self.cfg.compensate_camera else None
        self.tactics = TacticsAnalyzer(c.tactics)
        self.timings: dict[str, float] = {}
        self.ball_candidates = (0, 0)

    def process(self, frame: Frame, detections: list[Detection]) -> FrameResult:
        clock = time.perf_counter
        t0 = clock()
        if self.camera is not None:
            self.mapper.offset = self.camera.update(frame.image)
        self.mapper.update_scale(detections)
        t1 = clock()
        players = [d for d in detections if d.is_player]
        team_by_idx = self.teams.assign(frame.image, players)
        labelled = [(d, team_by_idx.get(i)) for i, d in enumerate(players)]
        t2 = clock()
        heights = [d.height for d in players]
        ph = statistics.median(heights) if heights else None
        candidates = [d for d in detections if d.cls == "ball"]
        pitch = pitch_mask(frame.image) if candidates else None
        balls = [d for d in candidates if plausible_ball(frame.image, d, ph, pitch=pitch)]
        ball = self.ball.update(frame.timestamp, balls, self.mapper)
        t3 = clock()
        positions = [
            PlayerPos(d.track_id, team, self.mapper.to_ground(d.foot), self.teams.sure(d.track_id))
            for d, team in labelled
            if team is not None and d.track_id is not None
        ]
        events = self.possession.update(frame.timestamp, positions, ball) if self.mapper.ready else []
        holder = self.possession.holder_id
        t4 = clock()
        tactics = {}
        if self.mapper.ready:
            near = self.possession.nearest
            reach = self.cfg.nearest.receive_m
            carrier = near[0] if near is not None and near[1] <= reach else None  # on the ball now
            if carrier is None and holder is not None and ball is None:
                carrier = holder  # ball not seen: stay with the last player on it
            receiving = False
            if carrier is None and ball is not None and ball.path is not None:
                # The ball is travelling: the duel is around the player it is going to.
                ahead = self.mapper.to_ground(ball.path.at(frame.timestamp + self.cfg.tactics.receive_ahead_s))
                cand = [(float(np.hypot(p.ground[0] - ahead[0], p.ground[1] - ahead[1])), p.track_id) for p in positions]
                if cand and min(cand)[0] <= reach:
                    carrier, receiving = min(cand)[1], True
            tactics = self.tactics.update(frame.timestamp, labelled, self.mapper.to_ground, self.mapper.px_per_m,
                                          carrier, frame_size=(frame.width, frame.height), pan=self.mapper.offset)
            if receiving and tactics.get("duel"):
                tactics["duel"]["receiving"] = True
        t5 = clock()
        # Milliseconds per stage of the last frame, for the performance panel.
        self.timings = {"camera_ms": (t1 - t0) * 1e3, "teams_ms": (t2 - t1) * 1e3, "ball_ms": (t3 - t2) * 1e3,
                        "events_ms": (t4 - t3) * 1e3, "tactics_ms": (t5 - t4) * 1e3}
        self.ball_candidates = (len(candidates), len(balls))  # detector candidates, after the filters
        return FrameResult(frame, labelled, ball, events, holder, positions, tactics)


def feed_back(detector, r: FrameResult) -> None:
    """Tell the detector where the ball's path goes (steers its zoom window); None = lost."""
    hint = getattr(detector, "hint_ball", None)
    if hint is not None:
        hint(r.ball.path if r.ball is not None else None)


@dataclass
class FootballReport:
    frames_sampled: int
    frames_dropped: int
    events: list[Event]
    wall_time_s: float = 0.0
    context: list[dict] = field(default_factory=list)  # see context/engine.py

    def to_dict(self) -> dict:
        return {
            "frames_sampled": self.frames_sampled,
            "frames_dropped": self.frames_dropped,
            "wall_time_s": round(self.wall_time_s, 3),
            "events": [e.to_dict() for e in self.events],
        }


async def run_football(
    source: Iterable[tuple[float, np.ndarray]],
    detector: Detector,
    cfg: FootballConfig | None = None,
    analyzer: FootballAnalyzer | None = None,
    writer: VideoWriter | None = None,
    on_event: Callable[[Event], Awaitable[None] | None] | None = None,
    context=None,  # ContextEngine
) -> FootballReport:
    """sampler -> drop-oldest queue -> detector/tracker -> analyzer -> events (+ overlay video)."""
    cfg = cfg or FootballConfig()
    analyzer = analyzer or FootballAnalyzer(cfg)
    queue: DropOldestQueue[Frame] = DropOldestQueue(cfg.queue_size)
    producer = asyncio.create_task(FrameSampler(source, cfg.sampler).produce(queue))
    labels: list[tuple[str, float]] = []  # (text, visible until)
    t0 = time.monotonic()
    judged: list[dict] = []

    def judge(flush: bool = False) -> None:
        while (snap := context.due(flush)) is not None:
            judged.append(context.judge(snap))

    try:
        while True:
            try:
                frame = await queue.get()
            except QueueClosed:
                break
            detections = await asyncio.to_thread(detector.detect, frame)
            r = analyzer.process(frame, detections)
            feed_back(detector, r)
            if context is not None:
                context.add(r, analyzer)
                await asyncio.to_thread(judge)
            for ev in r.events:
                log.info("[%7.2fs] %s", ev.t, ev.text)
                labels.append((ev.text, ev.t + cfg.event_display_s))
                if on_event is not None:
                    res = on_event(ev)
                    if asyncio.iscoroutine(res):
                        await res
            if writer is not None:
                labels[:] = [(x, until) for x, until in labels if until >= frame.timestamp]
                img: Image.Image = draw_frame(
                    frame.image, r.players, r.ball.pixel if r.ball else None,
                    [x for x, _ in labels], analyzer.teams.team_color, r.holder_id,
                )
                await asyncio.to_thread(writer.write, img)
        await producer
        if context is not None:
            await asyncio.to_thread(judge, True)
    finally:
        if not producer.done():
            producer.cancel()
        if writer is not None:
            writer.close()
    return FootballReport(queue.put_count, queue.dropped, list(analyzer.possession.events),
                          time.monotonic() - t0, judged)
