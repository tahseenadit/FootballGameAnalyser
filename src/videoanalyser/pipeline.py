from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterable

import numpy as np

from .backends.base import VLMBackend
from .config import PipelineConfig
from .frame_queue import DropOldestQueue
from .frames import Frame, FrameDescription
from .sampler import FrameSampler
from .scheduler import InferenceScheduler, SchedulerStats
from .temporal import TemporalStage

log = logging.getLogger(__name__)


@dataclass
class PipelineReport:
    frames_sampled: int
    frames_dropped: int
    stats: SchedulerStats
    temporal: TemporalStage
    wall_time_s: float

    def to_dict(self) -> dict:
        return {
            "frames_sampled": self.frames_sampled,
            "frames_dropped": self.frames_dropped,
            "frames_described": self.stats.frames_described,
            "requests": self.stats.requests,
            "failed_requests": self.stats.failed_requests,
            "peak_tokens_in_flight": self.stats.peak_tokens_in_flight,
            "peak_requests_in_flight": self.stats.peak_requests_in_flight,
            "mean_latency_s": round(self.stats.mean_latency_s, 4),
            "wall_time_s": round(self.wall_time_s, 3),
            "descriptions": [
                {"index": d.index, "t": round(d.timestamp, 3), "text": d.text}
                for d in self.temporal.descriptions
            ],
            "segments": [
                {"text": s.text, "start": round(s.start_ts, 3), "end": round(s.end_ts, 3), "frames": s.frames}
                for s in self.temporal.segments
            ],
            "summaries": [
                {"start": round(s.start_ts, 3), "end": round(s.end_ts, 3), "text": s.text}
                for s in self.temporal.summaries
            ],
        }


async def run_pipeline(
    source: Iterable[tuple[float, np.ndarray]],
    backend: VLMBackend,
    config: PipelineConfig | None = None,
    summarizer: VLMBackend | None = None,
    on_description: Callable[[FrameDescription], Awaitable[None] | None] | None = None,
) -> PipelineReport:
    """sampler -> DropOldestQueue -> InferenceScheduler -> TemporalStage."""
    cfg = config or PipelineConfig()
    queue: DropOldestQueue[Frame] = DropOldestQueue(
        cfg.queue_size, on_drop=lambda f: log.debug("dropped stale frame %d", f.index)
    )
    sampler = FrameSampler(source, cfg.sampler)
    scheduler = InferenceScheduler(backend, cfg.scheduler, cfg.tokens)
    temporal = TemporalStage(window=cfg.temporal_window, summarizer=summarizer)

    async def sink(d: FrameDescription) -> None:
        await temporal.add(d)
        if on_description is not None:
            r = on_description(d)
            if asyncio.iscoroutine(r):
                await r

    t0 = time.monotonic()
    producer = asyncio.create_task(sampler.produce(queue))
    try:
        stats = await scheduler.run(queue, sink)
        await producer
    finally:
        if not producer.done():
            producer.cancel()
    await temporal.finish()
    return PipelineReport(queue.put_count, queue.dropped, stats, temporal, time.monotonic() - t0)
