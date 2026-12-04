"""Inference scheduler: admits VLM requests within a token budget.

Approach B (default): each frame is an independent request. Several requests
are kept in flight at once so the serving engine (vLLM) can continuously batch
them on the GPU. The scheduler's job is admission control:

* at most ``max_concurrent_requests`` requests in flight, and
* the sum of each in-flight request's estimated tokens
  (visual tokens + prompt tokens + output tokens) stays within
  ``visual_token_budget``.

Capacity is reserved *before* frames are taken from the queue, so frames wait
in the drop-oldest queue (where stale ones get discarded) rather than inside
the scheduler. Results are re-ordered so downstream stages always see
descriptions in frame order, even when requests finish out of order.

Set ``frames_per_request`` to 2-3 for the motion-aware mode (Approach A on a
short window): consecutive frames share one prompt.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .backends.base import VLMBackend
from .config import SchedulerConfig, TokenModel
from .frame_queue import DropOldestQueue, QueueClosed
from .frames import Frame, FrameDescription
from .prompts import MULTI_FRAME_PROMPT, SINGLE_FRAME_PROMPT, clean_words, parse_multi_frame
from .tokens import request_cost, tokens_per_frame

log = logging.getLogger(__name__)

DescriptionSink = Callable[[FrameDescription], Awaitable[None]]


@dataclass
class SchedulerStats:
    requests: int = 0
    frames_described: int = 0
    failed_requests: int = 0
    peak_tokens_in_flight: int = 0
    peak_requests_in_flight: int = 0
    over_budget_requests: int = 0
    latencies_s: list[float] = field(default_factory=list)

    @property
    def mean_latency_s(self) -> float:
        return sum(self.latencies_s) / len(self.latencies_s) if self.latencies_s else 0.0


class InferenceScheduler:
    def __init__(
        self,
        backend: VLMBackend,
        cfg: SchedulerConfig,
        token_model: TokenModel,
        single_prompt: str = SINGLE_FRAME_PROMPT,
        multi_prompt: str = MULTI_FRAME_PROMPT,
    ) -> None:
        if cfg.frames_per_request < 1:
            raise ValueError("frames_per_request must be >= 1")
        if cfg.max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be >= 1")
        self.backend = backend
        self.cfg = cfg
        self.token_model = token_model
        self.single_prompt = single_prompt
        self.multi_prompt = multi_prompt
        self.stats = SchedulerStats()
        self._tokens_in_flight = 0
        self._requests_in_flight = 0
        self._cond = asyncio.Condition()
        self._last_cost: int | None = None

    # -- budget accounting -------------------------------------------------

    def cost_for(self, frames: list[Frame]) -> int:
        per_frame = tokens_per_frame(frames[0].height, frames[0].width, self.token_model)
        return request_cost(len(frames), per_frame, self.cfg)

    def _fits(self, cost: int) -> bool:
        if self._requests_in_flight >= self.cfg.max_concurrent_requests:
            return False
        if self._requests_in_flight == 0:
            return True  # always allow one request, even if it alone exceeds the budget
        return self._tokens_in_flight + cost <= self.cfg.visual_token_budget

    async def _wait_for_capacity(self, cost: int) -> None:
        async with self._cond:
            await self._cond.wait_for(lambda: self._fits(cost))

    async def _reserve(self, cost: int) -> None:
        async with self._cond:
            await self._cond.wait_for(lambda: self._fits(cost))
            if cost > self.cfg.visual_token_budget:
                self.stats.over_budget_requests += 1
                log.warning(
                    "request needs %d tokens > budget %d; running it alone "
                    "(lower resolution or frames_per_request)",
                    cost,
                    self.cfg.visual_token_budget,
                )
            self._tokens_in_flight += cost
            self._requests_in_flight += 1
            self.stats.peak_tokens_in_flight = max(self.stats.peak_tokens_in_flight, self._tokens_in_flight)
            self.stats.peak_requests_in_flight = max(
                self.stats.peak_requests_in_flight, self._requests_in_flight
            )

    async def _release(self, cost: int) -> None:
        async with self._cond:
            self._tokens_in_flight -= cost
            self._requests_in_flight -= 1
            self._cond.notify_all()

    # -- main loop -----------------------------------------------------------

    async def run(self, queue: DropOldestQueue[Frame], sink: DescriptionSink) -> SchedulerStats:
        k = self.cfg.frames_per_request
        results: dict[int, list[FrameDescription]] = {}
        next_emit = 0
        emit_lock = asyncio.Lock()
        tasks: set[asyncio.Task] = set()

        async def flush() -> None:
            nonlocal next_emit
            async with emit_lock:
                while next_emit in results:
                    for d in results.pop(next_emit):
                        await sink(d)
                    next_emit += 1

        async def worker(seq: int, frames: list[Frame], cost: int) -> None:
            t0 = time.monotonic()
            descs: list[FrameDescription] = []
            try:
                texts = await asyncio.wait_for(self._infer(frames), self.cfg.request_timeout_s)
                dt = time.monotonic() - t0
                self.stats.latencies_s.append(dt)
                descs = [
                    FrameDescription(f.index, f.timestamp, t, latency_s=dt, batch_id=seq)
                    for f, t in zip(frames, texts)
                ]
                self.stats.frames_described += len(descs)
            except Exception as e:  # keep the stream alive on single failures
                self.stats.failed_requests += 1
                log.warning("request %d (frames %s) failed: %r", seq, [f.index for f in frames], e)
            finally:
                await self._release(cost)
            results[seq] = descs
            await flush()

        seq = 0
        while True:
            # Reserve capacity first so frames stay in the drop-oldest queue meanwhile.
            if self._last_cost is not None:
                await self._wait_for_capacity(self._last_cost)
            try:
                frames = await queue.get_many(k)
            except QueueClosed:
                break
            cost = self.cost_for(frames)
            self._last_cost = cost
            await self._reserve(cost)
            self.stats.requests += 1
            t = asyncio.create_task(worker(seq, frames, cost))
            tasks.add(t)
            t.add_done_callback(tasks.discard)
            seq += 1

        if tasks:
            await asyncio.gather(*tasks)
        await flush()
        return self.stats

    async def _infer(self, frames: list[Frame]) -> list[str]:
        max_tokens = self.cfg.max_output_tokens * len(frames) + (4 * (len(frames) - 1))
        if len(frames) == 1:
            res = await self.backend.generate(frames, self.single_prompt, max_tokens)
            return [clean_words(res.text)]
        prompt = self.multi_prompt.format(n=len(frames))
        res = await self.backend.generate(frames, prompt, max_tokens)
        return parse_multi_frame(res.text, len(frames))
