"""Temporal stage: reads per-frame descriptions in order and reasons over time.

Two layers:

1. Segmentation (always on, no model needed): consecutive frames with the same
   description are merged into segments with start/end timestamps, so a change
   in description marks a candidate event boundary.
2. Window summaries (optional): every ``window`` descriptions, a text model is
   asked what happened over that period. Any ``VLMBackend`` works here, called
   with zero images, so the same vLLM server (or a cheaper text LLM) can do it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .backends.base import VLMBackend
from .frames import FrameDescription
from .prompts import TEMPORAL_PROMPT

log = logging.getLogger(__name__)


@dataclass
class Segment:
    text: str
    start_ts: float
    end_ts: float
    start_index: int
    end_index: int
    frames: int = 1


@dataclass
class WindowSummary:
    start_ts: float
    end_ts: float
    text: str


@dataclass
class TemporalStage:
    window: int = 8
    summarizer: VLMBackend | None = None
    summary_max_tokens: int = 48
    descriptions: list[FrameDescription] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    summaries: list[WindowSummary] = field(default_factory=list)
    _pending: list[FrameDescription] = field(default_factory=list)

    async def add(self, d: FrameDescription) -> None:
        if self.descriptions and d.index <= self.descriptions[-1].index:
            raise ValueError("descriptions must arrive in increasing frame order")
        self.descriptions.append(d)
        key = d.text.lower()
        if self.segments and self.segments[-1].text.lower() == key:
            s = self.segments[-1]
            s.end_ts, s.end_index, s.frames = d.timestamp, d.index, s.frames + 1
        else:
            self.segments.append(Segment(d.text, d.timestamp, d.timestamp, d.index, d.index))
        self._pending.append(d)
        if len(self._pending) >= self.window:
            await self._summarize()

    async def finish(self) -> None:
        if self._pending:
            await self._summarize()

    async def _summarize(self) -> None:
        batch, self._pending = self._pending, []
        if self.summarizer is None:
            return
        lines = "\n".join(f"t={d.timestamp:.1f}s: {d.text}" for d in batch)
        try:
            res = await self.summarizer.generate([], TEMPORAL_PROMPT.format(lines=lines), self.summary_max_tokens)
            self.summaries.append(WindowSummary(batch[0].timestamp, batch[-1].timestamp, res.text.strip()))
        except Exception as e:
            log.warning("temporal summary failed: %r", e)

    def events(self) -> list[Segment]:
        """Segment boundaries = moments where the description changed."""
        return self.segments[1:]
