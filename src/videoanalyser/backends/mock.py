"""Deterministic offline backend for tests, demos and scheduler benchmarking."""

from __future__ import annotations

import asyncio

import numpy as np

from ..frames import Frame
from .base import VLMBackend, VLMResult


def _describe(frame: Frame) -> str:
    arr = np.asarray(frame.image.convert("RGB"), dtype=np.float32)
    r, g, b = arr.reshape(-1, 3).mean(axis=0)
    tone = "bright" if (r + g + b) / 3 > 127 else "dark"
    hue = ("red", "green", "blue")[int(np.argmax([r, g, b]))]
    return f"{tone} {hue} scene"


class MockBackend(VLMBackend):
    def __init__(self, latency_s: float = 0.0, fail_every: int = 0) -> None:
        self.latency_s = latency_s
        self.fail_every = fail_every
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.frames_per_call: list[int] = []

    async def generate(self, frames: list[Frame], prompt: str, max_tokens: int) -> VLMResult:
        self.calls += 1
        call = self.calls
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.frames_per_call.append(len(frames))
        try:
            if self.latency_s:
                await asyncio.sleep(self.latency_s)
            if self.fail_every and call % self.fail_every == 0:
                raise RuntimeError(f"mock failure on call {call}")
            if len(frames) == 1:
                text = _describe(frames[0])
            else:
                text = "\n".join(f"{i + 1}: {_describe(f)}" for i, f in enumerate(frames))
            return VLMResult(text=text, prompt_tokens=None, completion_tokens=3 * len(frames))
        finally:
            self.in_flight -= 1
