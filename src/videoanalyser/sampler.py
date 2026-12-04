"""Frame sampler: reduce temporal (FPS) and spatial (resolution) redundancy."""

from __future__ import annotations

import asyncio
import time
from typing import Iterable, Iterator, Protocol

import numpy as np
from PIL import Image

from .config import SamplerConfig
from .frames import Frame


class FrameSource(Protocol):
    """Yields (timestamp_seconds, RGB uint8 array HxWx3) for every source frame."""

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]: ...


class VideoFileSource:
    """Reads a video file, camera index or stream URL with OpenCV."""

    def __init__(self, path: str | int) -> None:
        self.path = path

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        try:
            import cv2
        except ImportError as e:  # pragma: no cover - depends on env
            raise RuntimeError(
                "Reading video requires OpenCV: pip install 'videoanalyser[video]'"
            ) from e
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.path!r}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                ts = pos_ms / 1000.0 if pos_ms and pos_ms > 0 else i / src_fps
                yield ts, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                i += 1
        finally:
            cap.release()


class SyntheticSource:
    """Moving square on a gradient; useful for tests and demos without a video."""

    def __init__(self, seconds: float = 5.0, fps: float = 30.0, size: tuple[int, int] = (720, 1280)):
        self.seconds, self.fps, self.size = seconds, fps, size

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        h, w = self.size
        n = int(self.seconds * self.fps)
        base = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
        for i in range(n):
            img = np.stack([base, base[:, ::-1], np.full_like(base, 60)], axis=-1)
            x = int((i / max(n - 1, 1)) * (w - h // 4))
            img[h // 3 : h // 3 + h // 4, x : x + h // 4] = (255, 0, 0)
            yield i / self.fps, img


def target_size(src_w: int, src_h: int, cfg: SamplerConfig) -> tuple[int, int]:
    w = min(cfg.width, src_w)
    h = cfg.height if cfg.height is not None else max(1, round(src_h * w / src_w))
    return w, h


class FrameSampler:
    """Keeps frames at ``cfg.fps`` (by timestamp) and downsizes them.

    Selection is timestamp based, so it works for variable-frame-rate sources
    and for any ratio between source FPS and target FPS.
    """

    def __init__(self, source: Iterable[tuple[float, np.ndarray]], cfg: SamplerConfig) -> None:
        if cfg.fps <= 0:
            raise ValueError("fps must be positive")
        self.source = source
        self.cfg = cfg

    def __iter__(self) -> Iterator[Frame]:
        interval = 1.0 / self.cfg.fps
        next_ts = 0.0
        out = 0
        for ts, rgb in self.source:
            if ts + 1e-9 < next_ts:
                continue
            # Skip ahead if the source jumped (avoid bursts after gaps).
            while next_ts <= ts + 1e-9:
                next_ts += interval
            img = Image.fromarray(rgb)
            img = img.resize(target_size(img.width, img.height, self.cfg), Image.BILINEAR)
            yield Frame(index=out, timestamp=ts, image=img)
            out += 1
            if self.cfg.max_frames is not None and out >= self.cfg.max_frames:
                return

    async def produce(self, queue) -> None:
        """Push sampled frames into ``queue`` (a DropOldestQueue), then close it.

        Decoding runs in a worker thread so it never blocks the event loop. With
        ``realtime=True`` frames are released on the source clock and the queue
        drops the oldest frame when inference falls behind. Without it (offline
        file processing) the sampler waits for queue space so every frame is used.
        """
        it = iter(self)
        start = time.monotonic()
        sentinel = object()
        try:
            while True:
                frame = await asyncio.to_thread(next, it, sentinel)
                if frame is sentinel:
                    break
                if self.cfg.realtime:
                    delay = frame.timestamp - (time.monotonic() - start)
                    if delay > 0:
                        await asyncio.sleep(delay)
                # Live: drop stale frames. Offline file: apply backpressure instead.
                await queue.put(frame, block=not self.cfg.realtime)
        finally:
            await queue.close()
