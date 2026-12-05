"""Bounded asyncio queue that drops the *oldest* unprocessed item when full.

Prioritises real-time results: if the sampler produces frames faster than the
model can describe them, stale frames are discarded instead of letting latency
grow without bound.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class QueueClosed(Exception):
    """Raised by ``get`` when the queue is closed and drained."""


class DropOldestQueue(Generic[T]):
    def __init__(self, maxsize: int, on_drop: Callable[[T], None] | None = None) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._items: deque[T] = deque()
        self._cond = asyncio.Condition()
        self._closed = False
        self._on_drop = on_drop
        self.dropped = 0
        self.put_count = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    async def put(self, item: T, block: bool = False) -> T | None:
        """Enqueue ``item`` and return the dropped item, if any.

        ``block=False`` (live sources): never waits; drops the oldest item when full.
        ``block=True`` (files processed offline): waits for space instead, so no
        frame is lost just because decoding is faster than inference.
        """
        async with self._cond:
            if block:
                await self._cond.wait_for(lambda: self._closed or len(self._items) < self.maxsize)
            if self._closed:
                raise QueueClosed("put on closed queue")
            dropped = None
            if len(self._items) >= self.maxsize:
                dropped = self._items.popleft()
                self.dropped += 1
                if self._on_drop:
                    self._on_drop(dropped)
            self._items.append(item)
            self.put_count += 1
            self._cond.notify_all()
            return dropped

    async def get(self) -> T:
        """Wait for and remove the oldest item. Raises QueueClosed when drained."""
        async with self._cond:
            while not self._items:
                if self._closed:
                    raise QueueClosed
                await self._cond.wait()
            item = self._items.popleft()
            self._cond.notify_all()
            return item

    async def get_many(self, n: int) -> list[T]:
        """Wait for at least one item, then take up to ``n`` immediately available.

        Waits for exactly ``n`` items unless the queue is closed, so multi-frame
        requests receive consecutive frames whenever possible.
        """
        async with self._cond:
            while len(self._items) < n and not self._closed:
                await self._cond.wait()
            if not self._items:
                raise QueueClosed
            items = [self._items.popleft() for _ in range(min(n, len(self._items)))]
            self._cond.notify_all()
            return items

    async def get_upto(self, n: int) -> list[T]:
        """Wait for one item, then also take whatever else is already waiting, up to ``n`` in all."""
        async with self._cond:
            while not self._items:
                if self._closed:
                    raise QueueClosed
                await self._cond.wait()
            items = [self._items.popleft() for _ in range(min(n, len(self._items)))]
            self._cond.notify_all()
            return items

    async def close(self) -> None:
        async with self._cond:
            self._closed = True
            self._cond.notify_all()
