import asyncio

import pytest

from videoanalyser.frame_queue import DropOldestQueue, QueueClosed


async def test_drops_oldest_when_full():
    dropped = []
    q = DropOldestQueue(3, on_drop=dropped.append)
    for i in range(5):
        await q.put(i)
    assert len(q) == 3 and q.dropped == 2 and dropped == [0, 1]
    assert [await q.get() for _ in range(3)] == [2, 3, 4]


async def test_get_waits_and_close_drains():
    q = DropOldestQueue(2)
    getter = asyncio.create_task(q.get())
    await asyncio.sleep(0)
    await q.put("a")
    assert await getter == "a"
    await q.put("b")
    await q.close()
    assert await q.get() == "b"
    with pytest.raises(QueueClosed):
        await q.get()
    with pytest.raises(QueueClosed):
        await q.put("c")


async def test_get_many_waits_for_n_unless_closed():
    q = DropOldestQueue(10)
    t = asyncio.create_task(q.get_many(3))
    await q.put(1)
    await q.put(2)
    await asyncio.sleep(0.01)
    assert not t.done()
    await q.put(3)
    assert await t == [1, 2, 3]
    await q.put(4)
    await q.close()
    assert await q.get_many(3) == [4]


async def test_blocking_put_applies_backpressure():
    q = DropOldestQueue(2)
    await q.put(1, block=True)
    await q.put(2, block=True)
    t = asyncio.create_task(q.put(3, block=True))
    await asyncio.sleep(0.01)
    assert not t.done() and q.dropped == 0
    assert await q.get() == 1
    await t
    assert [await q.get(), await q.get()] == [2, 3] and q.dropped == 0
