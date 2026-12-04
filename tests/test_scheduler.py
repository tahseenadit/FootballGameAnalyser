import asyncio
import random

from videoanalyser.backends.base import VLMBackend, VLMResult
from videoanalyser.backends.mock import MockBackend
from videoanalyser.config import SchedulerConfig, TokenModel
from videoanalyser.frame_queue import DropOldestQueue
from videoanalyser.scheduler import InferenceScheduler


async def fill(q, frames):
    for f in frames:
        await q.put(f)
    await q.close()


async def run(backend, frames, **cfg):
    q = DropOldestQueue(1000)
    await fill(q, frames)
    out = []

    async def sink(d):
        out.append(d)

    sched = InferenceScheduler(backend, SchedulerConfig(**cfg), TokenModel(patch_size=14, extra_tokens_per_image=0))
    stats = await sched.run(q, sink)
    return out, stats


async def test_token_budget_limits_concurrency(make_frame):
    # 224x224 -> 256 visual + 24 prompt + 8 output = 288 per request; budget 1000 -> 3 in flight
    backend = MockBackend(latency_s=0.02)
    frames = [make_frame(i, 224, 224) for i in range(12)]
    out, stats = await run(backend, frames, max_concurrent_requests=8, visual_token_budget=1000)
    assert backend.max_in_flight == 3
    assert stats.peak_tokens_in_flight <= 1000
    assert [d.index for d in out] == list(range(12))


async def test_lower_resolution_allows_more_in_flight(make_frame):
    backend = MockBackend(latency_s=0.02)
    frames = [make_frame(i, 112, 112) for i in range(12)]  # 64+32 = 96 per request
    await run(backend, frames, max_concurrent_requests=8, visual_token_budget=1000)
    assert backend.max_in_flight == 8  # now capped by max_concurrent_requests


async def test_oversized_request_runs_alone(make_frame):
    backend = MockBackend(latency_s=0.01)
    out, stats = await run(backend, [make_frame(i, 448, 448) for i in range(3)], visual_token_budget=500)
    assert backend.max_in_flight == 1 and len(out) == 3 and stats.over_budget_requests == 3


class Jittery(VLMBackend):
    async def generate(self, frames, prompt, max_tokens):
        await asyncio.sleep(random.uniform(0, 0.03))
        return VLMResult(text=f"frame {frames[0].index} here extra")


async def test_results_emitted_in_order_despite_out_of_order_completion(make_frame):
    random.seed(1)
    out, _ = await run(Jittery(), [make_frame(i) for i in range(30)], max_concurrent_requests=8, visual_token_budget=10**6)
    assert [d.index for d in out] == list(range(30))
    assert out[5].text == "frame 5 here"  # clipped to 3 words


async def test_multi_frame_mode(make_frame):
    backend = MockBackend()
    out, stats = await run(backend, [make_frame(i) for i in range(7)], frames_per_request=3)
    assert backend.frames_per_call == [3, 3, 1]
    assert stats.requests == 3 and [d.index for d in out] == list(range(7))
    assert all(d.text for d in out)


async def test_failures_do_not_stop_stream(make_frame):
    backend = MockBackend(fail_every=3)
    out, stats = await run(backend, [make_frame(i) for i in range(9)])
    assert stats.failed_requests == 3
    assert [d.index for d in out] == [0, 1, 3, 4, 6, 7]


async def test_realtime_overload_drops_oldest(make_frame):
    # Producer: 1 frame / 5 ms. Model: 1 request in flight, 30 ms each. Queue holds 3.
    from videoanalyser.scheduler import InferenceScheduler

    q = DropOldestQueue(3)
    backend = MockBackend(latency_s=0.03)

    async def producer():
        for i in range(40):
            await q.put(make_frame(i))
            await asyncio.sleep(0.005)
        await q.close()

    out = []

    async def sink(d):
        out.append(d)

    sched = InferenceScheduler(backend, SchedulerConfig(max_concurrent_requests=1), TokenModel())
    await asyncio.gather(producer(), sched.run(q, sink))
    assert q.dropped > 20
    idx = [d.index for d in out]
    assert idx == sorted(idx) and idx[-1] >= 37  # stays near the live edge


async def test_offline_run_with_slow_model_drops_nothing():
    from videoanalyser.config import PipelineConfig, SamplerConfig
    from videoanalyser.pipeline import run_pipeline
    from videoanalyser.sampler import SyntheticSource

    cfg = PipelineConfig(sampler=SamplerConfig(fps=10), queue_size=2)
    report = await run_pipeline(SyntheticSource(seconds=2), MockBackend(latency_s=0.01), cfg)
    assert report.frames_dropped == 0 and report.stats.frames_described == 20
