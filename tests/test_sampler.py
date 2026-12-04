import numpy as np

from videoanalyser.config import SamplerConfig
from videoanalyser.frame_queue import DropOldestQueue, QueueClosed
from videoanalyser.sampler import FrameSampler, SyntheticSource


def test_fps_and_resize():
    frames = list(FrameSampler(SyntheticSource(seconds=3, fps=30), SamplerConfig(fps=2, width=224)))
    assert len(frames) == 6
    assert [f.index for f in frames] == list(range(6))
    assert [round(f.timestamp, 2) for f in frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert frames[0].image.size == (224, 126)  # 16:9 aspect kept


def test_explicit_height_and_max_frames():
    frames = list(FrameSampler(SyntheticSource(seconds=3), SamplerConfig(fps=5, width=112, height=112, max_frames=4)))
    assert len(frames) == 4 and frames[0].image.size == (112, 112)


def test_variable_frame_rate_and_gaps():
    src = [(t, np.zeros((10, 10, 3), np.uint8)) for t in (0.0, 0.1, 0.2, 2.0, 2.05, 2.6)]
    ts = [f.timestamp for f in FrameSampler(src, SamplerConfig(fps=2, width=10))]
    assert ts == [0.0, 2.0, 2.6]


async def test_produce_closes_queue():
    q = DropOldestQueue(100)
    await FrameSampler(SyntheticSource(seconds=1), SamplerConfig(fps=4)).produce(q)
    assert q.closed and len(q) == 4


def test_float_rounding_does_not_add_frames():
    for fps in (3, 6, 10, 15):
        frames = list(FrameSampler(SyntheticSource(seconds=2, fps=30), SamplerConfig(fps=fps)))
        assert len(frames) == 2 * fps, fps
