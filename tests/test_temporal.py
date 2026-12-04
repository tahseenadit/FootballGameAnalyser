from videoanalyser.backends.base import VLMBackend, VLMResult
from videoanalyser.frames import FrameDescription
from videoanalyser.temporal import TemporalStage


class Echo(VLMBackend):
    def __init__(self):
        self.prompts = []

    async def generate(self, frames, prompt, max_tokens):
        assert frames == []
        self.prompts.append(prompt)
        return VLMResult(text="person stands up")


async def test_segments_and_summaries():
    texts = ["person sitting"] * 3 + ["person standing"] * 2 + ["person walking"]
    echo = Echo()
    t = TemporalStage(window=4, summarizer=echo)
    for i, x in enumerate(texts):
        await t.add(FrameDescription(i, i * 0.5, x))
    await t.finish()
    assert [(s.text, s.frames, s.start_ts, s.end_ts) for s in t.segments] == [
        ("person sitting", 3, 0.0, 1.0), ("person standing", 2, 1.5, 2.0), ("person walking", 1, 2.5, 2.5)]
    assert [e.text for e in t.events()] == ["person standing", "person walking"]
    assert len(t.summaries) == 2 and "t=1.5s: person standing" in echo.prompts[0]


async def test_rejects_out_of_order():
    import pytest

    t = TemporalStage()
    await t.add(FrameDescription(2, 1.0, "a"))
    with pytest.raises(ValueError):
        await t.add(FrameDescription(1, 0.5, "b"))
