"""Backend + pipeline + experiment against a fake vLLM OpenAI-compatible server."""

import base64
import io
import json
import math

import httpx
from PIL import Image

from videoanalyser.backends.openai_compat import OpenAICompatibleBackend
from videoanalyser.config import PipelineConfig, SamplerConfig, SchedulerConfig
from videoanalyser.pipeline import run_pipeline
from videoanalyser.sampler import SyntheticSource


def fake_vllm(requests: list):
    """Pretends to be Qwen2-VL-like: 28px effective patches (14px + 2x2 merge), +2 markers per image."""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        requests.append(body)
        content = body["messages"][0]["content"]
        prompt_tokens = 20
        n_img = 0
        for part in content:
            if part["type"] == "image_url":
                n_img += 1
                b64 = part["image_url"]["url"].split(",", 1)[1]
                w, h = Image.open(io.BytesIO(base64.b64decode(b64))).size
                prompt_tokens += math.ceil(h / 28) * math.ceil(w / 28) + 2
        text = "person walking" if n_img <= 1 else "\n".join(f"{i+1}: person walking" for i in range(n_img))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 2},
        })

    return handler


def backend(requests):
    client = httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(fake_vllm(requests)))
    return OpenAICompatibleBackend(model="m", client=client)


async def test_request_format_and_pipeline():
    reqs = []
    cfg = PipelineConfig(sampler=SamplerConfig(fps=2, width=224), scheduler=SchedulerConfig(frames_per_request=2))
    async with backend(reqs) as b:
        report = await run_pipeline(SyntheticSource(seconds=2), b, cfg)
    assert report.stats.frames_described == 4 and len(reqs) == 2
    content = reqs[0]["messages"][0]["content"]
    assert content[0]["type"] == "text" and [c["type"] for c in content[1:]] == ["image_url"] * 2
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert reqs[0]["max_tokens"] >= 16
    assert report.to_dict()["descriptions"][0]["text"] == "person walking"


def test_experiment_server_method(monkeypatch, capsys):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import measure_visual_tokens as m

    reqs = []
    orig = OpenAICompatibleBackend.__init__

    def patched(self, *a, **k):
        k["client"] = httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(fake_vllm(reqs)))
        orig(self, *a, **k)

    monkeypatch.setattr(OpenAICompatibleBackend, "__init__", patched)
    rows = []
    monkeypatch.setattr(m, "print_table", lambda r, a: rows.extend(r))
    m.main(["server", "--sizes", "224x224,448x448", "--requests", "4", "--concurrency", "2"])
    assert [r.measured for r in rows] == [66, 258]  # (224/28)^2 + 2, (448/28)^2 + 2
    assert [r.estimate for r in rows] == [256, 1024]
    assert rows[0].frames_in_budget == 4096 // 66 and rows[0].frames_per_s > 0
