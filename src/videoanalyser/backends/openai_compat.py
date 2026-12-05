"""Backend for vLLM's OpenAI-compatible server (or any compatible endpoint).

Start a server, e.g.::

    vllm serve Qwen/Qwen2-VL-2B-Instruct --max-model-len 8192 \
        --limit-mm-per-prompt '{"image": 3}'

vLLM performs continuous batching across the concurrent requests we send.
"""

from __future__ import annotations

import base64
import io
import os

import httpx

from ..frames import Frame
from .base import VLMBackend, VLMResult


def encode_image(frame: Frame, fmt: str = "JPEG", quality: int = 90) -> str:
    buf = io.BytesIO()
    frame.image.convert("RGB").save(buf, format=fmt, quality=quality)
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


def build_messages(frames: list[Frame], prompt: str) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for f in frames:
        content.append({"type": "image_url", "image_url": {"url": encode_image(f)}})
    return [{"role": "user", "content": content}]


class OpenAICompatibleBackend(VLMBackend):
    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2-VL-2B-Instruct",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        temperature: float = 0.0,
        max_connections: int = 64,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=max_connections),
        )

    async def generate(self, frames: list[Frame], prompt: str, max_tokens: int) -> VLMResult:
        body = {
            "model": self.model,
            "messages": build_messages(frames, prompt),
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        r = await self._client.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        return VLMResult(
            text=(data["choices"][0]["message"].get("content") or "").strip(),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    async def chat(self, messages: list[dict], max_tokens: int, json_mode: bool = False) -> VLMResult:
        """Plain chat completion (text messages), optionally asking for a JSON object reply."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": self.temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = await self._client.post("/chat/completions", json=body)
        if r.status_code == 400 and json_mode:  # some servers don't support response_format: retry without
            body.pop("response_format")
            r = await self._client.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        return VLMResult(
            text=(data["choices"][0]["message"].get("content") or "").strip(),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    async def aclose(self) -> None:
        await self._client.aclose()
