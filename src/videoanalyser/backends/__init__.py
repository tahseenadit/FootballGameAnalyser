from .base import VLMBackend, VLMResult
from .mock import MockBackend
from .openai_compat import OpenAICompatibleBackend

__all__ = ["VLMBackend", "VLMResult", "MockBackend", "OpenAICompatibleBackend", "create_backend"]


def create_backend(kind: str, **kwargs) -> VLMBackend:
    """Factory for the CLI. ``kind`` is 'openai' (vLLM / any OpenAI-compatible server) or 'mock'."""
    if kind in ("openai", "vllm"):
        return OpenAICompatibleBackend(**kwargs)
    if kind == "mock":
        return MockBackend(**{k: v for k, v in kwargs.items() if k in ("latency_s",)})
    raise ValueError(f"unknown backend {kind!r}")
