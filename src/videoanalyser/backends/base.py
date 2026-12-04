from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..frames import Frame


@dataclass
class VLMResult:
    text: str
    prompt_tokens: int | None = None  # as reported by the server, includes visual tokens
    completion_tokens: int | None = None


class VLMBackend(ABC):
    """Pluggable VLM. Implement ``generate`` to add a new model/serving stack.

    ``generate`` must be safe to call concurrently: the scheduler issues several
    independent requests at once and relies on the server (e.g. vLLM continuous
    batching) to batch them on the GPU.
    """

    @abstractmethod
    async def generate(self, frames: list[Frame], prompt: str, max_tokens: int) -> VLMResult: ...

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
