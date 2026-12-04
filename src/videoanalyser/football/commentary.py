"""Optional: turn rule-detected events into one-line commentary with an LLM.

The rules decide *what* happened (fast, deterministic); the LLM only phrases it,
using the numbers as context. Any ``VLMBackend`` works (called with no images),
e.g. the same vLLM server or a small text model.
"""

from __future__ import annotations

import json
import logging

from ..backends.base import VLMBackend
from .events import Event

log = logging.getLogger(__name__)

PROMPT = (
    "You are a football commentator. Using only these facts, write one short, lively line "
    "(max 15 words). Do not invent player names.\nEvent: {event}\nRecent events: {recent}"
)


class Commentator:
    def __init__(self, backend: VLMBackend, max_tokens: int = 40) -> None:
        self.backend, self.max_tokens = backend, max_tokens

    async def comment(self, event: Event, recent: list[Event]) -> str | None:
        prompt = PROMPT.format(
            event=json.dumps(event.to_dict()),
            recent=json.dumps([e.to_dict()["text"] for e in recent[-5:]]),
        )
        try:
            res = await self.backend.generate([], prompt, self.max_tokens)
            return res.text.strip() or None
        except Exception as e:
            log.warning("commentary failed: %r", e)
            return None
