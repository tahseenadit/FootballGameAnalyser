from __future__ import annotations

import re

SINGLE_FRAME_PROMPT = (
    "Describe the main action in this frame in 2-3 words. "
    "Reply with the words only, no punctuation."
)

MULTI_FRAME_PROMPT = (
    "You are given {n} consecutive video frames in time order. "
    "Describe each frame in 2-3 words, focusing on motion or change. "
    "Reply with exactly {n} lines formatted as '<frame number>: <words>'."
)

TEMPORAL_PROMPT = (
    "These are short descriptions of consecutive video frames, in time order:\n"
    "{lines}\n"
    "In one short sentence, what is happening over this period?"
)

_LINE_RE = re.compile(r"^\s*(?:frame\s*)?(\d+)\s*[:.)\-]\s*(.+?)\s*$", re.IGNORECASE)


def clean_words(text: str, max_words: int = 3) -> str:
    words = re.sub(r"[^\w\s'-]", " ", text).split()
    return " ".join(words[:max_words])


def parse_multi_frame(text: str, n: int) -> list[str]:
    """Parse '1: person walking' style lines; tolerant of model formatting drift."""
    by_num: dict[int, str] = {}
    loose: list[str] = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        m = _LINE_RE.match(line)
        if m and 1 <= int(m.group(1)) <= n:
            by_num.setdefault(int(m.group(1)), clean_words(m.group(2)))
        else:
            loose.append(clean_words(line))
    out = []
    for i in range(1, n + 1):
        if i in by_num:
            out.append(by_num[i])
        elif loose:
            out.append(loose.pop(0))
        else:
            out.append("")
    return out
