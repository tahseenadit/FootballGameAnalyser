from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image


@dataclass(frozen=True)
class Frame:
    """A sampled, already-downscaled frame."""

    index: int  # sequential index among *sampled* frames (0, 1, 2, ...)
    timestamp: float  # seconds from the start of the source
    image: Image.Image = field(repr=False, compare=False)

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height
