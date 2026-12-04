from __future__ import annotations

from dataclasses import dataclass

PLAYER_CLASSES = ("player", "goalkeeper")


@dataclass(frozen=True)
class Detection:
    """One detected object, in pixel coordinates of the sampled frame."""

    cls: str  # "player" | "goalkeeper" | "referee" | "ball"
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    conf: float = 1.0
    track_id: int | None = None

    @property
    def is_player(self) -> bool:
        return self.cls in PLAYER_CLASSES

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre: where a player touches the ground."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]
