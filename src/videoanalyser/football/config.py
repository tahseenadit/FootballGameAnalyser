from __future__ import annotations

from dataclasses import dataclass, field

from ..config import SamplerConfig


@dataclass
class EventThresholds:
    """All distances in metres, times in seconds, speeds in m/s.

    Without a pitch homography, metres are approximated from the median player
    height on screen (a player ~1.8 m tall), so thresholds survive camera zoom.
    """

    possess_dist_m: float = 1.5  # ball within this distance of a player's feet = in possession
    possess_min_s: float = 0.2  # ... for at least this long
    interception_min_s: float = 0.6  # opponent must keep the ball this long (filters deflections)
    dribble_min_dist_m: float = 3.0  # carry the ball this far while in possession = dribble
    pass_min_speed_mps: float = 4.0  # ball moving at least this fast between players = pass
    pass_min_dist_m: float = 4.0  # ... or travelling at least this far
    max_loose_s: float = 4.0  # longer without a possessor resets the chain


@dataclass
class FootballConfig:
    # Ball needs a much higher sampling rate than scene description: a pass lasts ~0.5-2 s.
    sampler: SamplerConfig = field(default_factory=lambda: SamplerConfig(fps=10.0, width=1280))
    queue_size: int = 30
    thresholds: EventThresholds = field(default_factory=EventThresholds)
    player_height_m: float = 1.8
    team_warmup_samples: int = 60  # jersey colours collected before teams are fitted
    ball_max_gap_s: float = 1.0  # interpolate ball position across gaps up to this long
    event_display_s: float = 2.5  # how long each event label stays on screen
