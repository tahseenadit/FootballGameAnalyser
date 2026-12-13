from __future__ import annotations

from dataclasses import dataclass, field

from ..config import SamplerConfig
from .tactics import TacticsConfig


@dataclass
class NearestThresholds:
    """Shortest-line rules: a line from every player to the ball, every frame."""
    touch_m: float = 1.0  # a line this short is "almost 0": the player is on the ball
    receive_m: float = 3.0  # a new shortest line must be at most this long to count as having the ball
    intercept_m: float = 0.5  # ... and for a player of the other team, at most this long: right on the ball
    confirm_frames: int = 2  # a new shortest-line player must hold for this many frames (filters flicker)
    dribble_window_s: float = 1.0  # dribble: on the ball this long ...
    dribble_move_m: float = 1.0  # ... while the ball moved this far and the player half that
    dribble_cooldown_s: float = 1.5  # one dribble label per player per this many seconds
    same_player_dist_m: float = 1.0  # new ID this close to the old one = tracker re-numbered, not a pass
    max_gap_s: float = 3.0  # change of player later than this: no event
    label_hold_s: float = 1.0  # a PASS / INTERCEPTION box label stays this long, then DRIBBLE
    # Judge lines also while the ball is unseen and only held at its last position (up to
    # ball_max_gap_s). True gives instant labels (the receiver usually runs onto that spot);
    # False freezes the label until the ball is seen again.
    use_held_ball: bool = True


@dataclass
class FootballConfig:
    # Ball needs a much higher sampling rate than scene description: a pass lasts ~0.5-2 s.
    sampler: SamplerConfig = field(default_factory=lambda: SamplerConfig(fps=10.0, width=1280))
    queue_size: int = 30
    nearest: NearestThresholds = field(default_factory=NearestThresholds)
    compensate_camera: bool = True
    player_height_m: float = 1.8
    team_warmup_samples: int = 60  # jersey colours collected before teams are fitted
    # Ball path: when the ball is not seen, a stand-in keeps moving along its last direction
    # (slowing down, time constant ball_coast_s) for up to ball_max_gap_s; after that the
    # whole frame is searched again. A new detection only counts as the ball if it lies within
    # ball_gate_m of where the path says, a circle that grows by ball_gate_grow_mps per second
    # the ball has been missing.
    ball_max_gap_s: float = 1.0
    ball_coast_s: float = 0.5
    ball_gate_m: float = 2.0
    ball_gate_grow_mps: float = 25.0
    event_display_s: float = 2.5  # how long each event label stays on screen
    tactics: TacticsConfig = field(default_factory=TacticsConfig)
