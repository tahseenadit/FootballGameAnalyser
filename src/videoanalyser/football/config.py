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
class QuickThresholds:
    own_dist_m: float = 2.0
    confirm_frames: int = 2
    window_s: float = 0.5
    dribble_ball_min_m: float = 0.8  # ball moved at least this far within the window ...
    dribble_player_min_m: float = 0.5  # ... and so did the owner ...
    dribble_min_cos: float = 0.6  # ... in the same direction
    dribble_cooldown_s: float = 2.0  # one dribble label per player per this many seconds
    pass_min_dist_m: float = 3.0
    same_player_dist_m: float = 1.0  # new ID this close to the old owner = re-numbered, not a pass
    max_gap_s: float = 3.0  # owner change later than this after the last owner: no event


@dataclass
class NearestThresholds:
    """Shortest-line rules: a line from every player to the ball, every frame."""
    touch_m: float = 1.0  # a line this short is "almost 0": the player is on the ball
    receive_m: float = 3.0  # a new shortest line must be at most this long to count as having the ball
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
    thresholds: EventThresholds = field(default_factory=EventThresholds)
    # "nearest": shortest player-to-ball line per frame (default). "quick": owner + motion rules.
    # "possession": the slower, stricter state machine. "llm": an LLM decides from batches of positions.
    rules: str = "nearest"
    quick: QuickThresholds = field(default_factory=QuickThresholds)
    nearest: NearestThresholds = field(default_factory=NearestThresholds)
    compensate_camera: bool = True
    player_height_m: float = 1.8
    team_warmup_samples: int = 60  # jersey colours collected before teams are fitted
    ball_max_gap_s: float = 1.0  # interpolate ball position across gaps up to this long
    event_display_s: float = 2.5  # how long each event label stays on screen
