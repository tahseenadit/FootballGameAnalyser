import numpy as np
import pytest
from PIL import Image

from football_sim import SHIRTS, SimDetector, SimSource, frame_at
from videoanalyser.config import SamplerConfig
from videoanalyser.football import BallTracker, EventKind, FootballConfig, GroundMapper, PossessionDetector, TeamClassifier
from videoanalyser.football.analyzer import FootballAnalyzer, run_football
from videoanalyser.football.ball import BallState
from videoanalyser.football.config import EventThresholds
from videoanalyser.football.events import PlayerPos
from videoanalyser.football.overlay import VideoWriter, to_json, to_webvtt
from videoanalyser.football.teams import jersey_color
from videoanalyser.football.types import Detection
from videoanalyser.frames import Frame


def cfg(**kw):
    return FootballConfig(sampler=SamplerConfig(fps=10, width=1280), team_warmup_samples=40, **kw)


# ---------------------------------------------------------------- end to end


async def test_synthetic_match_detects_dribble_pass_interception(tmp_path):
    writer = VideoWriter(str(tmp_path / "out.mp4"), 10)
    report = await run_football(SimSource(), SimDetector(), cfg(), writer=writer)
    kinds = [(e.kind, e.from_id, e.to_id) for e in report.events]
    assert kinds == [
        (EventKind.DRIBBLE, 1, 1),
        (EventKind.PASS, 1, 2),
        (EventKind.INTERCEPTION, 2, 5),
    ]
    dribble, pas, inter = report.events
    assert 2.0 <= dribble.t <= 4.0 and dribble.distance_m >= 3.0
    assert 4.5 <= pas.t <= 5.0 and pas.peak_speed_mps > 8 and 7 <= pas.distance_m <= 9
    assert pas.from_team == pas.to_team and inter.from_team != inter.to_team
    assert report.frames_dropped == 0
    assert (tmp_path / "out.mp4").stat().st_size > 10_000


def test_team_classifier_separates_kits_and_flags_referee():
    tc = TeamClassifier(warmup=40)
    _, dets = frame_at(0.0)
    players = [d for d in dets if d.is_player]
    img = Image.fromarray(frame_at(0.0)[0])
    for _ in range(6):
        teams = tc.assign(img, players)
    by_id = {d.track_id: teams[i] for i, d in enumerate(players)}
    assert len({by_id[i] for i in (1, 2, 3, 4)}) == 1
    assert len({by_id[i] for i in (5, 6, 7, 8)}) == 1
    assert by_id[1] != by_id[5] and None not in (by_id[1], by_id[5])
    assert by_id[9] is None  # referee kit matches neither team


def test_jersey_color_ignores_grass():
    img = Image.new("RGB", (100, 100), (40, 140, 50))
    img.paste(SHIRTS["B"], (40, 20, 60, 50))
    c = jersey_color(img, Detection("player", (30, 10, 70, 100)))
    assert np.allclose(c, SHIRTS["B"], atol=5)


# ------------------------------------------------------------- rule details

TH = EventThresholds()


def ball(t, x, y=0.0, speed=0.0):
    return BallState(t, (x, y), (x, y), speed, True)


def run(det, script):
    out = []
    for t, players, b in script:
        out += det.update(t, players, b)
    return out


def hold(t0, t1, pid, team, x, step=0.1):
    t = t0
    while t < t1 - 1e-9:
        yield t, [PlayerPos(pid, team, (x, 0.0))], ball(t, x + 0.3)
        t = round(t + step, 6)


def test_brief_touch_by_opponent_is_not_interception():
    d = PossessionDetector(TH)
    script = list(hold(0, 1, 1, "A", 0))
    script += list(hold(1, 1.3, 5, "B", 0))  # 0.3 s < interception_min_s
    script += list(hold(1.3, 2.5, 1, "A", 0))
    assert run(d, script) == []


def test_slow_short_same_team_transfer_is_not_a_pass():
    d = PossessionDetector(TH)
    script = list(hold(0, 1, 1, "A", 0)) + list(hold(1, 2, 2, "A", 1.0))  # 1 m, no speed
    assert run(d, script) == []


def test_ball_loose_too_long_breaks_the_chain():
    d = PossessionDetector(TH)
    script = list(hold(0, 1, 1, "A", 0))
    script += [(1 + i * 0.1, [], ball(1 + i * 0.1, 20, speed=10)) for i in range(50)]  # 5 s loose
    script += list(hold(6, 7, 2, "A", 20))
    assert run(d, script) == []


def test_ball_tracker_bridges_gap_and_rejects_teleport():
    m = GroundMapper()
    m.px_per_m = 50.0
    bt = BallTracker(max_gap_s=0.5)
    b = lambda x: [Detection("ball", (x - 5, 0, x + 5, 10), 0.5)]
    assert bt.update(0.0, b(100), m).observed
    s = bt.update(0.1, b(150), m)
    assert s.speed_mps == pytest.approx(5.0, rel=0.01)  # 50 px = 1 m in 0.1 s, smoothed 0.5 -> 5 m/s
    assert not bt.update(0.2, [], m).observed  # held through short gap
    assert bt.update(0.3, b(5000), m).observed is False  # 97 m jump in 0.2 s rejected
    assert bt.update(1.0, [], m) is None  # gap too long


def test_webvtt_and_json():
    from videoanalyser.football.events import Event

    e = Event(EventKind.PASS, 65.5, 65.0, 1, 2, "A", "A", 8.0, 12.0)
    vtt = to_webvtt([e], 2.5)
    assert vtt.startswith("WEBVTT") and "00:01:05.500 --> 00:01:08.000" in vtt and "Pass: Team A #1 -> #2" in vtt
    assert '"kind": "pass"' in to_json([e])


async def test_commentary_is_added_on_top_of_rules():
    from videoanalyser.backends.base import VLMBackend, VLMResult
    from videoanalyser.football.commentary import Commentator

    class Fake(VLMBackend):
        async def generate(self, frames, prompt, max_tokens):
            assert frames == [] and '"kind"' in prompt
            return VLMResult(text="What a move!")

    report = await run_football(SimSource(), SimDetector(), cfg(), commentator=Commentator(Fake()))
    assert len(report.commentary) == 3 and report.commentary[0][1] == "What a move!"


def test_homography_mapper():
    H = np.diag([0.1, 0.1, 1.0])  # 10 px = 1 m
    m = GroundMapper(H)
    assert m.ready and m.to_ground((50, 20)) == pytest.approx((5.0, 2.0))


def test_team_fit_without_referee_keeps_both_teams_whole():
    rng = np.random.default_rng(0)
    red = rng.normal((200, 30, 30), 8, (40, 3))
    blue = rng.normal((30, 60, 200), 8, (40, 3))
    tc = TeamClassifier()
    tc.fit(np.concatenate([red, blue]))
    assert tc.other_center is None
    assert {tc.predict_color(c) for c in red} == {"A"} and {tc.predict_color(c) for c in blue} == {"B"}


def test_resolve_device_falls_back_when_hardware_missing():
    from videoanalyser.football.detector import resolve_device

    none = {"cuda": False, "mps": False}
    mac = {"cuda": False, "mps": True}
    gpu = {"cuda": True, "mps": False}
    assert resolve_device(None, none) == "cpu"
    assert resolve_device("auto", mac) == "mps"
    assert resolve_device(None, gpu) == "0"
    assert resolve_device("0", none) == "cpu"  # the reported crash: device=0 without CUDA
    assert resolve_device("cuda:0", mac) == "mps"
    assert resolve_device("mps", none) == "cpu"
    assert resolve_device("0", gpu) == "0" and resolve_device("cpu", gpu) == "cpu"


def test_plausible_ball_rejects_off_pitch_and_wrong_size():
    from PIL import ImageDraw

    from videoanalyser.football.ball import plausible_ball

    img = Image.new("RGB", (400, 300), (40, 140, 50))  # grass
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 400, 60), fill=(230, 230, 230))  # advertising board / stands
    ball = lambda x, y, r=4: Detection("ball", (x - r, y - r, x + r, y + r), 0.2)
    assert plausible_ball(img, ball(200, 200), player_height_px=60)  # on grass, 8 px vs 60 px player
    assert not plausible_ball(img, ball(200, 30), player_height_px=60)  # on the board
    assert not plausible_ball(img, ball(200, 200, r=15), player_height_px=60)  # 30 px: a head or shoe
    assert plausible_ball(img, ball(200, 200, r=15), player_height_px=None)  # no players yet: grass check only


def test_analyzer_ignores_implausible_balls():
    analyzer = FootballAnalyzer(cfg())
    arr, dets = frame_at(0.0)
    fake = Detection("ball", (600, 0, 610, 10), 0.9)  # high confidence, but in the top-left off the grass
    img = Image.fromarray(arr)
    from videoanalyser.football.analyzer import FootballAnalyzer as _A  # noqa: F401

    from PIL import ImageDraw
    ImageDraw.Draw(img).rectangle((560, 0, 650, 40), fill=(230, 230, 230))
    r = analyzer.process(Frame(0, 0.0, img), dets + [fake])
    assert r.ball is not None and r.ball.pixel != fake.center
