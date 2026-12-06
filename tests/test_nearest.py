"""Shortest-line rules, on hand-made positions (metres)."""

from videoanalyser.football.ball import BallState
from videoanalyser.football.config import NearestThresholds
from videoanalyser.football.events import EventKind, PlayerPos
from videoanalyser.football.nearest import NearestLineDetector


def ball(x, y):
    return BallState(t=0.0, pixel=(0, 0), ground=(x, y), observed=True, speed_mps=0.0)


def run(det, frames, fps=10):
    out = []
    for i, (b, players) in enumerate(frames):
        ps = [PlayerPos(pid, team, xy) for pid, (team, xy) in players.items()]
        out += det.update(i / fps, ps, ball(*b))
    return [(e.kind, e.from_id, e.to_id) for e in out]


def test_dribble_needs_the_ball_to_move_with_the_player():
    still = [((0.3, 0), {1: ("A", (0, 0)), 9: ("B", (10, 0))})] * 20
    assert run(NearestLineDetector(), still) == []
    moving = [((0.3 + 0.2 * i, 0), {1: ("A", (0.2 * i, 0)), 9: ("B", (10, 0))}) for i in range(20)]
    assert run(NearestLineDetector(), moving) == [(EventKind.DRIBBLE, 1, 1)]


def test_pass_to_teammate_and_interception_by_opponent():
    frames = []
    frames += [((0.5, 0), {1: ("A", (0, 0)), 2: ("A", (10, 0)), 5: ("B", (20, 0))})] * 3
    frames += [((x, 0), {1: ("A", (0, 0)), 2: ("A", (10, 0)), 5: ("B", (20, 0))}) for x in (3, 5, 7)]  # in flight
    frames += [((9.5, 0), {1: ("A", (0, 0)), 2: ("A", (10, 0)), 5: ("B", (20, 0))})] * 3
    frames += [((x, 0), {1: ("A", (0, 0)), 2: ("A", (10, 0)), 5: ("B", (20, 0))}) for x in (13, 15, 17)]
    frames += [((19.5, 0), {1: ("A", (0, 0)), 2: ("A", (10, 0)), 5: ("B", (20, 0))})] * 3
    assert run(NearestLineDetector(), frames) == [(EventKind.PASS, 1, 2), (EventKind.INTERCEPTION, 2, 5)]


def test_one_frame_flicker_and_renumbered_player_are_not_events():
    base = {1: ("A", (0, 0)), 2: ("A", (6, 0)), 5: ("B", (1.5, 1))}
    frames = [((0.4, 0), base)] * 3 + [((1.2, 0.8), base)] + [((0.4, 0), base)] * 3  # opponent nearest for 1 frame
    assert run(NearestLineDetector(), frames) == []
    renum = [((0.4, 0), {1: ("A", (0, 0))})] * 3 + [((0.4, 0), {7: ("A", (0.2, 0))})] * 3
    assert run(NearestLineDetector(NearestThresholds()), renum) == []


def test_player_with_an_unsure_team_cannot_cause_an_interception():
    """A teammate whose jersey colour was misread for a moment (team not sure yet) must not create an interception."""
    det = NearestLineDetector()
    out = []
    frames = [((0.4, 0), [PlayerPos(1, "A", (0, 0))])] * 3
    frames += [((x, 0), [PlayerPos(1, "A", (0, 0)), PlayerPos(2, "B", (8, 0), sure=False)]) for x in (3, 5, 7.5, 7.6)]
    frames += [((7.6, 0), [PlayerPos(1, "A", (0, 0)), PlayerPos(2, "A", (8, 0), sure=True)])] * 3
    for i, (b, ps) in enumerate(frames):
        out += det.update(i / 10, ps, ball(*b))
    assert [(e.kind, e.from_id, e.to_id) for e in out] == [(EventKind.PASS, 1, 2)]


def test_frame_labels_follow_the_shortest_line():
    """Each frame the shortest-line player's box gets: dribble (same player), pass (same colour), interception."""
    det = NearestLineDetector()
    seq = []
    P = {1: ("A", (0, 0)), 2: ("A", (10, 0)), 5: ("B", (20, 0))}
    frames = [(0.5, 0)] * 3 + [(5, 0)] + [(9.5, 0)] * 15 + [(15, 0)] + [(19.5, 0)] * 3
    for i, b in enumerate(frames):
        det.update(i / 10, [PlayerPos(k, team, xy) for k, (team, xy) in P.items()], ball(*b))
        seq.append(det.frame_label)
    assert seq[1] == (1, "dribble") and seq[3] is None  # ball in flight: nobody within 3 m
    assert seq[5] == (2, "pass") and seq[14] == (2, "pass") and seq[15] == (2, "dribble")  # held 1 s, then dribble
    assert seq[-2] == (5, "interception")


def test_held_ball_can_be_ignored():
    """When the ball is not seen, the tracker holds its last spot; a player running past it is not a receiver."""
    det = NearestLineDetector(NearestThresholds(use_held_ball=False))
    out = []
    for i in range(4):  # #1 on the ball
        out += det.update(i / 10, [PlayerPos(1, "A", (0, 0)), PlayerPos(5, "B", (10, 0))], ball(0.4, 0))
    held = BallState(t=0.0, pixel=(0, 0), ground=(0.4, 0), observed=False, speed_mps=0.0)
    for i in range(4, 10):  # ball lost; #5 runs through the held spot while #1 moves away
        out += det.update(i / 10, [PlayerPos(1, "A", (-5, 0)), PlayerPos(5, "B", (0.5, 0))], held)
    assert out == [] and det.frame_label == (1, "dribble")


def test_interception_needs_the_opponent_right_on_the_ball():
    """An opponent who is merely the closest player (1.5 m) does not intercept; at 0.3 m they do."""
    start = [((0.4, 0), {1: ("A", (0, 0)), 5: ("B", (6, 0))})] * 3
    near_miss = [((x, 0), {1: ("A", (0, 0)), 5: ("B", (6, 0))}) for x in (2, 3.5, 4.5, 4.5, 4.5, 4.5)]  # 1.5 m away
    assert run(NearestLineDetector(), start + near_miss) == []
    won = [((5.7, 0), {1: ("A", (0, 0)), 5: ("B", (6, 0))})] * 3  # 0.3 m: on the ball
    assert run(NearestLineDetector(), start + near_miss + won) == [(EventKind.INTERCEPTION, 1, 5)]
    assert run(NearestLineDetector(NearestThresholds(intercept_m=3.0)), start + near_miss) == [
        (EventKind.INTERCEPTION, 1, 5)]  # the old rule: any line up to receive_m
