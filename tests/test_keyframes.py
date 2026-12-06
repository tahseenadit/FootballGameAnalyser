from PIL import Image

from videoanalyser.football.keyframes import KeyframeFiller, merge_ball
from videoanalyser.football.types import Detection
from videoanalyser.frames import Frame

IMG = Image.new("RGB", (8, 8))


def fr(i, t):
    return Frame(i, t, IMG)


def player(tid, x):
    return Detection("player", (x, 100, x + 20, 160), 0.9, tid)


def ball(x, y, conf=0.7):
    return Detection("ball", (x - 3, y - 3, x + 3, y + 3), conf)


def centre(d):
    return ((d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2)


def test_between_frames_wait_for_the_next_keyframe_and_are_interpolated():
    k = KeyframeFiller()
    assert [f.index for f, _ in k.add_key(fr(0, 0.0), [player(1, 0), player(2, 300), ball(100, 200)])] == [0]
    assert k.add_between(fr(1, 0.05)) == [] and k.add_between(fr(2, 0.10)) == []
    out = k.add_key(fr(3, 0.15), [player(1, 30), player(3, 500), ball(160, 200)])
    assert [f.index for f, _ in out] == [1, 2, 3]
    one = out[0][1]
    p1 = next(d for d in one if d.track_id == 1)
    assert abs(p1.bbox[0] - 10) < 1e-6  # a third of the way from 0 to 30
    assert {d.track_id for d in one if d.is_player} == {1, 2}  # 2 only in A: kept on A's half
    assert {d.track_id for d in out[1][1] if d.is_player} == {1, 3}  # 3 only in B: on B's half
    b = [d for d in one if d.cls == "ball"]
    assert len(b) == 1 and abs(centre(b[0])[0] - 120) < 1e-6


def test_impossible_ball_jump_is_not_interpolated():
    k = KeyframeFiller()
    k.add_key(fr(0, 0.0), [player(1, 0), ball(100, 200)])
    k.add_between(fr(1, 0.05))
    out = k.add_key(fr(2, 0.1), [player(1, 0), ball(1000, 200)])  # 900 px, players are 60 px tall
    assert not [d for d in out[0][1] if d.cls == "ball"]


def test_fill_ball_near_the_path_is_used_far_one_is_not():
    k = KeyframeFiller(players_from_fill=True)
    k.add_key(fr(0, 0.0), [player(1, 0), ball(100, 200)])
    k.add_between(fr(1, 0.05), [player(7, 50), ball(133, 205, 0.1), ball(400, 50, 0.3)])
    out = k.add_key(fr(2, 0.1), [player(1, 0), ball(160, 200)])
    dets = out[0][1]
    assert [d.track_id for d in dets if d.is_player] == [7]  # players from the fill detector
    b = [d for d in dets if d.cls == "ball"]
    assert len(b) == 1 and centre(b[0]) == (133, 205)  # real position, not the straight line


def test_keyframe_detector_wins_on_the_ball():
    fast = [player(7, 50), ball(400, 50, 0.3)]
    assert [centre(d) for d in merge_ball(fast, [player(1, 0), ball(100, 200)]) if d.cls == "ball"] == [(100, 200)]
    assert [centre(d) for d in merge_ball(fast, [player(1, 0)]) if d.cls == "ball"] == [(400, 50)]
