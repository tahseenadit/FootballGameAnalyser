"""SkillCorner open data (broadcast tracking, MIT licence) -> training samples for the context model.

https://github.com/SkillCorner/opendata: 20 A-League matches, 10 frames per second, positions in
metres, whether each player was on screen, who has the ball, passes with outcome and intended
receiver, phases of play and defensive formations.

Samples look like what the live app has, not like what the data offers: only players and balls
seen on screen, no pitch coordinates (every frame is centred on the players in view by the model),
speeds from past positions only, and everything turned the way a camera beside the halfway line
sees it: the app measures along and across the camera's line of sight, not along the touchline, so
a back line near a penalty area comes out slanted.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .model import FORMATIONS, FUTURE, NOW, OFFSETS, PAST, PHASES

FPS = 10
SLOTS = 24  # players per sample
SKILL_PRIOR, SKILL_WEIGHT = 0.84, 8.0  # average pass completion, worth this many passes


def skill_features(completed, attempted):
    """Pass accuracy in this match so far, pulled to the average while there are few passes."""
    rate = (completed + SKILL_PRIOR * SKILL_WEIGHT) / (attempted + SKILL_WEIGHT)
    return np.stack([(rate - SKILL_PRIOR) * 5, np.log1p(attempted) / 3], -1)


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def prepare_match(match_dir: Path, tracking: Path, out: Path) -> None:
    """One match -> compact arrays (npz)."""
    mid = match_dir.name
    info = json.loads((match_dir / f"{mid}_match.json").read_text())
    ids = [p["id"] for p in info["players"]]
    index = {p: i for i, p in enumerate(ids)}
    home = info["home_team"]["id"]
    team = np.array([0 if p["team_id"] == home else 1 for p in info["players"]], np.int8)
    keeper = np.array([p["player_role"]["acronym"] == "GK" for p in info["players"]])
    lines = tracking.read_text().splitlines()
    F, P = json.loads(lines[-1])["frame"] + 1, len(ids)
    xy, det = np.full((F, P, 2), np.nan, np.float32), np.zeros((F, P), bool)
    ball, ball_ok = np.zeros((F, 2), np.float32), np.zeros(F, bool)
    holder, group, period = np.full(F, -1, np.int16), np.full(F, -1, np.int8), np.zeros(F, np.int8)
    for line in lines:
        j = json.loads(line)
        f = j["frame"]
        period[f] = j["period"] or 0
        for p in j["player_data"]:
            i = index.get(p["player_id"])
            if i is not None:
                xy[f, i], det[f, i] = (p["x"], p["y"]), p["is_detected"]
        b = j["ball_data"]
        if b["x"] is not None:
            ball[f], ball_ok[f] = (b["x"], b["y"]), bool(b["is_detected"])
        g = j["possession"]["group"]
        group[f] = -1 if g is None else int(g != "home team")
        if j["possession"]["player_id"] in index:
            holder[f] = index[j["possession"]["player_id"]]
    phase, formation, form_team = (np.full(F, -1, np.int8) for _ in range(3))
    for r in _rows(match_dir / f"{mid}_phases_of_play.csv"):
        name = r["team_in_possession_phase_type"]
        if name in PHASES:
            phase[int(r["frame_start"]):int(r["frame_end"]) + 1] = PHASES.index(name)
    poss = [r for r in _rows(match_dir / f"{mid}_dynamic_events.csv") if r["event_type"] == "player_possession"]
    poss.sort(key=lambda r: int(r["frame_start"]))
    direction = np.zeros((3, 2), np.int8)  # [period, team]
    passes = []
    for r, nxt in zip(poss, poss[1:] + [None]):
        t = int(int(r["team_id"]) != home)
        direction[int(r["period"]), t] = 1 if r["attacking_side"] == "left_to_right" else -1
        a, b = int(r["frame_start"]), int(r["frame_end"])
        if r["defensive_structure"] in FORMATIONS:
            formation[a:b + 1], form_team[a:b + 1] = FORMATIONS.index(r["defensive_structure"]), 1 - t
        if r["end_type"] != "pass" or not r["player_targeted_id"]:
            continue
        i, k = index.get(int(r["player_id"])), index.get(int(float(r["player_targeted_id"])))
        if i is None or k is None:
            continue
        if r["pass_outcome"] == "successful":
            outcome = 0
        elif (nxt is not None and nxt["team_id"] != r["team_id"] and nxt["start_type"] in ("pass_interception", "recovery")
              and not r["game_interruption_after"]):
            outcome = 1
        else:
            outcome = 2
        xp = float(r["player_targeted_xpass_completion"] or "nan")
        passes.append((a, b, i, k, outcome, xp))
    direction[:, 0] = np.where(direction[:, 0] == 0, -direction[:, 1], direction[:, 0])
    direction[:, 1] = np.where(direction[:, 1] == 0, -direction[:, 0], direction[:, 1])
    # Pass accuracy before each pass: completed / attempted so far in this match.
    done, tried = np.zeros(P), np.zeros(P)
    before = []
    for _, _, i, _, o, _ in passes:
        before.append(np.stack([done, tried], -1).copy())
        tried[i] += 1
        done[i] += o == 0
    before.append(np.stack([done, tried], -1))
    np.savez(out, xy=xy, det=det, ball=ball, ball_ok=ball_ok, holder=holder, group=group, period=period, team=team,
             keeper=keeper, phase=phase, formation=formation, form_team=form_team, direction=direction,
             passes=np.array(passes, np.float64), skill=np.array(before, np.float32))


class Match:
    def __init__(self, path: Path) -> None:
        z = np.load(path)
        for k in z.files:
            setattr(self, k, z[k])
        self.name = Path(path).stem
        F = len(self.xy)
        self.vel, self.vel_ok = np.zeros_like(self.xy), np.zeros((F, len(self.team)), bool)
        self.vel[5:] = (self.xy[5:] - self.xy[:-5]) / 0.5
        self.vel_ok[5:] = self.det[5:] & self.det[:-5]
        self.vel[~self.vel_ok] = 0
        self.vel = self.vel.clip(-12, 12)
        self.ball_vel = np.zeros_like(self.ball)
        ok = self.ball_ok[3:] & self.ball_ok[:-3]
        self.ball_vel[3:][ok] = ((self.ball[3:] - self.ball[:-3]) / 0.3)[ok].clip(-35, 35)
        # True length and width of each team's ten outfield players, also those off screen.
        self.shape = np.full((F, 2, 2), np.nan, np.float32)
        for k in (0, 1):
            pts = self.xy[:, (self.team == k) & ~self.keeper]
            full = (~np.isnan(pts[..., 0])).sum(1) >= 9
            if full.any():
                self.shape[full, k] = np.nanmax(pts[full], 1) - np.nanmin(pts[full], 1)
        self.pass_ends = self.passes[:, 1]

    def pass_anchors(self, k: int = 2) -> list[tuple[int, int]]:
        """(frame, pass number) ``k`` frames before each pass whose passer and target are on screen."""
        out = []
        for n, (a, b, i, r, _, _) in enumerate(self.passes):
            f = int(max(a, b - k))
            if self.det[f, int(i)] and self.det[f, int(r)]:
                out.append((f, n))
        return out

    def context_anchors(self, step: int) -> list[tuple[int, int]]:
        good = np.flatnonzero((self.phase >= 0) & (self.det.sum(1) >= 6))
        return [(int(f), -1) for f in good[::step]]


def camera_turn(m: Match, idx: np.ndarray, det: np.ndarray, x0: float, distance: float) -> np.ndarray:
    """[T,2,2]: per frame, the rotation from pitch axes to the axes of a camera at (x0, -distance) that looks at the play."""
    n = det.sum(1).clip(1)
    look = np.where(det[..., None], np.nan_to_num(m.xy[idx]), 0).sum(1) / n[:, None]
    a = np.arctan2(look[:, 0] - x0, look[:, 1] + distance)
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2).astype(np.float32)  # row vector @ matrix


CAMERA = (0.0, 62.0)  # on the halfway line, 28 m behind the touchline: used for every reported number


def sample(m: Match, f: int, pass_no: int, rng: np.random.Generator | None = None, hide_ball: bool = False,
           future: bool = True, skill: bool = True, camera: tuple[float, float] | None = CAMERA) -> dict:
    """One training sample; with ``rng`` it is distorted the way the app's measurements are."""
    T, F = len(OFFSETS), len(m.xy)
    dt = np.array(OFFSETS, np.float32)
    if rng is not None:  # the app's frames never sit exactly on the grid
        dt = dt + np.where(dt == 0, 0, rng.integers(-1, 2, T) / 10).astype(np.float32)
    idx = f + np.rint(dt * FPS).astype(int)
    frame_ok = (idx >= 0) & (idx < F)
    idx = idx.clip(0, F - 1)
    frame_ok &= m.period[idx] == m.period[f]
    if not future:
        frame_ok &= dt <= 0
    elif rng is not None and rng.random() < 0.35:  # live view: few or no later frames
        frame_ok &= dt <= rng.choice([0.0, *FUTURE])
    if rng is not None and rng.random() < 0.2:  # sharing has only just started
        frame_ok &= dt >= rng.choice([*PAST, 0.0])
    det = m.det[idx] & frame_ok[:, None]
    frame_ok &= det.any(1)
    now = np.flatnonzero(m.det[f])
    rest = [i for i in np.argsort(-det.sum(0)) if det[:, i].any() and i not in now]
    who = np.array([*now, *rest][:SLOTS], int)
    n = len(who)
    s = {k: np.zeros((T, SLOTS, *e), t) for k, e, t in (("xy", (2,), np.float32), ("vel", (2,), np.float32),
         ("vel_ok", (), bool), ("ok", (), bool), ("team", (), np.int64), ("direction", (), np.float32), ("skill", (2,), np.float32))}
    s["ok"][:, :n] = det[:, who]
    s["xy"][:, :n] = np.nan_to_num(m.xy[idx][:, who])
    s["vel"][:, :n], s["vel_ok"][:, :n] = np.nan_to_num(m.vel[idx][:, who]), m.vel_ok[idx][:, who]
    team = m.team[who].astype(np.int64)
    s["team"][:, :n] = team
    s["direction"][:, :n] = m.direction[m.period[f]][team]
    known = pass_no if pass_no >= 0 else int(np.searchsorted(m.pass_ends, f))
    if skill:
        s["skill"][:, :n] = skill_features(m.skill[known][who, 0], m.skill[known][who, 1])
    s["ball"], s["ball_vel"] = m.ball[idx].copy(), m.ball_vel[idx].copy()
    s["ball_ok"] = m.ball_ok[idx] & frame_ok
    s["dt"], s["frame_ok"] = dt, frame_ok
    if rng is not None:
        camera = (rng.normal(0, 8), rng.uniform(45, 85)) if rng.random() < 0.9 else None
    turn = np.tile(np.eye(2, dtype=np.float32), (T, 1, 1)) if camera is None else camera_turn(m, idx, det, *camera)
    s["xy"], s["vel"] = s["xy"] @ turn, s["vel"] @ turn
    s["ball"], s["ball_vel"] = ((s[k][:, None] @ turn)[:, 0] for k in ("ball", "ball_vel"))
    # Answers
    slot = np.full(len(m.team) + 1, -100)
    slot[who] = np.arange(n)
    h = m.holder[idx]
    y_h = np.where(h >= 0, slot[h], np.where(m.group[idx] >= 0, SLOTS, -100))
    s["y_holder"] = np.where(frame_ok & ((h < 0) | det[np.arange(T), h.clip(0)]), y_h, -100)
    s["y_ball"], s["y_ball_ok"] = s["ball"].copy(), s["ball_ok"].copy()
    s["y_shape"] = m.shape[idx].copy()
    s["y_attacking"] = int(m.group[f]) if m.group[f] >= 0 else -100
    s["y_phase"] = int(m.phase[f]) if m.phase[f] >= 0 else -100
    form = [-100, -100]
    if m.formation[f] >= 0:
        form[m.form_team[f]] = int(m.formation[f])
    s["passer"], s["y_target"], s["y_outcome"], s["xpass"] = 0, -100, -100, np.nan
    if pass_no >= 0:
        _, _, i, r, o, xp = m.passes[pass_no]
        s["passer"], s["y_target"], s["y_outcome"], s["xpass"] = slot[int(i)], slot[int(r)], int(o), xp
    if hide_ball:
        s["ball_ok"][:] = False
    if rng is not None:
        ok, xy, vel, ball = s["ok"], s["xy"], s["vel"], s["ball"]
        for axis, spread in ((0, 0.12), (1, 0.25)):  # wrong scale, worst in depth; mirror images
            g = float(np.exp(rng.normal(0, spread)))
            flip = -1.0 if rng.random() < 0.5 else 1.0
            for a in (xy, vel, ball, s["ball_vel"], s["y_ball"]):
                a[..., axis] *= g * flip
            s["y_shape"][..., axis] *= g
            if axis == 0:
                s["direction"] *= flip
        xy += rng.normal(0, 0.25, xy.shape).astype(np.float32)
        if rng.random() < 0.3:  # attack direction not learned yet
            s["direction"][:] = 0
        if rng.random() < 0.3:
            s["skill"][:] = 0
        keep = {s["passer"], s["y_target"]} if pass_no >= 0 else set()
        for j in range(n):
            u = rng.random()
            if u < 0.12:  # the tracker gave this player a new number a moment ago
                ok[:rng.integers(1, NOW + 1), j] = False
            elif u < 0.17 and j not in keep:  # no team yet: the app leaves the player out
                ok[:, j] = False
        ok &= (rng.random(ok.shape) > 0.03) | (np.arange(T)[:, None] == NOW)
        s["ball_ok"] &= rng.random(T) > (1.0 if rng.random() < 0.2 else 0.15)
        s["frame_ok"] &= ok.any(1) & ((rng.random(T) > 0.1) | (np.arange(T) == NOW))
        ok &= s["frame_ok"][:, None]
        s["ball_ok"] &= s["frame_ok"]
        s["y_holder"][~s["frame_ok"]] = -100
        lost = np.array([(s["y_holder"][t] >= 0) and s["y_holder"][t] < SLOTS and not ok[t, s["y_holder"][t]] for t in range(T)])
        s["y_holder"][lost] = -100
        if rng.random() < 0.5:  # team A / B are just names
            s["team"] = 1 - s["team"]
            s["y_shape"] = s["y_shape"][:, ::-1].copy()
            form = form[::-1]
            if s["y_attacking"] >= 0:
                s["y_attacking"] = 1 - s["y_attacking"]
    s["y_formation"] = np.array(form)
    return s


def collate(samples: list[dict]) -> dict:
    import torch

    return {k: torch.as_tensor(np.stack([s[k] for s in samples])) for k in samples[0]}
