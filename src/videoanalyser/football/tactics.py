"""Team tactics from player positions: shape, lines (formation), back line, duels around the ball.

Everything is measured in pitch metres (camera pan removed, scaled by player height, see
geometry.py) and returned with pixel points of the current frame, so the page can draw it
on the video. All of it is about the players *in view*: a broadcast camera rarely shows a
whole team, so a formation of 7 visible players is a partial one and says so.

* Attack direction: per team, from which side of the other team it stands on average over
  ~10 s (a team's own goal is behind it). The camera is side-on, so "forward" is along the
  screen's x axis.
* Lines: outfield players sorted from own goal forward, split at gaps of ``line_gap_m`` or
  more (at most 4 lines): 4-4-2, 4-3-3, ... The first line is the back line; its deepest
  player is the last defender.
* Shape: convex hull of a team, its length (along the attack direction), width and area.
* Duel around the ball carrier: carrier + team-mates within ``duel_radius_m`` against the
  opponents within it: 1 v 1, 2 v 1 (overload), 1 v 2 (outnumbered). Four or more opponents
  within ``box_radius_m`` that surround the carrier (no gap wider than ``box_max_gap_deg``)
  make a box. Opponents running at the carrier faster than ``closing_mps`` are pressing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

from .types import Detection

Point = tuple[float, float]


@dataclass
class TacticsConfig:
    line_gap_m: float = 4.0  # a gap this long between players (along the attack direction) starts a new line
    max_lines: int = 4
    formation_min_players: int = 7  # fewer outfield players in view: lines only, no formation name
    keeper_gap_m: float = 12.0  # deepest player this far behind the next one = goalkeeper, not in the lines
    compact_length_m: float = 30.0  # shorter (and narrower than compact_width_m) = compact
    compact_width_m: float = 40.0
    stretched_length_m: float = 45.0
    duel_radius_m: float = 6.0  # who is in the duel around the ball carrier
    box_radius_m: float = 10.0  # opponents this close can box the carrier in
    box_min_players: int = 4
    box_max_gap_deg: float = 150.0  # they surround him when no angular gap between them is wider than this
    pressure_radius_m: float = 5.0
    closing_mps: float = 1.5  # running at the carrier at least this fast = pressing
    direction_tau_s: float = 10.0  # smoothing of each team's attack direction
    velocity_tau_s: float = 0.3
    label_confirm_frames: int = 2  # a new duel label must hold this many frames (no flicker)


def convex_hull(points: list[Point]) -> list[Point]:
    """Andrew's monotone chain; counter-clockwise, no repeated first point."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: list[Point]) -> float:
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2


def split_lines(forward: list[float], gap_m: float, max_lines: int) -> list[list[int]]:
    """Indices grouped into lines, from own goal forward, split at the largest gaps >= gap_m."""
    order = sorted(range(len(forward)), key=lambda i: forward[i])
    if not order:
        return []
    gaps = [(forward[order[k + 1]] - forward[order[k]], k) for k in range(len(order) - 1)]
    cuts = sorted(k for g, k in sorted(gaps, reverse=True)[: max_lines - 1] if g >= gap_m)
    lines, start = [], 0
    for k in cuts:
        lines.append(order[start:k + 1])
        start = k + 1
    lines.append(order[start:])
    return lines


def surrounded(center: Point, others: list[Point], max_gap_deg: float) -> bool:
    """True when no angular gap between the others, seen from center, is wider than max_gap_deg."""
    if len(others) < 2:
        return False
    angles = sorted(math.degrees(math.atan2(p[1] - center[1], p[0] - center[0])) % 360 for p in others)
    gaps = [b - a for a, b in pairwise(angles)] + [angles[0] + 360 - angles[-1]]
    return max(gaps) <= max_gap_deg


@dataclass
class _Player:
    id: int
    team: str
    ground: Point  # metres
    pixel: Point  # feet, frame pixels
    keeper: bool = False


@dataclass
class TacticsAnalyzer:
    cfg: TacticsConfig = field(default_factory=TacticsConfig)

    def __post_init__(self) -> None:
        self._side: dict[str, float] = {}  # team -> smoothed (own centroid x - other centroid x), metres
        self._prev: dict[int, tuple[float, Point]] = {}  # id -> (t, ground)
        self._vel: dict[int, Point] = {}
        self._possession: dict[str, float] = defaultdict(float)  # team -> seconds on the ball
        self._last_t: float | None = None
        self._label: tuple[str, str] | None = None  # shown duel (label, kind)
        self._pending: tuple[tuple[str, str] | None, int] = (None, 0)

    # -- helpers -------------------------------------------------------------------------------
    def attack_dir(self, team: str) -> int:
        """+1: the team attacks towards larger x; -1: towards smaller x; 0: not known yet."""
        side = self._side.get(team)
        if side is None or abs(side) < 1.0:
            return 0
        return -1 if side > 0 else 1  # standing on the right of the other team = own goal on the right

    def _update_motion(self, t: float, players: list[_Player]) -> None:
        dt = None if self._last_t is None else t - self._last_t
        for p in players:
            prev = self._prev.get(p.id)
            if prev is not None and 0 < t - prev[0] <= 1.0:
                pdt = t - prev[0]
                v = ((p.ground[0] - prev[1][0]) / pdt, (p.ground[1] - prev[1][1]) / pdt)
                a = min(1.0, pdt / self.cfg.velocity_tau_s)
                old = self._vel.get(p.id, v)
                self._vel[p.id] = (old[0] + a * (v[0] - old[0]), old[1] + a * (v[1] - old[1]))
            self._prev[p.id] = (t, p.ground)
        teams = sorted({p.team for p in players})
        if len(teams) == 2 and dt is not None and dt > 0:
            cx = {k: sum(p.ground[0] for p in players if p.team == k and not p.keeper)
                  / max(1, sum(1 for p in players if p.team == k and not p.keeper)) for k in teams}
            a = min(1.0, dt / self.cfg.direction_tau_s)
            for k, other in ((teams[0], teams[1]), (teams[1], teams[0])):
                d = cx[k] - cx[other]
                self._side[k] = d if k not in self._side else self._side[k] + a * (d - self._side[k])
        elif len(teams) == 2 and not self._side:  # first frame with both teams
            for k, other in ((teams[0], teams[1]), (teams[1], teams[0])):
                ck = [p.ground[0] for p in players if p.team == k]
                co = [p.ground[0] for p in players if p.team == other]
                self._side[k] = sum(ck) / len(ck) - sum(co) / len(co)

    def _team(self, team: str, players: list[_Player], px_per_m: float) -> dict:
        c = self.cfg
        mine = [p for p in players if p.team == team]
        direction = self.attack_dir(team)
        fwd = (lambda p: direction * p.ground[0]) if direction else (lambda p: p.ground[0])
        # Goalkeeper: far behind everyone else (only judged with enough players and a known direction).
        ordered = sorted(mine, key=fwd)
        if direction and len(ordered) >= 3 and fwd(ordered[1]) - fwd(ordered[0]) >= c.keeper_gap_m:
            ordered[0].keeper = True
        outfield = [p for p in ordered if not p.keeper]
        out: dict = {"in_view": len(outfield), "attack_dir": direction}
        if len(outfield) >= 3:
            hull = convex_hull([p.ground for p in outfield])
            by_ground = {p.ground: p.pixel for p in outfield}
            out["hull"] = [[round(v, 1) for v in by_ground[g]] for g in hull]
            length = max(fwd(p) for p in outfield) - min(fwd(p) for p in outfield)
            width = max(p.ground[1] for p in outfield) - min(p.ground[1] for p in outfield)
            out.update(length_m=round(length, 1), width_m=round(width, 1), area_m2=round(polygon_area(hull), 0))
            out["style"] = ("compact" if length <= c.compact_length_m and width <= c.compact_width_m
                            else "stretched" if length >= c.stretched_length_m else "balanced")
            # The label sits above the team's most central player.
            cx = sum(p.ground[0] for p in outfield) / len(outfield)
            mid = min(outfield, key=lambda p: abs(p.ground[0] - cx))
            out["anchor"] = [round(v, 1) for v in mid.pixel]
        if len(outfield) >= 2:  # without a known direction the lines are drawn but not named or ordered
            groups = split_lines([fwd(p) for p in outfield], c.line_gap_m, c.max_lines)
            lines = [sorted((outfield[i] for i in g), key=lambda p: p.ground[1]) for g in groups]
            out["lines"] = [[[round(v, 1) for v in p.pixel] for p in line] for line in lines]
            out["line_ids"] = [[p.id for p in line] for line in lines]
            if direction and len(outfield) >= c.formation_min_players and len(lines) >= 2:
                out["formation"] = "-".join(str(len(line)) for line in lines)
            if direction:
                deepest = min(lines[0], key=fwd)
                out["last_defender"] = [round(v, 1) for v in deepest.pixel]
        if any(p.keeper for p in mine):
            out["keeper"] = [round(v, 1) for v in next(p for p in mine if p.keeper).pixel]
        return out

    def _duel(self, carrier: _Player, players: list[_Player], px_per_m: float) -> dict:
        c = self.cfg
        cg = carrier.ground

        def dist(p):
            return math.dist(p.ground, cg)

        mates = [p for p in players if p.team == carrier.team and p.id != carrier.id and dist(p) <= c.duel_radius_m]
        opps = [p for p in players if p.team != carrier.team and dist(p) <= c.box_radius_m]
        near_opps = [p for p in opps if dist(p) <= c.duel_radius_m]
        closing = []
        for p in opps:
            v = self._vel.get(p.id)
            d = dist(p)
            if v is not None and d > 0.1:
                toward = (v[0] * (cg[0] - p.ground[0]) + v[1] * (cg[1] - p.ground[1])) / d
                if toward >= c.closing_mps:
                    closing.append(p.id)
        boxed = len(opps) >= c.box_min_players and surrounded(cg, [p.ground for p in opps], c.box_max_gap_deg)
        att, dfn = 1 + len(mates), len(near_opps)
        if boxed:
            label, kind = f"Boxed in by {len(opps)}", "boxed"
        elif dfn == 0:
            label, kind = "Free", "free"
        else:
            label = f"{att} v {dfn}"
            kind = "overload" if att > dfn else "outnumbered" if dfn > att else "even"
        box = None
        if boxed:
            ring = sorted(opps, key=lambda p: math.atan2(p.ground[1] - cg[1], p.ground[0] - cg[0]))
            box = [[round(v, 1) for v in p.pixel] for p in ring]
        return {
            "carrier": carrier.id,
            "team": carrier.team,
            "at": [round(v, 1) for v in carrier.pixel],
            "radius_px": round(c.duel_radius_m * px_per_m, 1),
            "box_radius_px": round(c.box_radius_m * px_per_m, 1),
            "mates": [[p.id, round(p.pixel[0], 1), round(p.pixel[1], 1)] for p in mates],
            "opponents": [[p.id, round(p.pixel[0], 1), round(p.pixel[1], 1), p.id in closing] for p in near_opps],
            "box": box,
            "pressure": sum(1 for p in opps if dist(p) <= c.pressure_radius_m),
            "pressing": len(closing),
            "raw_label": label,
            "raw_kind": kind,
        }

    def _stable(self, label: tuple[str, str] | None) -> tuple[str, str] | None:
        """A new (label, kind) must repeat label_confirm_frames times before it replaces the shown one."""
        if label == self._label:
            self._pending = (None, 0)
            return self._label
        cand, n = self._pending
        n = n + 1 if cand == label else 1
        self._pending = (label, n)
        if n >= self.cfg.label_confirm_frames or self._label is None:
            self._label, self._pending = label, (None, 0)
        return self._label

    # -- main ------------------------------------------------------------------------------------
    def update(self, t: float, labelled: list[tuple[Detection, str | None]], to_ground, px_per_m: float | None,
               carrier_id: int | None) -> dict:
        """One frame -> {"teams": {team: {...}}, "duel": {...} | None, "possession": {team: share}}."""
        players = [
            _Player(d.track_id, team, to_ground(d.foot), d.foot)
            for d, team in labelled if team is not None and d.track_id is not None
        ]
        if self._last_t is not None and carrier_id is not None and t > self._last_t:
            team = next((p.team for p in players if p.id == carrier_id), None)
            if team is not None:
                self._possession[team] += min(t - self._last_t, 1.0)
        self._update_motion(t, players)
        self._last_t = t
        scale = px_per_m or 1.0
        teams = {k: self._team(k, players, scale) for k in sorted({p.team for p in players})}
        carrier = next((p for p in players if p.id == carrier_id), None)
        duel = self._duel(carrier, players, scale) if carrier is not None else None
        shown = self._stable((duel["raw_label"], duel["raw_kind"]) if duel else None)
        if duel is not None:
            duel["label"], duel["kind"] = shown if shown is not None else (duel["raw_label"], duel["raw_kind"])
        total = sum(self._possession.values())
        possession = {k: round(v / total, 3) for k, v in self._possession.items()} if total > 0 else {}
        return {"teams": teams, "duel": duel, "possession": possession}
