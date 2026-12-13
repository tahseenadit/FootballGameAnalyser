"""Assign players to teams by jersey colour (k-means).

Torso pixels are taken from each player box, grass-green pixels are removed, and
the median colour is the player's jersey colour. After ``warmup`` samples three
clusters are fitted; the two largest are the teams. Colours in the small third
cluster or far from both teams (referees, often goalkeepers) get ``None``. Per track, the team is a running majority vote, so a
single bad crop does not flip a player.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque

import numpy as np
from PIL import Image

from .types import Detection


def jersey_color(image: Image.Image, det: Detection) -> np.ndarray | None:
    x1, y1, x2, y2 = det.bbox
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 8:
        return None
    # Torso: 15-50% of height, middle 60% of width (avoids shorts, arms, background).
    box = (int(x1 + 0.2 * w), int(y1 + 0.15 * h), int(x2 - 0.2 * w), int(y1 + 0.5 * h))
    crop = np.asarray(image.crop(box).convert("RGB"), dtype=np.float32).reshape(-1, 3)
    if crop.size == 0:
        return None
    hsv = np.asarray(image.crop(box).convert("HSV"), dtype=np.float32).reshape(-1, 3)
    hue_deg = hsv[:, 0] * 360 / 255
    grass = (hue_deg > 70) & (hue_deg < 170) & (hsv[:, 1] > 60) & (hsv[:, 2] > 40)
    keep = crop[~grass]
    if len(keep) < 0.2 * len(crop):
        keep = crop
    return np.median(keep, axis=0)


def kmeans(x: np.ndarray, k: int = 2, iters: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):  # k-means++ init
        d = np.min([((x - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
    c = np.array(centers)
    for _ in range(iters):
        labels = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([x[labels == i].mean(0) if (labels == i).any() else c[i] for i in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c, labels


class TeamClassifier:
    def __init__(self, warmup: int = 60, outlier_factor: float = 3.0, team_names: tuple[str, str] = ("A", "B"),
                 sure_votes: int = 3, sure_share: float = 0.75, refit_every: int | None = None, recent: int = 600,
                 bad_share: float = 0.5):
        self.sure_votes, self.sure_share = sure_votes, sure_share
        # Kits are learned from the first frames, which can be a bad sample (a replay, a close-up,
        # the share starting on another scene). So colours keep being collected and the teams are
        # refitted when more than ``bad_share`` of the players stop matching either team. Teams that
        # work are left alone: moving the colours shifts borderline players between teams, which
        # splits their votes and delays the labels. ``refit_every`` (frames) adds periodic refits.
        self.refit_every, self.bad_share = refit_every, bad_share
        self._recent: deque = deque(maxlen=recent)
        self._unmatched: deque = deque(maxlen=30)  # per frame: share of players matching no team
        self._since_fit = 0
        self.refits = 0
        self.warmup = warmup
        self.outlier_factor = outlier_factor
        self.team_names = team_names
        self.centers: np.ndarray | None = None
        self.max_dist: float = float("inf")
        self.other_center: np.ndarray | None = None
        self._samples: list[np.ndarray] = []
        self._votes: dict[int, Counter] = defaultdict(Counter)
        # Where each track was last seen (frame number, feet, box height): a new track that appears
        # where a known one just vanished is the same player after a tracker re-numbering, which
        # happens most when players overlap, i.e. in exactly the duels where colours can't be read.
        self._last: dict[int, tuple[int, tuple[float, float], float]] = {}
        self._frame = 0
        self.inherit_frames = 15

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    def fit(self, colors: np.ndarray) -> None:
        """Fit 3 clusters: the two biggest are the teams, the smallest is referees/keepers.

        If the third cluster sits close to a team (no referee in the samples, so
        k-means split a team), it is merged into that team instead.
        """
        x = np.asarray(colors, dtype=np.float32)
        centers, labels = kmeans(x, 3)
        order = np.argsort([-(labels == i).sum() for i in range(3)])
        a, b, other = order
        sep = float(np.linalg.norm(centers[a] - centers[b]))
        d_other = np.linalg.norm(centers[[a, b]] - centers[other], axis=1)
        if d_other.min() < 0.35 * sep:
            labels = np.where(labels == other, (a, b)[int(d_other.argmin())], labels)
            other_center = None
        else:
            other_center = centers[other]
        team_centers = np.array([x[labels == a].mean(0), x[labels == b].mean(0)])
        team_pts = np.concatenate([x[labels == a] - team_centers[0], x[labels == b] - team_centers[1]])
        spread = float(np.percentile(np.linalg.norm(team_pts, axis=1), 90)) if len(team_pts) else 0.0
        self.max_dist = min(max(spread * self.outlier_factor, 25.0), 0.5 * sep) if sep > 0 else 25.0
        # Stable naming: team A is the darker kit.
        if team_centers[0].sum() > team_centers[1].sum():
            team_centers = team_centers[::-1].copy()
        self.centers = team_centers
        self.other_center = other_center

    def predict_color(self, color: np.ndarray) -> str | None:
        if self.centers is None:
            return None
        d = np.linalg.norm(self.centers - color, axis=1)
        i = int(d.argmin())
        if self.other_center is not None and np.linalg.norm(self.other_center - color) < d[i]:
            return None
        return self.team_names[i] if d[i] <= self.max_dist else None

    def assign(self, image: Image.Image, players: list[Detection]) -> dict[int, str | None]:
        """Return team per detection index (and update per-track votes)."""
        out: dict[int, str | None] = {}
        colors = {i: jersey_color(image, d) for i, d in enumerate(players)}
        self._recent.extend(c for c in colors.values() if c is not None)
        if not self.fitted:
            self._samples.extend(c for c in colors.values() if c is not None)
            if len(self._samples) >= self.warmup:
                self.fit(np.array(self._samples))
                self._samples.clear()
            else:
                return {i: None for i in colors}
        raw = {i: (self.predict_color(c) if c is not None else None) for i, c in colors.items()}
        seen = [raw[i] for i, c in colors.items() if c is not None]
        if seen:
            self._unmatched.append(sum(t is None for t in seen) / len(seen))
        self._maybe_refit()
        if self._since_fit == 0:  # just refitted: judge this frame with the new colours
            raw = {i: (self.predict_color(c) if c is not None else None) for i, c in colors.items()}
        self._frame += 1
        current = {d.track_id for d in players if d.track_id is not None}
        for d in players:
            if d.track_id is not None and d.track_id not in self._votes:
                self._inherit(d, current)
        for i, d in enumerate(players):
            team = raw[i]
            if d.track_id is not None:
                votes = self._votes[d.track_id]
                if not _overlapped(d, players):  # a crop that shows two players mixes two kits: no vote
                    votes[team] += 1
                # A known team beats "no team" votes from occluded or cut-off crops.
                known = [(n, k) for k, n in votes.items() if k is not None]
                team = max(known)[1] if known and max(known)[0] >= votes[None] * 0.25 else None
                if team is None and not _overlapped(d, players):
                    team = raw[i]  # no votes yet: this frame's colour, if the crop shows one player
                self._last[d.track_id] = (self._frame, d.foot, d.height)
            out[i] = team
        if len(self._last) > 500:
            self._last = {k: v for k, v in self._last.items() if self._frame - v[0] <= self.inherit_frames}
        return out

    def _inherit(self, d: Detection, current: set[int]) -> None:
        """Copy the votes of a known track that vanished right where this new one appeared."""
        best, best_dist = None, 0.6 * d.height
        for tid, (frame, foot, _) in self._last.items():
            if tid in current or self._frame - frame > self.inherit_frames or not self._votes.get(tid):
                continue
            dist = float(np.hypot(foot[0] - d.foot[0], foot[1] - d.foot[1]))
            if dist < best_dist:
                best, best_dist = tid, dist
        if best is not None:
            self._votes[d.track_id] = Counter(self._votes[best])

    def _maybe_refit(self) -> None:
        self._since_fit += 1
        bad = (len(self._unmatched) == self._unmatched.maxlen and self._since_fit >= 30
               and float(np.mean(self._unmatched)) > self.bad_share)
        periodic = self.refit_every is not None and self._since_fit >= self.refit_every
        if (bad or periodic) and len(self._recent) >= self.warmup:
            self.fit(np.array(self._recent))
            self.refits += 1
            self._since_fit = 0
            if bad:  # the old colours were wrong: so were the votes made with them
                self._votes.clear()
                self._unmatched.clear()

    def sure(self, track_id: int | None) -> bool:
        """True when this track has enough agreeing colour votes to trust its team."""
        if track_id is None:
            return False
        known = [n for k, n in self._votes.get(track_id, {}).items() if k is not None]
        return bool(known) and max(known) >= self.sure_votes and max(known) >= self.sure_share * sum(known)

    def team_color(self, team: str | None) -> tuple[int, int, int]:
        if team is None or self.centers is None:
            return (255, 255, 0)
        return tuple(int(v) for v in self.centers[self.team_names.index(team)])


def _overlapped(d: Detection, players: list[Detection], limit: float = 0.25) -> bool:
    """Another player's box covers more than ``limit`` of this player's torso area."""
    x1, y1, x2, y2 = d.bbox
    w = x2 - x1
    tx1, ty1, tx2, ty2 = x1 + 0.2 * w, y1 + 0.15 * (y2 - y1), x2 - 0.2 * w, y1 + 0.5 * (y2 - y1)
    area = max(1e-6, (tx2 - tx1) * (ty2 - ty1))
    for o in players:
        if o is d:
            continue
        ix = min(tx2, o.bbox[2]) - max(tx1, o.bbox[0])
        iy = min(ty2, o.bbox[3]) - max(ty1, o.bbox[1])
        if ix > 0 and iy > 0 and ix * iy > limit * area:
            return True
    return False
