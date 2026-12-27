"""Lines - the shape of a hull, from a table of offsets.

A shipwright did not carve a hull and measure it; the half-breadths were written in a table,
station by station and height by height, and the planks followed. This does the same.

    lines = Lines(stations, heights, offsets, half_beam=4.06, stem=..., post=...)
    lines.point(s, z, side=1)            # on the outside of the frames
    lines.half(s, z), lines.normal(s, z)

``s`` is a place along the ship measured at her longest: a station. Lower down the ends are
drawn in to the raking stem and sternpost, smoothly, so that a station near either end
leans with it and one amidships (where the gun ports are) stands upright.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smooth(x, y, at):
    """Through every (x, y) without overshooting: Fritsch-Carlson's monotone cubic. ``y`` may have
    more columns; ``at`` outside the table holds its end."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    at = np.clip(np.asarray(at, float), x[0], x[-1])
    wide = (-1,) + (1,) * (y.ndim - 1)
    h = np.diff(x).reshape(wide)
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    a, b = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = (a + b) / (a / d[:-1] + b / d[1:])
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, inner, 0.0)
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    span = x[k + 1] - x[k]
    t = (at - x[k]) / span
    if y.ndim > 1:
        t, span = t[..., None], span[..., None]
    return (y[k] * (1 + 2 * t) * (1 - t) ** 2 + m[k] * span * t * (1 - t) ** 2 + y[k + 1] * t * t * (3 - 2 * t) + m[k + 1] * span * t * t * (t - 1))


@dataclass
class Lines:
    """``offsets`` is one row a height and one column a station, in shares of ``half_beam``.
    ``stem`` and ``post`` are the ends in profile, (height, y) going up. ``grip`` is how far in
    from each end the rake reaches, metres."""

    stations: np.ndarray
    heights: np.ndarray
    offsets: np.ndarray
    half_beam: float
    stem: tuple[tuple[float, float], ...]
    post: tuple[tuple[float, float], ...]
    grip: float

    def __post_init__(self):
        self.stations, self.heights, self.offsets = (np.asarray(v, float) for v in (self.stations, self.heights, self.offsets))
        if self.offsets.shape != (len(self.heights), len(self.stations)):
            raise ValueError(f"the table is {self.offsets.shape}, for {len(self.heights)} heights and {len(self.stations)} stations")
        self._stem, self._post = np.asarray(self.stem, float), np.asarray(self.post, float)

    @property
    def fore(self) -> float:
        return float(self.stations[-1])

    @property
    def aft(self) -> float:
        return float(self.stations[0])

    def half(self, s: float, z: float) -> float:
        """Half-breadth at a station and a height."""
        column = smooth(self.stations, self.offsets.T, s)
        return float(smooth(self.heights, column, z)) * self.half_beam

    def y(self, s: float, z: float) -> float:
        """Where along the ship a station is at this height."""
        out = float(s)
        for end, line, sign in ((self.fore, self._stem, 1), (self.aft, self._post, -1)):
            t = np.clip((sign * (s - end) + self.grip) / self.grip, 0, 1)
            out += (float(smooth(line[:, 0], line[:, 1], z)) - end) * t * t
        return out

    def station(self, y: float, z: float) -> float:
        """The station that is at ``y`` at this height."""
        lo, hi = self.aft, self.fore
        for _ in range(48):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.y(mid, z) < y else (lo, mid)
        return (lo + hi) / 2

    def point(self, s: float, z: float, side: int = 1) -> np.ndarray:
        return np.array([side * self.half(s, z), self.y(s, z), z])

    def normal(self, s: float, z: float, side: int = 1) -> np.ndarray:
        """Straight out of the planking."""
        e = 0.02
        along = self.point(min(s + e, self.fore), z) - self.point(max(s - e, self.aft), z)
        up = self.point(s, min(z + e, self.heights[-1])) - self.point(s, max(z - e, self.heights[0]))
        n = np.cross(along, up)
        return n / max(np.linalg.norm(n), 1e-12) * (side, 1, 1)

    def level_normal(self, s: float, z: float, side: int = 1) -> np.ndarray:
        """Out of the planking, kept level: the way a wall is thick."""
        n = self.normal(s, z, side) * (1, 1, 0)
        return n / max(np.linalg.norm(n), 1e-12)

    def displacement(self, waterline: float = 0.0, steps: int = 60) -> float:
        """Cubic metres under water, by Simpson's eye: what she weighs in tonnes, near enough."""
        z = np.linspace(self.heights[0], waterline, steps)
        s = np.linspace(self.aft, self.fore, steps)
        area = []
        for h in z:
            y, b = np.array([self.y(a, h) for a in s]), np.array([self.half(a, h) for a in s])
            area.append(2 * float(np.sum((b[1:] + b[:-1]) / 2 * np.diff(y))))
        return float(np.sum((np.array(area[1:]) + np.array(area[:-1])) / 2 * np.diff(z)))
