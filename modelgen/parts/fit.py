"""Fit - what a part is told about the head it goes on and the company it keeps.

Parts never look at each other's vertices. They meet at rings everybody agrees on, and the one
that matters most is the **hat line** (:meth:`Fit.line`): every hat's rim sits on it, and hair worn
under a hat starts from just inside it. That is why any hat goes with any hair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from modelgen.form import Form
from modelgen.head import Head
from modelgen.skin import hold


@dataclass(frozen=True)
class Wears:
    """What somebody has on: one name from each shelf of :data:`modelgen.parts.SHELF`, the head first."""

    hat: str = "watch"
    haircut: str = "short"
    beard: str = "full"
    brows: str = "plain"
    glasses: str = "none"
    top: str = "gansey"
    over: str = "none"
    bottom: str = "trousers"
    shoes: str = "seaboots"


@dataclass(frozen=True)
class Fit:
    form: Form
    head: Head
    detail: int                # 0, or 1 for every second ring and place
    wears: Wears

    @property
    def step(self) -> int:
        return 1 + self.detail

    @property
    def hatted(self) -> bool:
        return self.wears.hat != "none"

    def z(self, name: str) -> float:
        """The height of a feature (:meth:`modelgen.head.Head.spot`), and of two only parts ask for."""
        if name == "ear_top":
            return self.head.spot("ear")[2] + 0.030 * self.head.ear_size
        if name == "hairline":
            return self.head.spot("forehead")[2]
        return self.head.spot(name)[2]

    def line(self, bearing) -> np.ndarray:
        """The hat line: above the brows in front, above the ears and lower behind. ``bearing`` is in radians from straight ahead."""
        brow = self.z("brow")
        front, back = brow + 0.022, max(self.z("ear_top") + 0.004, brow - 0.018)
        return (front + back) / 2 + (front - back) / 2 * np.cos(bearing)

    def climb(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Which way points lie from the middle of the skull: bearing, climb, distance (as :meth:`Head.over` takes them)."""
        d = np.asarray(points, float).reshape(-1, 3) - self.head.middle
        return np.arctan2(d[:, 0], d[:, 1]), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])), np.linalg.norm(d, axis=1)

    def fix(self, *parts: str, to: str = "head") -> None:
        """These parts go wherever one bone goes."""
        for part in parts:
            hold(self.form, self.form.grids[part].ids.ravel(), {to: 1})


def ease(x, a: float, b: float):
    """0 below ``a``, 1 above ``b``, smoothly between."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ring(n: int, step: int = 1) -> np.ndarray:
    """Bearings of ``n`` places round the head: from the back, by the right."""
    return math.pi - math.tau * np.arange(0, n, step) / n
