"""Guns - an iron gun on a truck carriage, and a swivel on its yoke.

A gun points along +X. The carriage is drawn round the place on the deck under its trunnions
and runs back along -X; the barrel is drawn round the trunnions and tips about +Y. Sizes
follow the bore, as founders worked: a gun is so many calibres long and the rest is shares.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from modelgen.form import Form
from modelgen.timber import Wright
from modelgen.trim import Sheet


@dataclass(frozen=True)
class Gun:
    pounds: float
    length: float                 # breech ring to muzzle, metres
    trunnions: float = 0.72       # above the deck

    @property
    def bore(self) -> float:
        """Of the gun, which is a little wider than its shot (iron, 7,200 kg to the cubic metre)."""
        return 1.05 * 2 * (self.pounds * 0.4536 / 7200 * 3 / (4 * math.pi)) ** (1 / 3)

    @property
    def before(self) -> float:
        """From the trunnions to the muzzle."""
        return self.length * 4 / 7

    @property
    def behind(self) -> float:
        """From the trunnions to the end of the button."""
        return self.length * 3 / 7 + 2.2 * self.bore


def barrel(gun: Gun, sheet: Sheet, *, band: str = "iron", sides: int = 14, name: str = "Barrel") -> Form:
    form, b, back, front = Form(name), gun.bore, gun.length * 3 / 7, gun.before
    w = Wright(form, sheet)
    r0, r1, r2, r3 = 1.42 * b, 1.24 * b, 1.10 * b, 0.86 * b               # breech, reinforces, chase, neck
    long = gun.length
    ring = 0.10 * b
    profile = [(0.0, -back - 2.15 * b), (0.34 * b, -back - 2.05 * b), (0.44 * b, -back - 1.75 * b), (0.30 * b, -back - 1.35 * b), (0.38 * b, -back - 1.05 * b),
               (r0 * 0.80, -back - 0.40 * b), (r0 + ring, -back), (r0 + ring, -back + 0.35 * b), (r0, -back + 0.45 * b),
               (r1 + 0.04 * b, -back + long * 0.28), (r1 + ring, -back + long * 0.285), (r1 + ring, -back + long * 0.305), (r1 * 0.97, -back + long * 0.31),
               (r2 + 0.05 * b, -back + long * 0.50), (r2 + ring, -back + long * 0.505), (r2 + ring, -back + long * 0.525), (r2 * 0.95, -back + long * 0.53),
               (r3, front - 1.5 * b), (r3 + ring * 0.8, front - 1.45 * b), (r3, front - 1.30 * b), (r3 * 1.30, front - 0.35 * b), (r3 * 1.22, front - 0.02 * b), (r3 * 1.05, front), (b / 2, front)]
    w.turn("barrel", band, profile, sides=sides, axis=(1, 0, 0))
    w.turn("bore", "black", [(0.0, 5 * b), (b / 2, 5 * b), (b / 2, 0.0)], sides=sides, at=(front, 0, 0), axis=(-1, 0, 0), inward=True)
    w.round("trunnion", band, [(0, -2.05 * b, -0.15 * b), (0, 2.05 * b, -0.15 * b)], 0.48 * b, sides=8)
    w.box("vent", band, (-back + 1.1 * b, 0, r0 + 0.02), (0.9 * b, 0.4 * b, 0.05))
    return form


def carriage(gun: Gun, sheet: Sheet, *, name: str = "Carriage") -> Form:
    """Two cheeks in steps, two axles, four trucks, a bed and a quoin. The wreck kept the iron:
    capsquares, bolts and one splinter of the wood."""
    form, b = Form(name), gun.bore
    w = Wright(form, sheet)
    back, high = gun.length * 3 / 7, gun.trunnions
    front, rear, thick = 3.6 * b, -back - 0.6 * b, 0.95 * b
    small, large = 0.36 * high / 2, 0.42 * high / 2
    foot = large * 1.25
    step = (high - 0.30 * b - foot) / 4.4
    steps = [(front, foot), (front, high + 0.10 * b), (-1.3 * b, high + 0.10 * b)]
    for k in range(4):
        x = -1.3 * b + (rear + 1.3 * b) * (k + 1) / 4
        level = high + 0.10 * b - step * (k + 1)
        steps += [(-1.3 * b + (rear + 1.3 * b) * k / 4, level), (x, level)] if k else [(-1.3 * b, level), (x, level)]
    steps += [(rear, foot), (rear * 0.62, foot), (rear * 0.45, foot + 0.05), (rear * 0.10, foot + 0.05), (0.8 * b, foot)]
    gap = 1.62 * b
    for side in (1, -1):
        w.plate("cheek", "red", steps, thick, at=(0, side * (gap + thick / 2), 0), u=(1, 0, 0), v=(0, 0, 1))
        w.plate("capsquare", "iron", [(-0.85 * b, 0.10 * b), (0.85 * b, 0.10 * b), (0.62 * b, 0.40 * b), (0.0, 0.52 * b), (-0.62 * b, 0.40 * b)], thick * 0.7, at=(0, side * (gap + thick / 2), high), u=(1, 0, 0), v=(0, 0, 1))
        for x in (front * 0.55, rear * 0.70):
            w.turn("ring", "iron", [(0.030, 0), (0.030, 0.03), (0.0, 0.035)], sides=6, at=(x, side * (gap + thick), foot + 0.18), axis=(0, side, 0))
    for x, r in ((front * 0.62, large), (rear * 0.80, small)):
        w.bar("axle", "oak", [(x, -gap - thick * 1.1, r), (x, gap + thick * 1.1, r)], r * 1.1, r * 1.0)
        for side in (1, -1):
            w.turn("truck", "oak", [(0.0, 0.0), (r, 0.0), (r, 0.10), (0.0, 0.10)], sides=12, at=(x, side * (gap + thick * 1.1), r), axis=(0, side, 0))
            w.box("linchpin", "iron", (x, side * (gap + thick * 1.1 + 0.12), r), (0.02, 0.03, r * 0.8))
    w.box("bed", "oak", (rear * 0.45, 0, foot + 0.06), (abs(rear) * 1.0, gap * 1.6, 0.07))
    w.plate("quoin", "oak", [(rear * 0.98, 0), (rear * 0.35, 0), (rear * 0.98, high - 1.42 * b - foot - 0.10)], b * 1.5, at=(0, 0, foot + 0.10), u=(1, 0, 0), v=(0, 0, 1))
    return form


def swivel_yoke(sheet: Sheet, *, size: float = 1.0, name: str = "Yoke") -> Form:
    """The iron fork a swivel turns in, drawn round the top of its socket."""
    w = Wright(Form(name), sheet)
    w.round("pin", "iron", [(0, 0, -0.18), (0, 0, 0.06)], 0.020 * size, sides=6)
    for side in (1, -1):
        w.bar("fork", "iron", [(0, 0, 0.05), (0, side * 0.075 * size, 0.09), (0, side * 0.085 * size, 0.26 * size)], 0.035, 0.018, up=(1, 0, 0))
    return w.form


def swivel_barrel(sheet: Sheet, *, pounds: float = 0.5, length: float = 0.92, band: str = "iron", name: str = "Swivel") -> Form:
    """A half-pounder, with the tail it is aimed by."""
    gun = Gun(pounds, length)
    form = barrel(gun, sheet, band=band, sides=10, name=name)
    back = -gun.length * 3 / 7 - 2.0 * gun.bore
    Wright(form, sheet).round("tiller", "iron", [(back, 0, 0), (back - 0.20, 0, -0.01), (back - 0.42, 0, -0.07)], [0.013, 0.012, 0.018], sides=6)
    return form


def shot_pile(w: Wright, name: str, at, radius: float, row: int = 4) -> None:
    """Round shot in a rack along a coaming."""
    for k in range(row):
        a = np.asarray(at, float) + (0, (k - (row - 1) / 2) * radius * 2.15, radius)
        w.turn(name, "iron", [(0.0, -radius), (radius * 0.75, -radius * 0.66), (radius, 0.0), (radius * 0.75, radius * 0.66), (0.0, radius)], sides=8, at=a, crease=180)
