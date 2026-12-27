"""Rig - masts, yards, sails and the rope that holds them.

A :class:`Mast` knows where it stands at any height, so shrouds, stays, yards and tops are
all placed by asking it. Standing rigging (shrouds, stays) never moves and is drawn where
it is; a yard is drawn round the point it is slung from, so that a game can brace it round.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from modelgen.form import Form, _unit
from modelgen.timber import Wright

BOLT = 0.6                # metres: one cloth of a sail, 24 inches


@dataclass(frozen=True)
class Mast:
    """A lower mast, a topmast and a topgallant, each fidded to the one below."""

    name: str
    y: float                       # at the waterline
    heel: float                    # height of its step
    lengths: tuple[float, ...]     # from the deck up
    radius: float                  # of the lower mast at the deck
    rake: float = 0.0              # degrees aft
    doubling: tuple[float, ...] = (0.11, 0.10)        # of its own length, how much a mast shares with the next

    def at(self, z: float, ahead: float = 0.0, x: float = 0.0) -> np.ndarray:
        return np.array([x, self.y - math.tan(math.radians(self.rake)) * z + ahead, z])

    @property
    def spans(self) -> list[tuple[float, float]]:
        """(foot, head) of each piece."""
        out, foot = [], self.heel
        for i, long in enumerate(self.lengths):
            head = foot + long
            out.append((foot, head))
            foot = head - long * (self.doubling[i] if i < len(self.doubling) else 0.1)
        return out

    @property
    def hounds(self) -> list[float]:
        """Where each piece's rigging goes over it: the foot of the one above."""
        spans = self.spans
        return [b[0] for b in spans[1:]] + [spans[-1][1] - 0.6]

    @property
    def truck(self) -> float:
        return self.spans[-1][1]


def step_mast(w: Wright, mast: Mast, *, top: float, sides: int = 12) -> None:
    """The poles, the top, crosstrees, caps and the gilded truck. ``top`` is the top's radius."""
    r = mast.radius
    ahead = 0.0
    for i, (foot, head) in enumerate(mast.spans):
        small = r * (0.68, 0.60, 0.45)[min(i, 2)]
        path = [mast.at(z, ahead) for z in np.linspace(foot, head, 6)]
        w.round(f"{mast.name}{i}", "spar", path, lambda t, r=r, small=small: r + (small - r) * t ** 1.4, sides=max(8, sides - 2 * i))
        if i == 0:                                         # wooldings: rope wound round a mast made of pieces
            for z in np.arange(max(foot, 3.6), head * 0.86, 1.55):
                t = (z - foot) / (head - foot)
                w.round(f"{mast.name}_woolding", "rope", [mast.at(z - 0.09), mast.at(z + 0.09)], (r + (small - r) * t ** 1.4) + 0.022, sides=sides)
        if i + 1 < len(mast.lengths):
            z = mast.spans[i + 1][0]
            reach = small + r * 0.42
            if i == 0:
                for side in (1, -1):
                    w.bar(f"{mast.name}_trestle", "oak", [mast.at(z - 0.12, -top * 0.75, side * small * 1.05), mast.at(z - 0.12, top * 0.85, side * small * 1.05)], 0.13, 0.22)
                    w.plate(f"{mast.name}_cheek", "oak", [(-0.18, -1.7), (0.18, -1.7), (0.30, -0.25), (-0.30, -0.25)], 0.11, at=mast.at(z, 0, side * (small + 0.03)), u=(0, 1, 0), v=(0, 0, 1))
                for a in (-0.45, 0.45):
                    w.bar(f"{mast.name}_crosstree", "oak", [mast.at(z + 0.03, a * top, -top * 0.95), mast.at(z + 0.03, a * top, top * 0.95)], 0.13, 0.11)
                _top(w, mast, z + 0.10, top, small)
            else:
                for a in (-0.22, 0.30):
                    w.bar(f"{mast.name}_crosstree2", "oak", [mast.at(z, ahead + a, -top * 0.62), mast.at(z, ahead + a, top * 0.62)], 0.08, 0.07)
                for side in (1, -1):
                    w.bar(f"{mast.name}_trestle2", "oak", [mast.at(z - 0.07, ahead - 0.35, side * small), mast.at(z - 0.07, ahead + 0.5, side * small)], 0.07, 0.10)
            w.box(f"{mast.name}_cap{i}", "black", mast.at(head - 0.14, ahead + reach / 2), (small * 2.9, reach + small * 2.6, 0.24))
            ahead += reach
            r = small * 0.92
    w.turn(f"{mast.name}_truck", "gilt", [(0.0, -0.02), (0.10, 0.02), (0.13, 0.09), (0.09, 0.15), (0.0, 0.17)], sides=8, at=mast.at(mast.truck, ahead))


def _top(w: Wright, mast: Mast, z: float, radius: float, hole: float) -> None:
    """A round top, as they were until about 1720: a floor of boards, a rim, and a lubber's hole."""
    sides, name = 16, f"{mast.name}_top"
    q = np.arange(sides) * math.tau / sides
    rim = np.stack([np.cos(q) * radius, np.sin(q) * radius], axis=1)
    inner = np.stack([np.clip(np.cos(q) * 9, -1, 1) * radius * 0.42, np.clip(np.sin(q) * 9, -1, 1) * radius * 0.36], axis=1)
    at = lambda p, h: mast.at(z + h) * (0, 1, 1) + (p[0], p[1], 0)                      # noqa: E731
    for i in range(sides):
        j = (i + 1) % sides
        apart = np.linalg.norm(inner[i] - inner[j]) > 1e-6                                # several share a corner of the hole
        last = [inner[j]] if apart else []
        w.face(f"{name}_floor", "deck", [at(p, 0.05) for p in (inner[i], rim[i], rim[j], *last)], along=(0, 1, 0))
        w.face(f"{name}_under", "oak", [at(p, 0) for p in (*last, rim[j], rim[i], inner[i])], along=(0, 1, 0))
        if apart:
            w.face(f"{name}_lip", "oak", [at(inner[j], 0), at(inner[i], 0), at(inner[i], 0.05), at(inner[j], 0.05)])
    w.form.inward.add(f"{name}_lip")
    w.turn(f"{name}_rim", "black", [(radius - 0.02, -0.02), (radius + 0.05, -0.02), (radius + 0.10, 0.20), (radius + 0.04, 0.20), (radius - 0.02, 0.06)], sides=sides, at=mast.at(z))
    for k in range(5):                                     # a rail along its after side
        a = math.pi * (1.12 + 0.19 * k)
        w.bar(f"{name}_post", "oak", [at((math.cos(a) * radius * 0.96, math.sin(a) * radius * 0.96), h) for h in (0.05, 0.95)], 0.055, 0.055, up=(0, 1, 0))
    arc_ = [at((math.cos(a) * radius * 0.96, math.sin(a) * radius * 0.96), 0.97) for a in np.linspace(math.pi * 1.10, math.pi * 1.90, 8)]
    w.bar(f"{name}_rail", "oak", arc_, 0.07, 0.05)


# --- yards and sails, drawn round the sling ----------------------------------------------------


def yard(w: Wright, name: str, length: float, radius: float, *, along=(1, 0, 0), middle: float = 0.5) -> None:
    """A yard through the origin, thickest at the sling, ``middle`` of the way along it."""
    d = _unit(along)
    t = np.array([0.0, 0.12, 0.30, 0.44, 0.56, 0.70, 0.88, 1.0])
    w.round(name, "spar", [d * length * (x - middle) for x in t], radius * (1 - 0.58 * np.abs(2 * t - 1) ** 1.6), sides=8)
    for x in (0.045, 0.955):                               # stop cleats, where the rigging seats
        w.round(f"{name}_strop", "rope", [d * length * (x - middle - 0.006), d * length * (x - middle + 0.006)], radius * 0.62, sides=8)


def square_sail(w: Wright, name: str, head: float, foot: float, drop: float, *, belly: float, below: float, ahead: float, roach: float = 0.05, points: int = 0, lean: float = 0.0) -> dict[str, tuple[float, float, float]]:
    """A square sail full of wind from astern. ``below`` and ``ahead`` are where its head is bent
    to the yard. Returns where its clews are."""
    cloths = max(4, 2 * round((head + foot) / 2 / BOLT / 2))
    down = 9

    def at(u, v):
        wide = head + (foot - head) * v
        full = math.sin(math.pi * min(max(u, 0), 1)) ** 0.75
        deep = math.sin(math.pi * (0.06 + 0.80 * v)) ** 0.8
        hollow = 1 - 0.035 * math.sin(math.pi * v)                       # the leeches are drawn in
        lift = roach * drop * math.sin(math.pi * u) * v ** 2
        return np.array([(u - 0.5) * wide * hollow, ahead + belly * full * deep + lean * v, -below - drop * v + lift])

    us, vs = np.linspace(0, 1, cloths + 1), np.linspace(0, 1, down + 1)
    _canvas(w, name, [[at(u, v) for v in vs] for u in us], (0, 1, 0))
    edge = [at(0, v) for v in vs] + [at(u, 1) for u in us[1:]] + [at(1, v) for v in vs[::-1][1:]]
    w.round(f"{name}_boltrope", "rope", edge, 0.026, sides=4)
    for k in range(points):                                              # reef points, in bands under the head
        v = 0.11 * (k + 1)
        for u in us[1:-1:2]:
            p = at(u, v)
            w.round(f"{name}_reef", "rope", [p + (0, 0.03, 0), p + (0.02, 0.05, -0.42)], 0.012, sides=3)
    return {"clew_p": tuple(at(0, 1)), "clew_s": tuple(at(1, 1))}


def three_cornered(w: Wright, name: str, a, b, c, *, belly: float, toward, rows: int = 9) -> None:
    """A sail between a head ``a``, a tack ``b`` and a clew ``c``, set along the line from a to b and
    bellied ``toward`` one side. Its cloths run down the leech, as they were cut."""
    a, b, c, toward = (np.asarray(p, float) for p in (a, b, c, toward))
    toward = _unit(toward)
    n = max(4, round(np.linalg.norm(np.cross(b - a, c - a)) / np.linalg.norm(c - a) / BOLT))
    lines = []
    for i in range(n + 1):
        u = i / n
        top, low = a + (b - a) * u, c + (b - c) * u
        lines.append([top + (low - top) * v + toward * belly * (math.sin(math.pi * v) * (1 - u) ** 0.5 * (0.35 + u) * 1.1 if u < 1 else 0.0) for v in np.linspace(0, 1, rows)])
    lines[-1] = [p + (lines[-2][k] - p) * 0.02 for k, p in enumerate(lines[-1])]
    _canvas(w, name, lines, toward)
    w.round(f"{name}_boltrope", "rope", [*lines[0], *[row[-1] for row in lines[1:]]], 0.024, sides=4)


def _canvas(w: Wright, name: str, cloths, front) -> None:
    """Both sides of a sail (an engine draws one side of a face), each gap between rows one cloth."""
    cloths = np.asarray(cloths, float)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cloths[len(cloths) // 2], axis=0), axis=1))])
    mid = cloths[len(cloths) // 2, len(run) // 2]
    way = np.cross(cloths[len(cloths) // 2, len(run) // 2 + 1] - mid, cloths[len(cloths) // 2 + 1, len(run) // 2] - mid) @ np.asarray(front, float) > 0
    thick = np.asarray(front, float) * 0.006
    # Each cloth is from a bolt of its own, so that no two are stained alike.
    starts = np.array([(i * 0.6180339887 % 1.0) * w.sheet.metres for i in range(len(cloths))])
    w.form.inward.add(f"{name}_back")                       # the hollow side
    for tag, off, flip in (("front", thick, not way), ("back", -thick, way)):
        ids = np.array([[w.form.point(p + off, f"{name}_{tag}") for p in row] for row in cloths])
        for i in range(len(cloths) - 1):
            for j in range(len(run) - 1):
                at = [ids[i, j], ids[i, j + 1], ids[i + 1, j + 1], ids[i + 1, j]]
                uv = [w.uv("canvas", starts[i] + run[j], 0), w.uv("canvas", starts[i] + run[j + 1], 0), w.uv("canvas", starts[i] + run[j + 1], BOLT), w.uv("canvas", starts[i] + run[j], BOLT)]
                p = [w.form.points[v] for v in at]
                if np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1])) < 1e-7:
                    continue
                w.form.face([int(v) for v in (at[::-1] if flip else at)], f"{name}_{tag}", "trim", "trim", uv[::-1] if flip else uv)


def furled(w: Wright, name: str, length: float, radius: float, *, along=(1, 0, 0), middle: float = 0.5, off=(0.0, 0.10, 0.14)) -> None:
    """The same sail stowed: rolled along its yard, fattest in the middle, tied every metre."""
    d, off = _unit(along), np.asarray(off, float)
    n = max(6, round(length / 0.55))
    t = np.linspace(0.05, 0.95, 2 * n + 1)
    fat = radius * (0.45 + 0.75 * np.sin(np.pi * t) ** 0.8) * np.where(np.arange(len(t)) % 2, 1.0, 0.80)
    w.round(name, "canvas", [d * length * (x - middle) + off for x in t], fat, sides=8)
    for k in range(0, len(t), 2):
        if 0 < k < len(t) - 1:
            p = d * length * (t[k] - middle) + off
            w.round(f"{name}_gasket", "rope", [p - d * 0.025, p + d * 0.025], float(fat[k]) + 0.014, sides=8)


# --- standing rigging --------------------------------------------------------------------------


def rope(w: Wright, name: str, a, b, radius: float, *, sag: float = 0.0, sides: int = 5, steps: int = 1) -> None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(steps, 6 if sag else 1)
    t = np.linspace(0, 1, n + 1)
    w.round(name, "rope", [a + (b - a) * x - np.array([0, 0, sag * 4 * x * (1 - x)]) for x in t], radius, sides=sides, caps=False)


def deadeye(w: Wright, name: str, at, facing, size: float = 0.26) -> None:
    w.turn(name, "black", [(0.0, -0.30), (0.36, -0.30), (0.50, -0.12), (0.50, 0.12), (0.36, 0.30), (0.0, 0.30)] * np.array([size, size]), sides=10, at=at, axis=facing)


def shrouds(w: Wright, name: str, feet, head, *, radius: float = 0.028, apart: float = 0.80, ratline: float = 0.38, size: float = 0.26, chains=None, clear: dict[int, float] | None = None) -> list[np.ndarray]:
    """A gang of shrouds from ``feet`` (the lower deadeyes, forward one first) to ``head``, with
    deadeyes, lanyards and ratlines. ``chains`` are where each deadeye is held to the side.
    ``clear`` leaves a gap open up to a height: after shroud k, for a gun to fire through."""
    clear = clear or {}
    head = np.asarray(head, float)
    feet = [np.asarray(p, float) for p in feet]
    out = np.array([np.sign(feet[0][0]) or 1.0, 0, 0])
    ends = []
    for k, foot in enumerate(feet):
        up = _unit(head - foot)
        face = _unit(out - up * (out @ up))
        eye = foot + up * apart
        deadeye(w, f"{name}_deadeye", foot, face, size)
        deadeye(w, f"{name}_deadeye", eye, face, size)
        across = np.cross(up, face)
        for x in (-0.28, 0.0, 0.28):
            rope(w, f"{name}_lanyard", foot + across * x * size, eye + across * x * size, 0.010, sides=3)
        top = head + np.array([0, (len(feet) / 2 - k) * 0.035, 0.03 * (k % 2)])
        rope(w, f"{name}_shroud", eye + up * size * 0.45, top, radius)
        rope(w, f"{name}_strop", eye - up * size * 0.56 + face * 0.0, eye + up * size * 0.62, size * 0.10, sides=4)
        ends.append((eye + up * size * 0.5, top))
        if chains is not None:
            c = np.asarray(chains[k], float)
            w.bar(f"{name}_chain", "iron", [foot, c], 0.05, 0.022, up=out)
            w.box(f"{name}_bolt", "iron", c, (0.05, 0.12, 0.16))
    low, high = max(a[2] for a, _ in ends) + 0.25, head[2] - 1.0
    across = lambda e, z: e[0] + (e[1] - e[0]) * ((z - e[0][2]) / (e[1][2] - e[0][2]))                 # noqa: E731
    for z in np.arange(low, high, ratline):
        for k, (a, b) in enumerate(zip(ends, ends[1:])):
            p, q = across(a, z), across(b, z)
            if np.linalg.norm(p - q) > 0.06 and z > clear.get(k, -1e9):
                rope(w, f"{name}_ratline", p, q, 0.011, sides=3)
    breaks = [-1, *sorted(clear), len(ends) - 1]
    for a, b in zip(breaks, breaks[1:]):
        if b > a + 1:
            w.bar(f"{name}_stretcher", "iron", [ends[a + 1][0] + (0, 0.1, 0.03), ends[b][0] + (0, -0.1, 0.03)], 0.03, 0.03)
    return [e[0] for e in ends]


def line_form(line, a, b, sheet, band: str = "rope") -> Form:
    """A rope along +Y from the origin, as long as the way from a to b: see ``moving.Line``."""
    form = Form(line.name)
    Wright(form, sheet).round("rope", band, [(0, 0, 0), (0, float(np.linalg.norm(np.asarray(b) - np.asarray(a))), 0)], line.radius, sides=4)
    return form
