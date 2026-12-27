"""Hull - planking, ports, bulwarks and decks, all laid on named lines.

Every row of the planking is a line with a name: the foot of a wale, the sill of a gun
port, the rail. A line is a height amidships and how much of the sheer it takes up, so a
port, its lid, its gun and the deck the gun stands on rise together toward the ends.

    hull = Hull(lines, levels={"keel": (-3.05, 0), "sill": (0.97, 1), ...}, sheer=(0.5, 0.32), ...)
    hull.planking(w, strakes)            # outside, with a hole wherever a port is
    hull.ceiling(w, ...)                 # inside
    hull.deck(w, "deck", "upper", -14, 14, holes=[...])

Nothing here is cut with a boolean. Stations stand at both sides of every port and lines
run along its top and bottom, so a port is a cell that is left out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from modelgen.shipyard.lines import Lines
from modelgen.timber import Wright


@dataclass(frozen=True)
class Port:
    """An opening in a side: its middle, its width, and the lines it stands between."""

    name: str
    s: float
    width: float
    sill: str
    head: str
    side: int

    def covers(self, s: float) -> bool:
        return abs(s - self.s) < self.width / 2 - 1e-6


@dataclass(frozen=True)
class Strake:
    """What is between one line and the next: which band, and how many planks deep."""

    band: str
    planks: int = 1
    of: int = 1               # planks to the band
    proud: float = 0.0        # how far it stands out: a wale


@dataclass(frozen=True)
class Hole:
    """An opening in a deck."""

    name: str
    x0: float
    x1: float
    s0: float
    s1: float


@dataclass
class Hull:
    lines: Lines
    levels: dict[str, tuple[float, float]]          # name -> (height amidships, share of the sheer), going up
    sheer: tuple[float, float]                      # how far the ends rise: aft, ahead
    tops: tuple[tuple[float, float, str], ...]      # (from station, to station, the line its rail runs on)
    ports: list[Port] = field(default_factory=list)
    thick: float = 0.24                             # inside of the ceiling to outside of the planking
    plank: float = 0.07
    camber: float = 0.02                            # rise of a deck at the middle, as a share of its breadth
    spacing: float = 0.9                            # between stations, where nothing asks for one

    # --- heights ----------------------------------------------------------------------------

    def rise(self, s: float) -> float:
        t = s / (self.lines.fore if s > 0 else self.lines.aft)
        return (self.sheer[1] if s > 0 else self.sheer[0]) * t * t

    def z(self, level: str, s: float) -> float:
        height, share = self.levels[level]
        return height + share * self.rise(s)

    def deck_z(self, level: str, s: float, x: float = 0.0) -> float:
        """The top of a deck, camber and all."""
        w = max(self.inside(s, self.z(level, s)), 1e-6)
        return self.z(level, s) + self.camber * 2 * w * (1 - min(abs(x) / w, 1.0) ** 2)

    def top(self, s: float) -> str:
        return next(name for a, b, name in self.tops if a - 1e-6 <= s <= b + 1e-6)

    # --- places on her ------------------------------------------------------------------------

    def on(self, s: float, z: float, side: int = 1, out: float = 0.0) -> np.ndarray:
        """On the outside of the planking, ``out`` metres clear of it."""
        return self.lines.point(s, z, side) + self.lines.level_normal(s, z, side) * (self.plank + out)

    def within(self, s: float, z: float, side: int = 1, clear: float = 0.0) -> np.ndarray:
        """On the ceiling: the wall as it is seen from inside."""
        p = self.lines.point(s, z, side) - self.lines.level_normal(s, z, side) * (self.thick - self.plank + clear)
        p[0] = side * max(side * p[0], 0.02)
        return p

    def inside(self, s: float, z: float) -> float:
        """Half the breadth a deck has at this height, ``y`` being where the station is."""
        return max(self.lines.half(s, z) - (self.thick - self.plank) / max(abs(self.lines.level_normal(s, z)[0]), 0.35), 0.02)

    def stations(self, a: float, b: float, also=()) -> np.ndarray:
        """Stations from ``a`` to ``b``: both sides of every port and whatever else is asked for,
        and between those no gap wider than ``spacing``."""
        fixed = {a, b, *also, *(p.s + e * p.width / 2 for p in self.ports for e in (-1, 1))}
        for x, y, _ in self.tops:
            fixed |= {x, y}
        fixed = sorted(v for v in fixed if a - 1e-9 <= v <= b + 1e-9)
        fixed = [v for i, v in enumerate(fixed) if i == 0 or v - fixed[i - 1] > 1e-6]
        out = [fixed[0]]
        for v in fixed[1:]:
            near_end = min(abs(v - self.lines.aft), abs(v - self.lines.fore)) < 2.2
            n = max(1, math.ceil((v - out[-1]) / (self.spacing * (0.5 if near_end else 1.0)) - 1e-6))
            out += list(np.linspace(out[-1], v, n + 1)[1:])
        return np.array(out)

    # --- skins ----------------------------------------------------------------------------------

    def _open(self, s: float, low: str, side: int) -> bool:
        order = list(self.levels)
        k = order.index(low)
        return any(p.side == side and p.covers(s) and order.index(p.sill) <= k < order.index(p.head) for p in self.ports)

    def planking(self, w: Wright, strakes: dict[str, Strake], *, a: float | None = None, b: float | None = None) -> None:
        """The outside, from the lowest line in ``strakes`` (named by the line at each one's foot)
        up to the rail. A strake that stands ``proud`` gets a lip above and below."""
        order = list(self.levels)
        s = self.stations(self.lines.aft if a is None else a, self.lines.fore if b is None else b)
        for side, name in ((1, "starboard"), (-1, "port")):
            for low, strake in strakes.items():
                high = order[order.index(low) + 1]
                rows = [[self.on(x, self.z(level, x), side, strake.proud) for x in s] for level in (low, high)]

                def band(_i, j, low=low, strake=strake):
                    mid = (s[j] + s[j + 1]) / 2
                    if order.index(low) >= order.index(self.top(mid)) or self._open(mid, low, side):
                        return None
                    return strake.band

                full = w.sheet[strake.band].height
                share = full * min(strake.planks / strake.of, 1.0)
                w.skin(f"{name}_{low}", rows, band, s - s[0], [(0.0, share)], flip=side < 0)
                if strake.proud > 0:
                    for level, over in ((low, False), (high, True)):
                        flat = [[self.on(x, self.z(level, x), side, 0.0) for x in s], [self.on(x, self.z(level, x), side, strake.proud) for x in s]]
                        w.skin(f"{name}_{low}_lip", flat, band, s - s[0], [(0.0, strake.proud)], flip=(side > 0) == over)

    def ceiling(self, w: Wright, name: str, bands: dict[str, str], a: float, b: float, *, ends: bool = True, ported: bool = True, stern: dict[str, tuple] | None = None) -> None:
        """The inside, over the lines named in ``bands`` (each with what is above it), between two
        stations. ``ends`` closes it across at both, and ``stern`` says where the after one is open:
        for a line, the (x from, x to) of each port over it."""
        order = list(self.levels)
        s = self.stations(a, b)
        for side, tag in ((1, "starboard"), (-1, "port")):
            for low, on in bands.items():
                high = order[order.index(low) + 1]
                rows = [[self.within(x, self.z(level, x), side) for x in s] for level in (low, high)]

                def band(_i, j, low=low, on=on):
                    mid = (s[j] + s[j + 1]) / 2
                    return None if order.index(low) >= order.index(self.top(mid)) or (ported and self._open(mid, low, side)) else on

                deep = max(np.linalg.norm(rows[1][j] - rows[0][j]) for j in range(len(s)))
                w.skin(f"{name}_{tag}", rows, band, s - s[0], [(0.0, min(deep, w.sheet[on].height))], flip=side > 0, inward=True)
        if ends:
            for x, face in ((a, 1), (b, -1)):
                for low, on in bands.items():
                    high = order[order.index(low) + 1]
                    if order.index(low) >= order.index(self.top(x)):
                        continue
                    foot, head = (self.within(x, self.z(level, x), 1) for level in (low, high))
                    open_ = sorted((stern or {}).get(low, ())) if face > 0 else []
                    edges = [-9.0, *(v for gap in open_ for v in gap), 9.0]
                    for c, d in zip(edges[::2], edges[1::2]):
                        p = [np.array([min(max(v, -q[0]), q[0]), q[1], q[2]]) for v, q in ((d, foot), (c, foot), (c, head), (d, head))]
                        w.face(f"{name}_end", on, p if face > 0 else [p[1], p[0], p[3], p[2]])
            w.form.inward.add(f"{name}_end")

    def frame_ports(self, w: Wright, band: str) -> None:
        """The thickness of the side, seen in each port."""
        for p in self.ports:
            a, b = p.s - p.width / 2, p.s + p.width / 2
            corners = [(a, p.sill), (b, p.sill), (b, p.head), (a, p.head)]
            out = [self.on(s, self.z(level, s), p.side) for s, level in corners]
            back = [self.within(s, self.z(level, s), p.side) for s, level in corners]
            for i in range(4):
                j = (i + 1) % 4
                quad = [out[i], out[j], back[j], back[i]]
                w.face(f"{p.name}_frame", band, quad[::-1] if p.side < 0 else quad)
            w.form.inward.add(f"{p.name}_frame")

    def rail(self, w: Wright, name: str, band: str, a: float, b: float, *, width: float = 0.32, height: float = 0.09) -> None:
        """A cap on the bulwark, over the thickness of the side."""
        s = self.stations(a, b)
        for side, tag in ((1, "starboard"), (-1, "port")):
            path = []
            for x in s:
                level = self.z(self.top((a + b) / 2), x)
                path.append((self.on(x, level, side) + self.within(x, level, side)) / 2 + (0, 0, height / 2 - 0.01))
            w.bar(f"{name}_{tag}", band, path, width, height)

    def moulding(self, w: Wright, name: str, band: str, level: str, a: float, b: float, *, width: float = 0.07, height: float = 0.07, sides=(1, -1)) -> None:
        """A rail run along a line, outside."""
        s = self.stations(a, b)
        for side in sides:
            path = [self.on(x, self.z(level, x), side, width / 2 - 0.01) for x in s]
            w.bar(f"{name}_{'starboard' if side > 0 else 'port'}", band, path, width, height, up=(0, 0, 1))

    # --- decks -----------------------------------------------------------------------------------

    def deck(self, w: Wright, name: str, level: str, a: float, b: float, *, holes=(), band: str = "deck", under: str | None = "oak", thick: float = 0.07,
             beams: float = 1.2, beam: tuple[float, float] = (0.20, 0.18), clear=()) -> None:
        """Planks fore and aft over the whole breadth, cambered, with ``holes`` for hatches, the
        underside of them, and a beam every ``beams`` metres (none where something in ``clear``,
        (from, to), has to stand)."""
        strip = w.sheet[band].height
        stations = self.stations(a, b, also=[v for h in holes for v in (h.s0, h.s1)])
        wide = max(self.inside(s, self.z(level, s)) for s in stations)
        edges = sorted({0.0, *(v for h in holes for v in (h.x0, h.x1)), *np.arange(strip, wide + strip, strip), *-np.arange(strip, wide + strip, strip)})
        y = [self.lines.y(s, self.z(level, s)) for s in stations]
        half = [self.inside(s, self.z(level, s)) + 0.03 for s in stations]
        for i, (s0, s1) in enumerate(zip(stations, stations[1:])):
            for x0, x1 in zip(edges, edges[1:]):
                if x1 - x0 < 1e-6 or any(h.x0 - 1e-6 <= x0 and x1 <= h.x1 + 1e-6 and h.s0 - 1e-6 <= s0 and s1 <= h.s1 + 1e-6 for h in holes):
                    continue
                cell = _clip([(x0, y[i]), (x1, y[i]), (x1, y[i + 1]), (x0, y[i + 1])], (half[i], y[i]), (half[i + 1], y[i + 1]))
                if len(cell) < 3 or _area(cell) < 1e-4:
                    continue
                def lift(x, at, i=i):
                    t = (at - y[i]) / max(y[i + 1] - y[i], 1e-9)
                    w_, base = half[i] + (half[i + 1] - half[i]) * t, self.z(level, stations[i]) * (1 - t) + self.z(level, stations[i + 1]) * t
                    return base + self.camber * 2 * w_ * (1 - min(abs(x) / w_, 1.0) ** 2)
                top = [(x, at, lift(x, at)) for x, at in cell]
                low = w.sheet[band].low
                full = w.sheet.metres
                ids = [w.form.point(p, name) for p in top]
                foot = math.floor((x0 + 1e-6) / strip) * strip
                w.form.face(ids, name, "trim", "trim", [((at + 40.0) / full, (low + min(max(x - foot, 0.004), strip - 0.004)) / full) for x, at in cell])
                if under:
                    w.face(f"{name}_under", under, [(x, at, z - thick) for x, at, z in top][::-1], along=(0, 1, 0), s=float(y[i]) + 40.0)
        if beams:
            s = a + beams / 2
            while s < b - 0.2:
                if not any(h.s0 - beam[0] < s < h.s1 + beam[0] for h in holes) and not any(p < s < q for p, q in clear):
                    at, half_ = self.lines.y(s, self.z(level, s)), self.inside(s, self.z(level, s)) + 0.02
                    xs = np.linspace(-half_, half_, 5)
                    w.bar(f"{name}_beam", "oak", [(x, at, self.deck_z(level, s, x) - thick - beam[1] / 2) for x in xs], beam[0], beam[1], caps=False, skip=("over",))
                s += beams
        for h in holes:
            w_ = 0.10
            y0, y1 = self.lines.y(h.s0, self.z(level, h.s0)), self.lines.y(h.s1, self.z(level, h.s1))
            for p, q in (((h.x0, y0), (h.x1, y0)), ((h.x1, y0), (h.x1, y1)), ((h.x1, y1), (h.x0, y1)), ((h.x0, y1), (h.x0, y0))):
                ends = [np.array([*c, self.deck_z(level, s_, c[0]) + 0.02]) for c, s_ in ((p, h.s0 if p[1] == y0 else h.s1), (q, h.s0 if q[1] == y0 else h.s1))]
                d = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
                w.bar(f"{name}_{h.name}_coaming", "oak", [ends[0] - d * w_ / 2, ends[1] + d * w_ / 2], w_, 0.28)

    def bulkhead(self, w: Wright, name: str, band: str, s: float, low: str, high: str, *, doors=(), thick: float = 0.06, under: float = 0.07) -> None:
        """A wall across her from one deck to the one above, with ``doors`` (x from, x to, height)."""
        z0, z1 = self.z(low, s), self.z(high, s)
        y = self.lines.y(s, (z0 + z1) / 2)
        wide, top = self.inside(s, z0) + 0.02, self.inside(s, z1) + 0.02
        xs = sorted({-min(wide, top) * 0.98, 0.0, min(wide, top) * 0.98, *(v for d in doors for v in d[:2])})
        cells = [((-wide, -top), (xs[0], xs[0])), *(((a, a), (b, b)) for a, b in zip(xs, xs[1:])), ((xs[-1], xs[-1]), (wide, top))]
        for (a0, a1), (b0, b1) in cells:
            gate = next((d for d in doors if d[0] - 1e-6 <= a0 and b0 <= d[1] + 1e-6), None)
            foot = [self.deck_z(low, s, x) + (gate[2] if gate else 0.0) for x in (a0, b0)]
            head = [self.deck_z(high, s, x) - under for x in (a1, b1)]
            for off, turn in ((thick / 2, False), (-thick / 2, True)):
                p = [(b0, y + off, foot[1]), (a0, y + off, foot[0]), (a1, y + off, head[0]), (b1, y + off, head[1])]
                w.face(f"{name}_{'fore' if off > 0 else 'aft'}", band, p[::-1] if turn else p, along=(0, 0, 1))
        for a, b, high_ in doors:
            z = self.deck_z(low, s, (a + b) / 2)
            for x in (a, b):
                w.bar(f"{name}_jamb", "oak", [(x, y, z), (x, y, z + high_ + 0.04)], 0.09, thick + 0.07, up=(0, 1, 0))
            w.bar(f"{name}_lintel", "oak", [(a - 0.05, y, z + high_ + 0.04), (b + 0.05, y, z + high_ + 0.04)], thick + 0.07, 0.09)

    def balustrade(self, w: Wright, name: str, band: str, a, b, *, high: float = 0.85, apart: float = 0.34) -> None:
        """Turned posts under a rail, from a to b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, round(float(np.linalg.norm(b - a)) / apart))
        for k in range(n + 1):
            p = a + (b - a) * k / n
            if k % 5 == 0 or k == n:
                w.bar(f"{name}_post", band, [p, p + (0, 0, high)], 0.12, 0.12, up=(0, 1, 0))
            else:
                w.turn(f"{name}_baluster", band, [(0.032, 0.0), (0.055, high * 0.30), (0.026, high * 0.55), (0.030, high)], sides=6, at=p, crease=80)
        w.bar(f"{name}_rail", band, [a + (0, 0, high + 0.03), b + (0, 0, high + 0.03)], 0.16, 0.08)


def _area(p) -> float:
    return abs(sum(p[i - 1][0] * p[i][1] - p[i][0] * p[i - 1][1] for i in range(len(p)))) / 2


def _clip(cell, a, b):
    """Keep what is between the two sides, |x| <= the line from ``a`` to ``b`` (x, y)."""
    for sign in (1, -1):
        def gap(p):
            t = (p[1] - a[1]) / max(b[1] - a[1], 1e-12)
            return a[0] + (b[0] - a[0]) * t - sign * p[0]
        out = []
        for i in range(len(cell)):
            p, q = cell[i - 1], cell[i]
            gp, gq = gap(p), gap(q)
            if (gp > 1e-9) != (gq > 1e-9) and abs(gp - gq) > 1e-12:
                t = gp / (gp - gq)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
            if gq > 1e-9:
                out.append(q)
        cell = [c for i, c in enumerate(out) if i == 0 or abs(c[0] - out[i - 1][0]) + abs(c[1] - out[i - 1][1]) > 1e-7]
        if len(cell) > 1 and abs(cell[0][0] - cell[-1][0]) + abs(cell[0][1] - cell[-1][1]) < 1e-7:
            cell = cell[:-1]
        if len(cell) < 3:
            return []
    return cell
