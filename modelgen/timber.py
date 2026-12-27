"""Timber - things built from pieces, laid on a trim sheet as they are made.

A :class:`Wright` holds a form and the sheet it is to wear. Everything it makes knows
which way its grain runs, so nothing is unwrapped: a plank lies along its band, a rope's
twist runs up the rope, and a mast's shakes run up the mast.

    w = Wright(Form("Rudder"), SHIP)
    w.bar("tiller", "spar", [(0, 0, 0), (0, 4, 0.1)], 0.14, 0.16)
    w.round("mast", "spar", [(0, 0, 0), (0, 0, 20)], lambda t: 0.30 - 0.12 * t, sides=12)
    w.plate("knee", "oak", outline, 0.15, origin, u, v)

Six ways of making a piece cover nearly everything a carpenter or a smith does: a flat
``face``, a ``skin`` over stations, a ``bar`` and a ``round`` along a path, a ``turn`` on
a lathe and a ``plate`` sawn from a board. Paths and points are metres, in whatever
space the form is drawn in.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.form import CREASE, Form, _unit, frames_along
from modelgen.trim import Sheet

BLEED = 0.004            # metres kept clear of a band's edge, so that its neighbour doesn't show


class Wright:
    def __init__(self, form: Form, sheet: Sheet):
        self.form, self.sheet = form, sheet
        self._turn = 0
        form.chart("trim", sheet.metres, sheet.metres)

    # --- where things lie on the sheet ------------------------------------------------

    def uv(self, band: str, s: float, t: float) -> tuple[float, float]:
        b, full = self.sheet[band], self.sheet.metres
        edge = min(BLEED, b.height * 0.2)
        return s / full, (b.low + min(max(t, edge), b.height - edge)) / full

    def _start(self) -> float:
        """Somewhere else along the band each time, so that two pieces are not one plank twice."""
        self._turn += 1
        return (self._turn * 0.6180339887 % 1.0) * self.sheet.metres

    # --- pieces ------------------------------------------------------------------------

    def face(self, part: str, band: str, points, *, along=None, s: float | None = None, hard: bool = True, boarded: bool = True) -> None:
        """A flat face, anticlockwise from outside, its grain ``along`` a direction (its first
        edge if not said). A quad deeper than its band is boarded: cut into strips."""
        p = np.asarray(points, float)
        normal = _unit(sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1)))
        d = _unit(p[1] - p[0]) if along is None else np.asarray(along, float)
        d = _unit(d - normal * (d @ normal))
        up = np.cross(normal, d)
        t = (p - p[0]) @ up
        full, deep = self.sheet[band].height, float(np.ptp(t))
        s = self._start() if s is None else s
        if boarded and deep > full * 1.25 and len(p) == 4:
            k = int(np.argmax([abs(_unit(p[(i + 1) % 4] - p[i]) @ d) for i in range(4)]))
            a, b, c, e = (p[(k + i) % 4] for i in range(4))
            n = math.ceil(deep / full - 0.05)
            for i in range(n):
                lo, hi = i / n, (i + 1) / n
                self.face(part, band, [a + (e - a) * lo, b + (c - b) * lo, b + (c - b) * hi, a + (e - a) * hi], along=d, s=s, hard=False, boarded=False)      # once: a slanting strip is always deeper than it is wide
            return
        squeeze = min(1.0, full / max(deep, 1e-9))
        ids = [self.form.point(q, part) for q in p]
        self.form.face(ids, part, "trim", "trim", [self.uv(band, s + float((q - p[0]) @ d), float(h - t.min()) * squeeze) for q, h in zip(p, t)])
        if hard:
            self.form.harden(ids)

    def picture(self, part: str, patch: str, points) -> None:
        """A quad that shows a patch of the sheet whole: bottom left, bottom right, top right, top left."""
        band, a, b = self.sheet.patches[patch]
        h = self.sheet[band].height
        ids = [self.form.point(q, part) for q in points]
        self.form.face(ids, part, "trim", "trim", [self.uv(band, s, t) for s, t in ((a, 0), (b, 0), (b, h), (a, h))])
        self.form.harden(ids)

    def skin(self, part: str, rows, band, s, t, *, flip: bool = False, wrap: bool = False, hard_rows=(), hard_cols=(), inward: bool = False) -> np.ndarray:
        """A smooth surface over ``rows`` (up x along x 3), the grain along each row. ``s`` is
        metres along (one per column, or per point) and ``t`` a (from, to) up the band for each
        gap between rows. ``band`` is a name or ``f(i, j)``; None leaves a hole. Returns the ids."""
        rows = np.asarray(rows, float)
        m, n = rows.shape[:2]
        s = np.broadcast_to(np.asarray(s, float), (m, n + 1 if wrap else n))
        ids = np.array([[self.form.point(rows[i, j], part, i / max(m - 1, 1), j / max(n - 1, 1)) for j in range(n)] for i in range(m)])
        for i in range(m - 1):
            for j in range(n if wrap else n - 1):
                on = band(i, j) if callable(band) else band
                if on is None:
                    continue
                k = (j + 1) % n
                at = [ids[i, j], ids[i, k], ids[i + 1, k], ids[i + 1, j]]
                p = [self.form.points[v] for v in at]
                if np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1])) < 1e-7:
                    continue
                uv = [self.uv(on, s[i, j], t[i][0]), self.uv(on, s[i, j + 1], t[i][0]), self.uv(on, s[i + 1, j + 1], t[i][1]), self.uv(on, s[i + 1, j], t[i][1])]
                self.form.face([int(v) for v in (at[::-1] if flip else at)], part, "trim", "trim", uv[::-1] if flip else uv)
        for i in hard_rows:
            self.form.harden(ids[i].tolist(), closed=wrap)
        for j in hard_cols:
            self.form.harden(ids[:, j].tolist(), closed=False)
        if inward:
            self.form.inward.add(part)
        return ids

    def bar(self, part: str, band: str, path, width: float, height: float, *, up=(0, 0, 1), caps: bool = True, skip=()) -> None:
        """A squared timber along a path. ``width`` lies across, ``height`` along ``up``;
        ``skip`` leaves out sides nobody sees: ``under over left right``."""
        path = np.asarray(path, float)
        w, h = np.broadcast_to(width, len(path)) / 2, np.broadcast_to(height, len(path)) / 2
        frames = frames_along(path, up)
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) + self._start()
        ring = np.array([[p + side * a * x + over * b * y for x, y in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
                         for p, (side, over, _), a, b in zip(path, frames, w, h)])
        for k, name in enumerate(("right", "over", "left", "under")):
            if name in skip:
                continue
            deep = 2 * float(max(h) if k % 2 == 0 else max(w))
            top = min(deep, self.sheet[band].height)
            ids = self.skin(part, [ring[:, k], ring[:, (k + 1) % 4]], band, run, [(0.0, top)], flip=True)
            self.form.harden(ids[0].tolist(), closed=False)
            self.form.harden(ids[1].tolist(), closed=False)
        if caps:
            self.face(part, band, ring[0][::-1], along=frames[0][0])
            self.face(part, band, ring[-1], along=frames[-1][0])

    def round(self, part: str, band: str, path, radius, *, sides: int = 8, caps: bool = True, up=None) -> None:
        """A spar, a rope, a pipe. ``radius`` is a number, one a point, or ``f(0..1)``. A thin one
        shows the whole band once round; on a thick one each side has the band to itself."""
        path = np.asarray(path, float)
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        r = np.array([radius(x / run[-1]) for x in run]) if callable(radius) else np.broadcast_to(np.asarray(radius, float), len(path))
        q = (np.arange(sides + 1) + 0.5) * math.tau / sides
        frames = frames_along(path, up)
        ring = np.array([[p + a * (math.cos(x) * side + math.sin(x) * over) for x in q[:-1]] for p, a, (side, over, _) in zip(path, r, frames)])
        full, start = self.sheet[band].height, self._start()
        once = float(max(r)) * math.tau < 2.5 * full
        # On a thick one every side is another length of the band: laid side by side they would mirror, like an ink blot.
        shift = [0.0 if once else (j * 0.381966 % 1.0) * self.sheet.metres for j in range(sides)]
        ids = [[self.form.point(x, part) for x in row] for row in ring]
        for i in range(len(path) - 1):
            for j in range(sides):
                k = (j + 1) % sides
                a, b = (full * j / sides, full * (j + 1) / sides) if once else (0.0, full)[:: 1 if j % 2 == 0 else -1]
                self.form.face([ids[i][j], ids[i][k], ids[i + 1][k], ids[i + 1][j]], part, "trim", "trim",
                               [self.uv(band, start + shift[j] + run[p], q) for p, q in ((i, a), (i, b), (i + 1, b), (i + 1, a))])
        if caps:
            for row, end, on in ((ids[0][::-1], r[0], ring[0][::-1]), (ids[-1], r[-1], ring[-1])):
                if end > 1e-4:
                    self.face(part, band, on)
                    self.form.harden(row)

    def turn(self, part: str, band, profile, *, sides: int = 12, at=(0, 0, 0), axis=(0, 0, 1), crease: float = CREASE, inward: bool = False) -> None:
        """Turned on a lathe: ``profile`` is (radius, height) going up the outside. ``band`` may be a
        list, one for each step of the profile."""
        prof, at, axis = np.asarray(profile, float), np.asarray(at, float), _unit(axis)
        side = _unit(np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))]))
        other = np.cross(axis, side)
        q = np.arange(sides) * math.tau / sides
        spokes = np.cos(q)[:, None] * side + np.sin(q)[:, None] * other
        ids = [[self.form.point(at + axis * z + r * x, part) for x in spokes] if r > 1e-6 else [self.form.point(at + axis * z, part)] * sides for r, z in prof]
        lean = np.degrees(np.arctan2(*np.diff(prof, axis=0).T))
        round_ = float(prof[:, 0].max()) * math.tau
        for i, ((r0, z0), (r1, z1)) in enumerate(zip(prof, prof[1:])):
            on = band if isinstance(band, str) else band[i]
            full, slant = self.sheet[on].height, math.hypot(r1 - r0, z1 - z0)
            rise = min(slant, full)
            for j in range(sides):
                k = (j + 1) % sides
                corners = [ids[i][j], ids[i][k], ids[i + 1][k], ids[i + 1][j]]
                if slant > full * 1.5:                      # too long to be shown round: along it, each side having the band
                    a, b = (0.0, min(full, round_ / sides))[:: 1 if j % 2 == 0 else -1]
                    uv = [self.uv(on, z0, a), self.uv(on, z0, b), self.uv(on, z0 + slant, b), self.uv(on, z0 + slant, a)]
                else:
                    uv = [self.uv(on, round_ * step / sides, h) for step, h in ((j, 0), (j + 1, 0), (j + 1, rise), (j, rise))]
                self.form.face(corners, part, "trim", "trim", uv)
            if i and abs((lean[i] - lean[i - 1] + 180) % 360 - 180) > crease and prof[i, 0] > 1e-6:
                self.form.harden(ids[i])
        if inward:
            self.form.inward.add(part)

    def box(self, part: str, band: str, at, size, *, axes=((1, 0, 0), (0, 1, 0), (0, 0, 1)), skip=()) -> None:
        """A block, its grain along its longest side. ``skip`` names faces to leave out: ``+x -x +y -y +z -z``."""
        half, frame, at = np.asarray(size, float) / 2, np.asarray([_unit(a) for a in axes]), np.asarray(at, float)
        for k in range(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            for sign in (1, -1):
                if ("+-"[sign < 0] + "xyz"[k]) in skip:
                    continue
                signs = [(-1, -1), (1, -1), (1, 1), (-1, 1)][::sign]
                corners = [at + frame[k] * half[k] * sign + frame[a] * half[a] * x + frame[b] * half[b] * y for x, y in signs]
                self.face(part, band, corners, along=frame[a] if half[a] >= half[b] else frame[b])

    def plate(self, part: str, band: str, outline, thick: float, *, at=(0, 0, 0), u=(1, 0, 0), v=(0, 0, 1), rim: str | None = None, smooth: float = 30.0) -> None:
        """Sawn from a board: a flat ``outline`` of (x, y) laid on ``u`` and ``v``, ``thick`` through
        its middle, any shape that does not cross itself. Its edge shades smooth where it bends
        less than ``smooth`` degrees. Needs Blender's tessellator."""
        from mathutils.geometry import tessellate_polygon

        flat = np.asarray(outline, float)
        if np.sum(flat[:, 0] * np.roll(flat[:, 1], -1) - np.roll(flat[:, 0], -1) * flat[:, 1]) < 0:
            flat = flat[::-1]
        at, u, v = np.asarray(at, float), _unit(u), _unit(v)
        through = np.cross(u, v)
        full, start = self.sheet[band].height, self._start()
        # The grain runs along ``u``, unless the board is far taller than its band and narrower than it is tall.
        wide, high = np.ptp(flat, axis=0)
        s, t = (flat[:, 1], -flat[:, 0]) if high > full * 1.25 and high > wide else (flat[:, 0], flat[:, 1])
        low, deep = t.min(), max(float(np.ptp(t)), 1e-9)
        tall = min(1.0, full / deep)
        spread = [at + u * x + v * y for x, y in flat]
        triangles = tessellate_polygon([[(x, y, 0.0) for x, y in flat]])
        for sign in (1, -1):
            ids = [self.form.point(p + through * sign * thick / 2, part) for p in spread]
            for tri in triangles:
                a, b, c = (flat[i] for i in tri)
                turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if abs(turn) < 1e-9:
                    continue
                tri = tri if (turn > 0) == (sign > 0) else tri[::-1]
                self.form.face([ids[i] for i in tri], part, "trim", "trim", [self.uv(band, start + s[i], (t[i] - low) * tall) for i in tri])
        n, rim = len(flat), rim or band
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([flat, flat[:1]]), axis=0), axis=1))]) + start
        edge = [[self.form.point(p - through * thick / 2, part), self.form.point(p + through * thick / 2, part)] for p in spread]
        for i in range(n):
            j, h = (i + 1) % n, min(thick, self.sheet[rim].height)
            self.form.face([edge[i][0], edge[j][0], edge[j][1], edge[i][1]], part, "trim", "trim",
                           [self.uv(rim, run[i], 0), self.uv(rim, run[i + 1], 0), self.uv(rim, run[i + 1], h), self.uv(rim, run[i], h)])
            before, after = flat[i] - flat[i - 1], flat[j] - flat[i]
            bend = abs(math.degrees(math.atan2(before[0] * after[1] - before[1] * after[0], before @ after)))
            if bend > smooth:
                self.form.harden(edge[i], closed=False)
