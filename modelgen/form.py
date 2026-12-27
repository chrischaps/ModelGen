"""Form — geometry that knows its own names.

A :class:`Form` is a surface laid out from measurements before it is a Blender
mesh. Every vertex is made at a *station* along a named part and a place
*around* it, so nothing has to be found again afterwards: the UVs, the seams,
the hard edges, the material regions, the bone weights and the lighter levels of
detail are all read off the same numbers that placed the points.

    form = Form("Lantern")
    tank = form.lathe("tank", [(0.060, 0.0), (0.066, 0.02), (0.030, 0.06)], sides=20, region="enamel")
    form.disc("tank_base", tank.ring(0), region="enamel", facing=(0, 0, -1))
    form.tube("bail", arch(...), radius=0.003, sides=6, region="steel")
    layout = form.pack(size=512)            # one chart per part, texel density even
    obj = form.build(materials, layout)

Building it again with fewer sides gives a lighter level that wears the *same*
texture: a chart is addressed in fractions of its part, not in vertices.

Why this does not go through ``bpy.ops``: an operator returns a selection, not
names, and re-finding "the ring at the elbow" by coordinates is where a
generated model goes wrong. Blender still does what it is best at (bevels,
booleans, decimation, baking, export) on the object :meth:`Form.build` returns.
See "Named geometry" in CLAUDE.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

CREASE = 38.0   # degrees between two bands of a profile before the edge is hard


# --- Small geometry ---------------------------------------------------------------


def arc(center, radius: float, start: float, stop: float, steps: int, *, u=(1, 0, 0), v=(0, 0, 1)) -> np.ndarray:
    """``steps + 1`` points on a circle in the plane of ``u`` and ``v`` (degrees from ``u``)."""
    t = np.radians(np.linspace(start, stop, steps + 1))[:, None]
    return np.asarray(center, float) + radius * (np.cos(t) * np.asarray(u, float) + np.sin(t) * np.asarray(v, float))


def smooth_path(points, steps: int) -> np.ndarray:
    """A Catmull-Rom curve through ``points``, ``steps`` segments, evenly spaced by length."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    fine = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    fine = np.vstack(fine + [p[-2:-1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    want = np.linspace(0, s[-1], steps + 1)
    return np.stack([np.interp(want, s, fine[:, k]) for k in range(3)], axis=1)


def keep_shape(points, tolerance: float) -> list[int]:
    """Which points of a polyline to keep so it stays within ``tolerance`` metres of
    itself (Douglas-Peucker): how a profile sheds stations for a lighter level."""
    p = np.asarray(points, float)
    keep = {0, len(p) - 1}
    spans = [(0, len(p) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        ab = p[b] - p[a]
        t = np.clip((p[a + 1: b] - p[a]) @ ab / max(ab @ ab, 1e-18), 0, 1)
        off = np.linalg.norm(p[a] + t[:, None] * ab - p[a + 1: b], axis=1)
        k = int(off.argmax())
        if off[k] > tolerance:
            keep.add(a + 1 + k)
            spans += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def bent_path(points, tolerance: float) -> np.ndarray:
    """A smooth curve through ``points`` cut only where it bends: straight runs cost
    one segment, and no segment strays more than ``tolerance`` metres."""
    fine = smooth_path(points, 160)
    return fine[keep_shape(fine, tolerance)]


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def frames_along(path: np.ndarray, up=None, *, closed: bool = False) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A (side, up, tangent) frame at each point, carried along without twist."""
    n = len(path)
    if closed:
        tangents = [_unit(path[(i + 1) % n] - path[i - 1]) for i in range(n)]
    else:
        tangents = [_unit(path[min(i + 1, n - 1)] - path[max(i - 1, 0)]) for i in range(n)]
    ref = _unit(up) if up is not None else np.eye(3)[int(np.argmin(np.abs(tangents[0])))]
    if abs(ref @ tangents[0]) > 0.999:                    # up is the way it sets off: no frame can stand on that
        ref = np.eye(3)[int(np.argmin(np.abs(tangents[0])))]
    normal = _unit(ref - tangents[0] * (ref @ tangents[0]))
    out = []
    for t in tangents:
        normal = _unit(normal - t * (normal @ t))
        out.append((np.cross(normal, t), normal, t))
    return out


# --- What a Form is made of ---------------------------------------------------------


@dataclass
class Chart:
    """One flat piece of the texture: a part's own rectangle, sized in metres."""

    name: str
    width: float
    height: float
    density: float = 1.0


@dataclass
class Face:
    verts: tuple[int, ...]
    part: str
    region: str
    chart: str
    uv: tuple[tuple[float, float], ...]   # fractions of the chart


@dataclass
class Grid:
    """A part laid out as stations (rows) by places around (columns).
    ``ids[i, j]`` is a vertex of the form; row ``i`` is a ring."""

    part: str
    ids: np.ndarray
    wrap: bool

    def ring(self, i: int) -> list[int]:
        return [int(v) for v in self.ids[i]]

    def column(self, j: int) -> list[int]:
        return [int(v) for v in self.ids[:, j]]


@dataclass
class Layout:
    """Where each chart sits in the texture: name -> (x, y, w, h, turned), in 0..1."""

    rects: dict[str, tuple[float, float, float, float, bool]]
    size: int
    texels_per_metre: float
    fill: float

    def place(self, chart: str, u: float, v: float) -> tuple[float, float]:
        x, y, w, h, turned = self.rects[chart]
        return (x + v * w, y + u * h) if turned else (x + u * w, y + v * h)


class FormError(ValueError):
    """The surface is not one an engine should be handed."""


@dataclass
class Form:
    name: str
    points: list[np.ndarray] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)
    charts: dict[str, Chart] = field(default_factory=dict)
    hard: set[tuple[int, int]] = field(default_factory=set)
    looks: list[tuple[set[int], dict[int, np.ndarray]]] = field(default_factory=list)
    part_of: list[str] = field(default_factory=list)
    station: list[float] = field(default_factory=list)
    around: list[float] = field(default_factory=list)
    weights: dict[int, dict[str, float]] = field(default_factory=dict)
    grids: dict[str, Grid] = field(default_factory=dict)
    inward: set[str] = field(default_factory=set)          # parts seen from inside: a cabin's walls, a gun's bore

    # --- points and faces ------------------------------------------------------

    def point(self, co, part: str, station: float = 0.0, around: float = 0.0) -> int:
        self.points.append(np.asarray(co, float))
        self.part_of.append(part)
        self.station.append(float(station))
        self.around.append(float(around))
        return len(self.points) - 1

    def face(self, verts, part: str, region: str, chart: str, uv) -> None:
        """Add a face, dropping corners that repeat (the pole of a lathe)."""
        kept = [(v, t) for k, (v, t) in enumerate(zip(verts, uv)) if v != verts[k - 1]]
        if len({v for v, _ in kept}) < 3:
            return
        self.faces.append(Face(tuple(v for v, _ in kept), part, region, chart, tuple(t for _, t in kept)))

    def harden(self, ring, *, closed: bool = True) -> None:
        """Mark the edges along ``ring`` hard: the shading breaks there."""
        ring = list(ring)
        for a, b in zip(ring, ring[1:] + (ring[:1] if closed else [])):
            if a != b:
                self.hard.add((min(a, b), max(a, b)))

    def look(self, within, toward: dict) -> None:
        """Say which way the skin is shaded, on faces whose corners are all in ``within``:
        ``toward`` maps a vertex to its normal. For skin that is folded away at rest and
        unrolls when it moves (an eyelid): its own normal is the fold's, and goes with it.
        Told and untold faces only differ across a hard edge; without one they blend."""
        self.looks.append((set(within), {v: _unit(np.asarray(d, float)) for v, d in toward.items()}))

    def chart(self, name: str, width: float, height: float, density: float = 1.0) -> str:
        """Declare a chart. Repeated parts may share one: same name, same texels."""
        old = self.charts.get(name)
        if old is None:
            self.charts[name] = Chart(name, max(width, 1e-6), max(height, 1e-6), density)
        else:
            old.width, old.height = max(old.width, width), max(old.height, height)
        return name

    # --- surfaces --------------------------------------------------------------

    def grid(self, part: str, rows, *, region, wrap: bool = False, chart: str | None = None, density: float = 1.0,
             flip: bool = False, first=None, last=None, hard_rows=(), stations=None, evenly: bool = False, fold: int | None = None) -> Grid:
        """Lay a surface over ``rows`` (stations x around x 3). ``wrap`` closes it
        around. ``first`` / ``last`` reuse an existing ring's vertices, which is how
        two parts become one skin. ``region`` is a name or ``f(i, j) -> name``.
        ``region`` may return None to leave that face out: a hole, whose edge
        another part can then grow from.
        ``stations`` gives each row's place along the part (0..1) when the rows
        are a thinned copy of a finer part whose texture they must keep.
        Its width in the texture is shared out as its widest row is; ``evenly`` gives each
        column what it needs at its widest, for columns that are drawn together in places.
        ``fold`` is the row at which the surface turns back to line itself. A bent face and the one
        behind it are then cut along the same diagonal, the one that stands out: cut along
        different ones, a thin lining comes through.

        Seen from outside, places around run anticlockwise about the direction
        the stations travel; ``flip`` turns the surface inside out."""
        if part in self.grids:
            raise FormError(f"{part}: there is one already")
        rows = np.asarray(rows, float)
        m, n = rows.shape[:2]
        given = {0: first, m - 1: last}
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=2).max(axis=1))])
        ring = np.concatenate([rows, rows[:, :1]], axis=1) if wrap else rows
        steps = np.linalg.norm(np.diff(ring, axis=1), axis=2)
        widest = int(np.argmax(steps.sum(axis=1)))
        across = np.concatenate([[0.0], np.cumsum(steps.max(axis=0) if evenly else steps[widest])])
        width, height = float(across[-1]), float(along[-1])
        us, vs = across / max(width, 1e-12), along / max(height, 1e-12)
        if stations is not None:
            vs = np.asarray(stations, float)

        ids = np.empty((m, n), int)
        for i in range(m):
            reuse = given.get(i)
            if reuse is not None:
                if len(reuse) != n:
                    raise FormError(f"{part}: a ring of {len(reuse)} cannot meet a ring of {n}")
                ids[i] = reuse
                continue
            pole = n > 1 and np.ptp(rows[i], axis=0).max() < 1e-9
            for j in range(n):
                ids[i, j] = ids[i, 0] if pole and j else self.point(rows[i, j], part, vs[i], us[j])
        name = self.chart(chart or part, width, height, density)

        def cut(i: int, j: int, k: int) -> int | None:
            """Which corner of the face the cut starts from, 0 or 1, if it has a face behind it."""
            back = None if fold is None else 2 * fold - 1 - i
            if back is None or not 0 <= back < m - 1:
                return None
            a, b = min(i, back), max(i, back)
            outer, behind = rows[[a, a, a + 1, a + 1], [j, k, k, j]], rows[[b, b, b + 1, b + 1], [j, k, k, j]]
            out = outer.mean(axis=0) - behind.mean(axis=0)
            first = int((outer[1] + outer[3] - outer[0] - outer[2]) @ out > 0)
            return first if i == a else 1 - first

        for i in range(m - 1):
            for j in range(n if wrap else n - 1):
                k = (j + 1) % n
                corners = [ids[i, j], ids[i, k], ids[i + 1, k], ids[i + 1, j]]
                mid = (us[j] + us[j + 1]) / 2
                uv = [(us[j], vs[i]), (us[j + 1], vs[i]), (us[j + 1], vs[i + 1]), (us[j], vs[i + 1])]
                if corners[0] == corners[1]:
                    uv[0] = uv[1] = (mid, vs[i])
                if corners[2] == corners[3]:
                    uv[2] = uv[3] = (mid, vs[i + 1])
                if flip:
                    corners.reverse()
                    uv.reverse()
                wears = region(i, j) if callable(region) else region
                if wears is None:
                    continue
                corners, first = [int(c) for c in corners], cut(i, j, k)
                if first is None:
                    self.face(corners, part, wears, name, uv)
                    continue
                a = 1 - first if flip else first                                # turned over, corner 0 is corner 3 and corner 1 is corner 2
                for three in ((a, a + 1, (a + 2) % 4), (a, (a + 2) % 4, (a + 3) % 4)):
                    self.face([corners[c] for c in three], part, wears, name, [uv[c] for c in three])
        out = self.grids[part] = Grid(part, ids, wrap)
        for i in hard_rows:
            self.harden(out.ring(i), closed=wrap)
        return out

    def lathe(self, part: str, profile, *, sides: int, region, center=(0, 0, 0), axis=(0, 0, 1), start: float = 0.0,
              crease: float = CREASE, flip: bool = False, tolerance: float = 0.0, **grid) -> Grid:
        """Turn ``profile`` (radius, height) about ``axis``. Corners sharper than
        ``crease`` degrees shade hard. Going *up* the profile the surface faces
        outward; an inner wall comes back down, so one profile can fold over a lip.
        ``tolerance`` drops stations the silhouette will not miss."""
        prof = np.asarray(profile, float)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
        kept = keep_shape(prof, tolerance) if tolerance > 0 else list(range(len(prof)))
        prof, s = prof[kept], s[kept] / s[-1]
        axis = _unit(axis)
        side = _unit(np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))]))
        if abs(axis[2]) > 0.999:
            side = np.array([0.0, -1.0, 0.0])
        other = np.cross(axis, side)
        t = math.radians(start) + np.arange(sides) * 2 * math.pi / sides
        spokes = np.cos(t)[:, None] * side + np.sin(t)[:, None] * other
        rows = np.asarray(center, float) + prof[:, :1, None] * spokes[None] + prof[:, 1:, None] * axis
        turn = np.degrees(np.arctan2(*np.diff(prof, axis=0).T))
        bend = np.abs((np.diff(turn) + 180) % 360 - 180)
        hard = [i + 1 for i, b in enumerate(bend) if b > crease]
        return self.grid(part, rows, region=region, wrap=True, flip=flip, hard_rows=hard, stations=s, **grid)

    def tube(self, part: str, path, *, radius, sides: int, region, up=None, closed: bool = False, caps: bool = True,
             flatten: float = 1.0, **grid) -> Grid:
        """Sweep a ``sides``-gon along ``path``. ``radius`` is a number or one per
        point; ``flatten`` squashes the section along its up direction."""
        path = np.asarray(path, float)
        radii = np.broadcast_to(np.asarray(radius, float), (len(path),))
        t = np.arange(sides) * 2 * math.pi / sides + math.pi / sides
        rows = [p + r * (np.cos(t)[:, None] * s + flatten * np.sin(t)[:, None] * u)
                for p, r, (s, u, _t) in zip(path, radii, frames_along(path, up, closed=closed))]
        if closed:
            rows.append(rows[0])
            out = self.grid(part, rows, region=region, wrap=True, flip=False, **grid)
            swap = dict(zip(out.ring(-1), out.ring(0)))
            self._merge(swap)
            out.ids[-1] = out.ids[0]
            return out
        out = self.grid(part, rows, region=region, wrap=True, **grid)
        if caps:
            tang = frames_along(path, up)
            chart = grid.get("chart") or part
            self.disc(f"{part}_start", out.ring(0), region=region, facing=-tang[0][2], chart=f"{chart}_end")
            self.disc(f"{part}_end", out.ring(-1), region=region, facing=tang[-1][2], chart=f"{chart}_end")
        return out

    def disc(self, part: str, ring, *, region: str, facing, chart: str | None = None, density: float = 1.0,
             hard: bool = True) -> None:
        """Close a ring of vertices with a flat fan-free face strip (quads across,
        so no needle triangles meet in the middle)."""
        ring = [int(v) for v in ring]
        pts = np.array([self.points[v] for v in ring])
        facing = _unit(facing)
        area = sum(np.cross(pts[i] - pts[0], pts[(i + 1) % len(pts)] - pts[0]) for i in range(len(pts)))
        if area @ facing < 0:
            ring.reverse()
            pts = pts[::-1]
        u = _unit(pts[0] - pts.mean(axis=0))
        v = np.cross(facing, u)
        flat = np.stack([pts @ u, pts @ v], axis=1)
        lo, size = flat.min(axis=0), np.ptp(flat, axis=0)
        flat = (flat - lo) / np.maximum(size, 1e-12)
        name = self.chart(chart or part, float(size[0]), float(size[1]), density)
        i, j = 0, len(ring) - 1
        while j - i > 1:
            corners = [i, i + 1, j - 1, j] if j - i > 2 else [i, i + 1, j]
            self.face([ring[c] for c in corners], part, region, name, [tuple(flat[c]) for c in corners])
            i, j = i + 1, j - 1
        if hard:
            self.harden(ring)

    def box(self, part: str, size, *, region: str, center=(0, 0, 0), chamfer: float = 0.0, density: float = 1.0,
            axes=((1, 0, 0), (0, 1, 0), (0, 0, 1)), skip=()) -> None:
        """A block. ``chamfer`` cuts its twelve edges (one flat face each, the
        cheapest highlight there is); ``skip`` names faces to leave out:
        ``+x -x +y -y +z -z``."""
        half = np.asarray(size, float) / 2
        frame = np.asarray([_unit(a) for a in axes])
        center = np.asarray(center, float)
        c = min(chamfer, half.min() * 0.98)
        names = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}
        made: dict[tuple[int, ...], int] = {}

        def corner(signs, face_axis):
            key = (*signs, face_axis if c > 0 else -1)
            if key not in made:
                local = np.array([signs[k] * (half[k] - (c if c > 0 and k != face_axis else 0.0)) for k in range(3)])
                made[key] = self.point(center + local @ frame, part)
            return made[key]

        for label, (k, s) in names.items():
            if label in skip:
                continue
            a, b = (k + 1) % 3, (k + 2) % 3
            order = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if s > 0 else [(-1, -1), (-1, 1), (1, 1), (1, -1)]
            corners = []
            for sa, sb in order:
                signs = [0, 0, 0]
                signs[k], signs[a], signs[b] = s, sa, sb
                corners.append((corner(tuple(signs), k), ((sa + 1) / 2, (sb + 1) / 2)))
            ring = [v for v, _ in corners]
            chart = self.chart(f"{part}{label}", 2 * half[a], 2 * half[b], density)
            self.face(ring, part, region, chart, [uv for _, uv in corners])
            self.harden(ring)
        if c <= 0:
            return
        if skip:
            raise FormError(f"{part}: a chamfered box keeps all its faces")
        length = c * math.sqrt(2)
        for k in range(3):                       # four chamfers along each axis
            a, b = (k + 1) % 3, (k + 2) % 3
            for sa, sb in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                def at(sk, axis_):
                    signs = [0, 0, 0]
                    signs[k], signs[a], signs[b] = sk, sa, sb
                    return corner(tuple(signs), axis_)
                quad = [at(-1, a), at(1, a), at(1, b), at(-1, b)]
                chart = self.chart(f"{part}_edge", 2 * half[k], length, density)
                self._outward(quad, center, part, region, chart, [(0, 0), (1, 0), (1, 1), (0, 1)])
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    tri = [corner((sx, sy, sz), k) for k in range(3)]
                    chart = self.chart(f"{part}_corner", length, length, density)
                    self._outward(tri, center, part, region, chart, [(0, 0), (1, 0), (0.5, 1)])

    def _outward(self, verts, center, part, region, chart, uv) -> None:
        p = [self.points[v] for v in verts]
        if np.cross(p[1] - p[0], p[2] - p[0]) @ (np.mean(p, axis=0) - center) < 0:
            verts, uv = list(verts)[::-1], list(uv)[::-1]
        self.face(verts, part, region, chart, uv)

    def _merge(self, swap: dict[int, int]) -> None:
        for face in self.faces:
            face.verts = tuple(swap.get(v, v) for v in face.verts)
        self.hard = {tuple(sorted((swap.get(a, a), swap.get(b, b)))) for a, b in self.hard}
        self.looks = [({swap.get(v, v) for v in within}, {swap.get(v, v): d for v, d in toward.items()}) for within, toward in self.looks]

    # --- questions ----------------------------------------------------------------

    @property
    def triangles(self) -> int:
        return sum(len(f.verts) - 2 for f in self.faces)

    @property
    def regions(self) -> list[str]:
        return list(dict.fromkeys(f.region for f in self.faces))

    def triangles_by_part(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.faces:
            out[f.part] = out.get(f.part, 0) + len(f.verts) - 2
        return out

    def problems(self) -> list[str]:
        """What is wrong with the surface: points that are nowhere, faces of no area, an edge with three
        faces, neighbours that face opposite ways, a whole part that is inside out
        (Blender draws both sides of a face and hides this; an engine does not)."""
        out = [f"{part}: a point that is not a number" for part in dict.fromkeys(self.part_of[i] for i in np.flatnonzero(~np.isfinite(np.array(self.points).reshape(-1, 3)).all(axis=1)))]
        if out:
            return out
        used: set[int] = set()
        edges: dict[tuple[int, int], list[tuple[bool, str]]] = {}
        for f in self.faces:
            used.update(f.verts)
            p = [self.points[v] for v in f.verts]
            area = np.linalg.norm(sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))) / 2
            if area < 1e-10:
                out.append(f"{f.part}: a face with no area")
            for a, b in zip(f.verts, f.verts[1:] + f.verts[:1]):
                edges.setdefault((min(a, b), max(a, b)), []).append((a < b, f.part))
        for (a, b), sides in edges.items():
            if len(sides) > 2:
                out.append(f"{sides[0][1]}: an edge shared by {len(sides)} faces")
            elif len(sides) == 2 and sides[0][0] == sides[1][0]:
                out.append(f"{sides[0][1]} / {sides[1][1]}: neighbouring faces point opposite ways")
        shells: dict[str, list] = {}
        for f in self.faces:
            shells.setdefault(f.part, []).append(np.array([self.points[v] for v in f.verts]))
        for part, shell in shells.items():
            normals = np.array([sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1)) / 2 for p in shell])
            centres = np.array([p.mean(axis=0) for p in shell])
            area = np.linalg.norm(normals, axis=1)
            offset = centres - np.average(centres, axis=0, weights=area + 1e-15)
            outward = np.einsum("ij,ij->", normals, offset) / max((area * np.linalg.norm(offset, axis=1)).sum(), 1e-15)
            if (-outward if part in self.inward else outward) < -0.2:
                out.append(f"{part}: inside out")
        return list(dict.fromkeys(out))

    def only(self, regions) -> "Form":
        """The same form with only the faces of these regions."""
        regions = set(regions)
        return replace(self, faces=[f for f in self.faces if f.region in regions])

    def pieces(self, parts, name: str | None = None) -> "Form":
        """The same form with only the faces of these named parts: a collider, or a far level."""
        parts = set(parts)
        missing = parts - {f.part for f in self.faces}
        if missing:
            raise FormError(f"{self.name} has no {', '.join(sorted(missing))}")
        return replace(self, name=name or self.name, faces=[f for f in self.faces if f.part in parts])

    # --- texture layout -------------------------------------------------------------

    def pack(self, size: int, *, margin: int = 4, loose=()) -> Layout:
        """Give every chart its rectangle in a ``size`` texture, all at one texel
        density (times each chart's own ``density``), as large as will fit. Charts
        used only by the ``loose`` regions (glass, a tiling material) take no room:
        each spans the whole square of its own texture."""
        gap = margin / size
        packed = {f.chart for f in self.faces if f.region not in loose}
        free = {f.chart: (0.0, 0.0, 1.0, 1.0, False) for f in self.faces if f.chart not in packed}
        charts = sorted((c for c in self.charts.values() if c.name in packed), key=lambda c: -max(c.width, c.height) * c.density)
        lo, hi = 0.0, 1.0 / max(min(c.width, c.height) * c.density for c in charts)
        best = None
        for _ in range(26):
            mid = (lo + hi) / 2
            rects = _shelve(charts, mid, gap)
            if rects is None:
                hi = mid
            else:
                lo, best = mid, rects
        if best is None:
            raise FormError("the charts do not fit")
        fill = sum(r[2] * r[3] for r in best.values())
        return Layout({**best, **free}, size, lo * size, fill)

    # --- into Blender ----------------------------------------------------------------

    def build(self, materials: dict, layout: Layout | None = None, *, name: str | None = None, aside=()):
        """Make the mesh object. ``materials`` maps region names to materials (several
        regions may share one). Parts named in ``aside`` have their UVs moved one
        whole square over: the texture repeats, so nothing changes to look at, and a
        bake writes the other half of a mirrored pair once. Raises :class:`FormError` if the surface is unsound."""
        import bpy

        bad = self.problems()
        if bad:
            raise FormError(f"{self.name}: " + "; ".join(bad[:6]))
        used = sorted({v for f in self.faces for v in f.verts})
        new = {v: i for i, v in enumerate(used)}
        name = name or self.name
        mesh = bpy.data.meshes.new(name)
        # Raw data on purpose: the names each vertex carries would not survive an operator.
        mesh.from_pydata([tuple(self.points[v]) for v in used], [], [tuple(new[v] for v in f.verts) for f in self.faces])
        slots = list(dict.fromkeys(materials[f.region] for f in self.faces))
        for mat in slots:
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", [slots.index(materials[f.region]) for f in self.faces])
        mesh.polygons.foreach_set("use_smooth", [True] * len(self.faces))
        if layout is not None:
            uv = mesh.uv_layers.new(name="UVMap")
            aside = set(aside)
            flat = []
            for f in self.faces:
                over = 1.0 if f.part in aside else 0.0
                for t in f.uv:
                    u, v = layout.place(f.chart, *t)
                    flat += (u + over, v)
            uv.data.foreach_set("uv", flat)
        hard = {tuple(sorted((new[a], new[b]))) for a, b in self.hard if a in new and b in new}
        for edge in mesh.edges:
            edge.use_edge_sharp = tuple(sorted(edge.vertices)) in hard
        if self.looks:
            told = []          # a zero stands for the surface's own
            for f in self.faces:
                here = {v: d for within, toward in self.looks if within.issuperset(f.verts) for v, d in toward.items()}
                told += [tuple(here.get(v, (0.0, 0.0, 0.0))) for v in f.verts]
            mesh.normals_split_custom_set(told)
        for key, values in (("station", self.station), ("around", self.around)):
            mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", [values[v] for v in used])
        # The same two numbers per corner, where a part that closes on itself runs on to
        # 1 instead of jumping back to 0: what paint reads (Painter.along).
        mesh.attributes.new("place", "FLOAT_VECTOR", "CORNER").data.foreach_set(
            "vector", [c for f in self.faces for u, v in f.uv for c in (u, v, 0.0)])
        parts = list(dict.fromkeys(self.part_of[v] for v in used))
        mesh.attributes.new("part", "INT", "POINT").data.foreach_set("value", [parts.index(self.part_of[v]) for v in used])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        obj["parts"] = parts
        bpy.context.scene.collection.objects.link(obj)
        groups: dict[str, object] = {}
        for v, bones in self.weights.items():
            if v in new:
                for bone, w in bones.items():
                    group = groups.get(bone) or groups.setdefault(bone, obj.vertex_groups.new(name=bone))
                    group.add([new[v]], w, "REPLACE")
        return obj


def _shelve(charts, scale: float, gap: float):
    """Pack by skyline: each chart goes where its top edge ends lowest, lying down
    or stood up. ``None`` when they do not fit the unit square."""
    sky = [(0.0, 0.0, 1.0)]            # (x, height, width) from left to right
    rects = {}
    for c in charts:
        w0, h0 = c.width * scale * c.density, c.height * scale * c.density
        best = None
        for turned, w, h in ((False, w0 + gap, h0 + gap), (True, h0 + gap, w0 + gap)):
            for i, (x, _y, _w) in enumerate(sky):
                if x + w > 1.0 + 1e-9:
                    break
                y, right, k = 0.0, x + w, i
                while k < len(sky) and sky[k][0] < right - 1e-12:
                    y = max(y, sky[k][1])
                    k += 1
                if y + h <= 1.0 + 1e-9 and (best is None or (y + h, x) < best[:2]):
                    best = (y + h, x, y, w, h, turned)
        if best is None:
            return None
        top, x, y, w, h, turned = best
        rects[c.name] = (x + gap / 2, y + gap / 2, w - gap, h - gap, turned)
        after = []
        for sx, sy, sw in sky:
            left, right = max(sx, 0.0), sx + sw
            if right <= x + 1e-12 or left >= x + w - 1e-12:
                after.append((sx, sy, sw))
                continue
            if left < x:
                after.append((left, sy, x - left))
            if right > x + w:
                after.append((x + w, sy, right - x - w))
        sky = sorted(after + [(x, top, w)])
    return rects