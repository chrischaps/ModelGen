"""Kit - pieces on a grid, the sheet they share, and whether they meet.

A layout is a list of :class:`Place`: which piece, where, and how many quarter turns.
It ships as **one file**: a node for each place and one mesh for each kind of piece.
Flint keeps textures by asset, so a file per piece would load the sheet once a
piece; in one file it is loaded once, and copies of a mesh are drawn together.

:func:`gaps` is the test every kit needs: it follows each open edge in a layout
and reports the ones nothing meets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modelgen.asset import AssetSpec
from modelgen.form import Form
from modelgen.trim import SHEET_LAYOUT, write_sheet


@dataclass(frozen=True)
class Place:
    piece: str
    x: float
    y: float
    turns: float = 0            # quarter turns, anticlockwise from above
    z: float = 0.0

    def move(self, points) -> np.ndarray:
        q = self.turns * np.pi / 2
        c, s = np.cos(q), np.sin(q)
        return np.asarray(points, float) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + (self.x, self.y, self.z)


@dataclass(frozen=True)
class Gap:
    piece: str
    part: str
    at: tuple[float, float, float]
    width: float

    def __str__(self) -> str:
        return f"{self.piece} / {self.part} at ({', '.join(f'{c:.2f}' for c in self.at)}): {self.width * 1000:.0f} mm open"


def _open_edges(form: Form) -> list[tuple[str, np.ndarray, np.ndarray]]:
    seen: dict[tuple, list] = {}
    key = lambda p: tuple(np.round(p, 4) + 0.0)                                       # noqa: E731
    for f in form.faces:
        for a, b in zip(f.verts, f.verts[1:] + f.verts[:1]):
            p, q = form.points[a], form.points[b]
            seen.setdefault(tuple(sorted((key(p), key(q)))), []).append((f.part, p, q))
    return [v[0] for v in seen.values() if len(v) == 1]


def gaps(forms: dict[str, Form], places: list[Place], *, above: float = -1e9, allow: float = 0.001) -> list[Gap]:
    """Open edges that meet no other surface and can be seen: a wall's end buried in a
    pier is open too, and does no harm. ``above`` ignores what is lower than this (the
    foot of a wall under water). Needs Blender's BVH."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    points, polygons, owner = [], [], []
    for n, place in enumerate(places):
        form = forms[place.piece]
        base = len(points)
        points += [tuple(p) for p in place.move(form.points)]
        for k, f in enumerate(form.faces):
            polygons.append([v + base for v in f.verts])
            owner.append((n, k))
    tree = BVHTree.FromPolygons(points, polygons)
    turns = (np.arange(16) + 0.37) * np.pi / 8              # never straight down a seam
    looks = [Vector((np.cos(q) * c, np.sin(q) * c, s)) for c, s in ((0.999, 0.03), (0.87, 0.5), (0.5, 0.87)) for q in turns] + [Vector((0, 0, 1))]

    def seen(p) -> bool:
        return any(tree.ray_cast(Vector(p) + d * 0.002, d, 60.0)[0] is None for d in looks)

    found = []
    for n, place in enumerate(places):
        form = forms[place.piece]
        for part, a, b in _open_edges(form):
            a, b = place.move([a, b])
            worst, where = 0.0, a
            for t in (0.04, 0.27, 0.5, 0.73, 0.96):
                p = a + (b - a) * t
                if p[2] < above:
                    continue
                # Its own face touches it, of course; so ask what else is near.
                own = {k for k, f in enumerate(form.faces) if _on(place.move([form.points[v] for v in f.verts]), a, b)}
                near = [d for _c, _n, i, d in tree.find_nearest_range(Vector(p), 0.25) if owner[i][0] != n or owner[i][1] not in own]
                d = min(near, default=0.25)
                if d > max(worst, allow) and seen(p):
                    worst, where = d, p
            if worst > 0.0:
                found.append(Gap(place.piece, part, tuple(float(c) for c in where), float(worst)))
    return found


def _on(corners: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    return any(np.allclose(corners[i], a, atol=1e-5) and np.allclose(corners[(i + 1) % len(corners)], b, atol=1e-5)
               for i in range(len(corners)))


def ship_layout(spec: AssetSpec, forms: dict[str, Form], places: list[Place], maps: dict, out: str | Path, *, prefab: str | None = None,
                blend: bool = True):
    """Write a layout as one checked ``.glb``; returns a :class:`modelgen.ship.Shipped`."""
    import bpy

    from modelgen.bake import make_atlas_material
    from modelgen.export import export_gltf, save_blend
    from modelgen.gamecheck import check_asset
    from modelgen.ship import Shipped

    out, stem = Path(out), spec.name.lower()
    atlas = write_sheet(maps, out / f"{stem}_textures", spec.name)
    material = make_atlas_material(spec.name, atlas)
    first: dict[str, object] = {}
    placed = []
    for n, place in enumerate(places):
        if place.piece not in first:
            obj = first[place.piece] = forms[place.piece].build({"trim": material}, SHEET_LAYOUT, name=place.piece)
        else:
            obj = bpy.data.objects.new(f"{place.piece}_{n}", first[place.piece].data)       # one mesh, many places
            bpy.context.scene.collection.objects.link(obj)
        obj.location, obj.rotation_euler = (place.x, place.y, place.z), (0, 0, place.turns * np.pi / 2)
        placed.append(obj)
    if blend:
        save_blend(out / f"{stem}.blend")
    glb = export_gltf(out / f"{stem}.glb", glb=True)
    written = None
    if prefab is not None:
        written = out / f"{stem}.prefab.toml"
        written.write_text(prefab, encoding="utf-8")
    return Shipped(spec, glb, check_asset(glb, spec), placed, atlas, [], written)
