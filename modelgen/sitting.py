"""Sitting - somebody, ready to be drawn while they are still being decided.

A page that shapes a face needs the figure again several times a second, with no Blender in
the way. :func:`plan` is what never changes (triangles, regions, which slider reaches where) and is
asked for once; :func:`sit` is what does: where the points are, their flat colour, how much
light reaches into each hollow, and the lids part-way through a blink. The mesh is the one
that ships. Nothing here is a likeness of it.

How somebody is ``dress``-ed for looking at: ``worn`` with cap and beard, ``shaven`` with the cap
alone, ``bare`` with neither, which is how a shape is best judged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from modelgen.face import Face
from modelgen.form import Form
from modelgen.generators import keeper as K
from modelgen.head import CHIN, FORWARD_BY, Head, head_of

DRESSES = ("worn", "shaven", "bare")
SKINNED = ("head", "lids.R", "lids.L", "ear.R", "ear.L", "ear_in.R", "ear_in.L", "mouth", "mouth_in")      # what hollows darken
SOLE = (0.030, 0.026, 0.023)
WHITE = (0.78, 0.74, 0.68)


def dress_of(spec: K.KeeperSpec, bare: bool = False) -> str:
    return "bare" if bare else "worn" if spec.beard else "shaven"


def _head(form: Form, head: Head, dress: str) -> None:
    if dress == "bare":
        head.lay(form, 0)
        head.brows(form, 0)
    else:
        K._head(form, 0, head, dress == "worn")


@lru_cache(maxsize=1)
def _body() -> Form:
    """Everything below the head, before anybody's proportions. Only the collar's last ring asks whose neck it is round."""
    form = Form("body")
    K._trunk(form, 1, head_of(Face()))
    K._legs(form, 1)
    for tag, side in ((".R", 1), (".L", -1)):
        K._build_hand(form, tag, side, 0)
        K._boot(form, tag, side, 1)
    return form


def _points(spec: K.KeeperSpec, dress: str) -> np.ndarray:
    body, head, form = _body(), head_of(spec.face), Form("head")
    _head(form, head, dress)
    below = np.array(body.points)
    ring = body.grids["collar"].ids[-1]
    below[ring] = K.collar_end(head, 1)
    return spec.place(np.concatenate([below, np.array(form.points)]))


@dataclass
class Plan:
    """What everybody in one ``dress`` shares. A ``corner`` is a vertex as one side of a hard edge sees it, in
    one region: ``vertex[c]`` is the point it stands on and ``smooth[c]`` the group it is shaded with."""

    dress: str
    regions: list[str]
    triangles: np.ndarray          # (t, 3) corners
    vertex: np.ndarray
    smooth: np.ndarray
    region: np.ndarray
    points: int
    handles: list[tuple[str, int, int] | None]      # what to take hold of at each point
    skinned: np.ndarray            # points whose hollows are measured
    lids: np.ndarray               # points a blink moves


@lru_cache(maxsize=None)
def plan(dress: str) -> Plan:
    if dress not in DRESSES:
        raise ValueError(f"nobody is dressed {dress!r}; there are {', '.join(DRESSES)}")
    body, form = _body(), Form("head")
    _head(form, head_of(Face()), dress)
    shift = len(body.points)
    faces = [(f.verts, f.region) for f in body.faces] + [(tuple(v + shift for v in f.verts), f.region) for f in form.faces]
    hard = body.hard | {(a + shift, b + shift) for a, b in form.hard}
    total = shift + len(form.points)
    regions = list(dict.fromkeys(r for _, r in faces))

    # Round each vertex, faces are one smooth group as long as no hard edge stands between them.
    round_ = [dict() for _ in range(total)]                       # vertex -> {neighbour: faces that share the edge}
    for i, (verts, _) in enumerate(faces):
        for a, b in zip(verts, verts[1:] + verts[:1]):
            if (min(a, b), max(a, b)) not in hard:
                round_[a].setdefault(b, []).append(i)
                round_[b].setdefault(a, []).append(i)
    group: dict[tuple[int, int], int] = {}                        # (vertex, face) -> smooth group
    count = 0
    around: list[list[int]] = [[] for _ in range(total)]
    for i, (verts, _) in enumerate(faces):
        for v in verts:
            around[v].append(i)
    for v in range(total):
        left = set(around[v])
        while left:
            front = [left.pop()]
            while front:
                f = front.pop()
                group[v, f] = count
                for shared in round_[v].values():
                    if f in shared:
                        front += [o for o in shared if o in left]
                        left -= set(shared)
            count += 1
    corners: dict[tuple[int, int, int], int] = {}
    triangles = []
    for i, (verts, region) in enumerate(faces):
        ids = [corners.setdefault((v, group[v, i], regions.index(region)), len(corners)) for v in verts]
        triangles += [(ids[0], ids[k], ids[k + 1]) for k in range(1, len(ids) - 1)]
    vertex, smooth, region = np.array(list(corners)).T

    handles: list = [None] * total
    for part, grid in form.grids.items():
        for (i, j), v in np.ndenumerate(grid.ids):
            row = i + K.UNDER_CAP if part == "head" and dress != "bare" else i
            handles[int(v) + shift] = handles[int(v) + shift] or (part, int(row), int(j))
    skinned = sorted({v + shift for f in form.faces if f.part in SKINNED for v in f.verts})
    lids = np.concatenate([form.grids[f"lids{t}"].ids[1:].ravel() for t in (".R", ".L")]) + shift
    return Plan(dress, regions, np.array(triangles), vertex, smooth, region, total, handles, np.array(skinned), lids)


def _normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    out = np.stack([sum(np.bincount(triangles[:, k], face[:, q], len(points)) for k in range(3)) for q in range(3)], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _seen(light: np.ndarray) -> np.ndarray:
    """Amounts of light as 0..255 on a screen."""
    c = np.clip(light, 0, 1)
    return np.round(255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)).astype(np.uint8)


@lru_cache(maxsize=1)
def _lid_weights() -> tuple[tuple[str, ...], np.ndarray]:
    """How a blink takes hold of the lids: the same for everybody."""
    form, head = Form("lids"), head_of(Face())
    head.lay(form, 0)
    head.weigh(form, 0)
    ids = np.concatenate([form.grids[f"lids{t}"].ids[1:].ravel() for t in (".R", ".L")])
    bones = ("head", "lid.R", "lid_low.R", "lid.L", "lid_low.L")
    return bones, np.array([[form.weights[int(v)].get(b, 0.0) for b in bones] for v in ids])


@dataclass
class Sitter:
    points: np.ndarray             # metres, facing +Y, feet on the ground
    paint: np.ndarray              # (corners, 4) bytes: colour as seen, and how much light gets in
    blink: np.ndarray              # (2, lids, 3): half shut, shut
    spots: dict[str, list[float]]  # where things are, for a camera to look at
    scale: float                   # metres of the figure to a metre of the head's own plan


@lru_cache(maxsize=96)
def sit(spec: K.KeeperSpec, dress: str) -> Sitter:
    from modelgen.animations.keeper_clips import blink
    from modelgen.skeleton import deform

    p, head = plan(dress), head_of(spec.face)
    points = _points(spec, dress)
    scale = spec.head * spec.height
    # Hollows: a little way out from the skin the nearest skin should be that far off. Where it is nearer, light is lost.
    normals = _normals(points, p.vertex[p.triangles])
    at = np.empty_like(points[p.skinned])
    at[:] = (points[p.skinned] - spec.place((0.0, FORWARD_BY, CHIN + head.long))[0]) / scale
    light = np.ones(len(points))
    lost = sum(much * np.clip(1 - head.field(at + far * normals[p.skinned]) / far, 0, 1) for far, much in ((0.005, 0.34), (0.012, 0.36), (0.024, 0.34)))
    light[p.skinned] = np.clip(1 - 0.85 * lost, 0.12, 1)

    wears = {"knit": spec.sweater, "sleeve": spec.sweater, "collar": spec.sweater, "canvas": spec.trousers, "leg": spec.trousers, "rubber": spec.boots,
             "sole": SOLE, "skin": spec.skin, "hair": spec.hair, "eye": WHITE, "lips": K.lip_colour(spec), "wool": spec.cap}
    colour = np.array([wears[r] for r in p.regions])[p.region]
    skin = np.flatnonzero(p.region == p.regions.index("skin"))
    q = points[p.vertex[skin]]
    for tint, middle, radii, much, core in K.flushes(spec):
        far = np.linalg.norm((np.abs(q) * (1, 0, 0) + q * (0, 1, 1) - (abs(middle[0]), *middle[1:])) / radii, axis=1)
        t = np.clip((1 - far) / (1 - core), 0, 1)
        colour[skin] += (much * t * t * (3 - 2 * t))[:, None] * (np.array(tint) - colour[skin])
    paint = np.concatenate([_seen(colour), np.round(255 * light[p.vertex])[:, None].astype(np.uint8)], axis=1)

    skeleton = K.keeper_skeleton(spec)
    bones, weights = _lid_weights()
    pick = [skeleton.index[b] for b in bones]
    shut = np.array([deform(points[p.lids], weights, skeleton.matrices(blink(skeleton, s))[pick]) for s in (0.5, 1.0)])
    place = lambda name, side=1: [round(float(c), 5) for c in spec.place(head.spot(name, side))[0]]      # noqa: E731
    spots = {"between": [round(float(c), 5) for c in spec.place((0.0, FORWARD_BY, CHIN + head.long))[0]],
             "eye.R": place("eye"), "eye.L": place("eye", -1), "top": [0.0, 0.0, round(float(points[:, 2].max()), 5)],
             **{n: place(n) for n in ("nose", "mouth", "chin", "brow", "ear", "cheek", "jaw_corner", "crown")}}
    return Sitter(points, paint, shut, {**spots, "ball": head.ball * scale}, scale)


def where(spec: K.KeeperSpec, dress: str, point: int):
    """For :func:`modelgen.sculpt.pull`: where point ``point`` is on this figure with another face, from between the eyes, in the head's own metres."""
    def at(face: Face) -> np.ndarray:
        sitter = sit(replace(spec, face=face), dress)
        return (sitter.points[point] - np.array(sitter.spots["between"])) / sitter.scale
    return at
