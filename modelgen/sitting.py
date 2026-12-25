"""Sitting - somebody, ready to be drawn while they are still being decided.

A page that shapes a face needs the figure again several times a second, with no Blender in
the way. :func:`plan` is what never changes (triangles, regions, which slider reaches where) and is
asked for once; :func:`sit` is what does: where the points are, their flat colour, how much
light reaches into each hollow, and the lids part-way through a blink. The mesh is the one
that ships. Nothing here is a likeness of it.

A ``dress`` is one combination of things worn (:class:`modelgen.parts.Wears`), and everybody in it has
the same mesh. :data:`modelgen.parts.BARE` is a head with nothing on it, which is how a shape is best judged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from modelgen.complexion import crease_colour, freckle_colour, marks
from modelgen.face import Face
from modelgen.form import Form
from modelgen.generators import keeper as K
from modelgen.head import CHIN, FORWARD_BY, head_of
from modelgen.parts import BARE, CLOTHES, HEAD, SHELF, STUFF, Fit, Wears, wear
from modelgen.parts.stuff import stripes
from modelgen.parts.tailor import neck_end
from modelgen.sculpt import _handles

SKINNED = ("head", "lids.R", "lids.L", "ear.R", "ear.L", "ear_in.R", "ear_in.L", "mouth", "mouth_in")      # what hollows darken
OWN = ("head", "lids.R", "lids.L", "ear.R", "ear.L", "mouth")                                             # and what is its own handle
WHITE = (0.78, 0.74, 0.68)
MADE = {"skin": "skin", "eye": "eye", "lips": "lips", "inside": "inside", "teeth": "teeth", **{k: s.made for k, s in STUFF.items()}}     # how a page lights a region


def dress_of(spec: K.KeeperSpec, bare: bool = False) -> Wears:
    """What is worn, or the same clothes under a bare head."""
    return replace(spec.wears, **{k: getattr(BARE, k) for k in HEAD if k != "brows"}) if bare else spec.wears


@lru_cache(maxsize=64)
def _body(clothes: tuple[str, ...]) -> tuple[Form, float]:
    """Everything below the head in one set of clothes, before anybody's proportions. Only the collar's last ring asks whose
    neck it is round, so with it comes how high that ends."""
    form = Form("body")
    suit = K._body(form, 0, head_of(Face()), replace(BARE, **dict(zip(CLOTHES, clothes))))
    return form, suit.neck.end


def _clothes(dress: Wears) -> tuple[str, ...]:
    return tuple(getattr(dress, k) for k in CLOTHES)


def _points(spec: K.KeeperSpec, dress: Wears) -> np.ndarray:
    (body, end), head, form = _body(_clothes(dress)), head_of(spec.face), Form("head")
    K._head(form, 0, head, dress)
    below = np.array(body.points)
    below[body.grids["collar"].ids[-1]] = neck_end(head, 1, end)
    return spec.place(np.concatenate([below, np.array(form.points)]))


@dataclass
class Plan:
    """What everybody in one ``dress`` shares. A ``corner`` is a vertex as one side of a hard edge sees it, in
    one region: ``vertex[c]`` is the point it stands on and ``smooth[c]`` the group it is shaded with."""

    regions: list[str]
    triangles: np.ndarray          # (t, 3) corners
    vertex: np.ndarray
    smooth: np.ndarray
    region: np.ndarray
    points: int
    handles: list[tuple[str, int, int] | None]      # what to take hold of at each point
    skinned: np.ndarray            # points whose hollows are measured
    lids: np.ndarray               # points a blink moves


@lru_cache(maxsize=256)
def plan(dress: Wears) -> Plan:
    """Put together from pieces that are each worked out once, so that trying on a hat costs a hat."""
    pieces = [_piece("body", "-".join(_clothes(dress)), False), _piece("head", str(K.first_row(dress)), False)]
    pieces += [_piece(kind, getattr(dress, kind), dress.hat != "none") for kind in HEAD if SHELF[kind][getattr(dress, kind)].make]
    regions = list(dict.fromkeys(r for p in pieces for r in p.regions))
    before = {name: np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int) for name, sizes in
              (("points", [p.points for p in pieces]), ("corners", [len(p.vertex) for p in pieces]), ("groups", [p.smooth.max() + 1 for p in pieces]))}
    joined = lambda name, by: np.concatenate([getattr(p, name) + n for p, n in zip(pieces, before[by])])      # noqa: E731
    return Plan(regions, joined("triangles", "corners"), joined("vertex", "points"), joined("smooth", "groups"),
                np.concatenate([np.array([regions.index(r) for r in p.regions])[p.region] for p in pieces]), sum(p.points for p in pieces),
                [h for p in pieces for h in p.handles], joined("skinned", "points"), joined("lids", "points"))


@lru_cache(maxsize=512)
def _piece(kind: str, name: str, hatted: bool) -> Plan:
    """The mesh of one thing, on an ordinary head."""
    if kind == "body":
        form = _body(tuple(name.split("-")))[0]
    else:
        form, head = Form(kind), head_of(Face())
        if kind == "head":
            head.lay(form, 0, first_row=int(name))
        else:
            wear(Fit(form, head, 0, replace(BARE, **{"hat": "watch" if hatted else "none", kind: name})), [kind])
    faces, hard, total = [(f.verts, f.region) for f in form.faces], form.hard, len(form.points)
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

    # A point of the skin is its own handle; one on a hat or in a beard is moved by the skin underneath it.
    handles: list = [None] * total
    if kind != "body":
        names, places = _bare_handles()
        near = np.array(form.points) - (0.0, FORWARD_BY, CHIN + head.long)
        handles = [names[int(((p - places) ** 2).sum(axis=1).argmin())] for p in near]
        for part, grid in form.grids.items():
            for (i, j), v in np.ndenumerate(grid.ids) if part in OWN else ():
                handles[int(v)] = (part, int(i) + (int(name) if part == "head" else 0), int(j))
    skinned = sorted({v for f in form.faces if f.part in SKINNED for v in f.verts})
    lids = np.concatenate([form.grids[f"lids{t}"].ids[1:].ravel() for t in (".R", ".L")]) if kind == "head" else []
    return Plan(regions, np.array(triangles), vertex, smooth, region, total, handles, np.array(skinned, int), np.array(lids, int))


@lru_cache(maxsize=1)
def _bare_handles():
    return _handles(Face())


def _normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    out = np.stack([sum(np.bincount(triangles[:, k], face[:, q], len(points)) for k in range(3)) for q in range(3)], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _seen(light: np.ndarray) -> np.ndarray:
    """Amounts of light as 0..255 on a screen."""
    c = np.clip(light, 0, 1)
    return np.round(255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)).astype(np.uint8)


@lru_cache(maxsize=64)
def _held(dress: Wears) -> tuple[list[int], np.ndarray]:
    """How the joints take hold of a figure in one ``dress``, which is the same whoever is in it: which joints, by their
    place in the skeleton, and a row for every point."""
    form, skeleton = K.keeper_form(K.KeeperSpec(wears=dress)), K.keeper_skeleton()
    bones = sorted({b for held in form.weights.values() for b in held}, key=skeleton.index.get)
    column = {b: k for k, b in enumerate(bones)}
    out = np.zeros((len(form.points), len(bones)))
    for v, held in form.weights.items():
        for b, much in held.items():
            out[v, column[b]] = much
    out[out.sum(axis=1) == 0, column["hips"]] = 1             # a point no face uses was given to nobody
    return [skeleton.index[b] for b in bones], out


@dataclass
class Sitter:
    points: np.ndarray             # metres, facing +Y, feet on the ground, with a face at rest
    felt: np.ndarray               # the same points, with what they feel on it
    paint: np.ndarray              # (corners, 4) bytes: colour as seen, and how much light gets in
    blink: np.ndarray              # (2, lids, 3): half shut, shut
    spots: dict[str, list[float]]  # where things are, for a camera to look at
    scale: float                   # metres of the figure to a metre of the head's own plan
    marks: np.ndarray              # (n, 8), on the face at rest: freckles, then creases, whose strength is below 0 (modelgen.complexion)


@lru_cache(maxsize=96)
def sit(spec: K.KeeperSpec, dress: Wears, feeling: str = "") -> Sitter:
    from modelgen.feeling import FEELINGS, feel, shut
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

    wears = {"skin": spec.skin, "eye": WHITE, "lips": K.lip_colour(spec), "inside": K.INSIDE, "teeth": K.TEETH, **{k: s.colour(spec) for k, s in STUFF.items()}}
    colour = np.array([wears[r] for r in p.regions])[p.region]
    skin = np.flatnonzero(p.region == p.regions.index("skin"))
    q = points[p.vertex[skin]]
    for tint, middle, radii, much, core in K.flushes(spec):
        far = np.linalg.norm((np.abs(q) * (1, 0, 0) + q * (0, 1, 1) - (abs(middle[0]), *middle[1:])) / radii, axis=1)
        t = np.clip((1 - far) / (1 - core), 0, 1)
        colour[skin] += (much * t * t * (3 - 2 * t))[:, None] * (np.array(tint) - colour[skin])
    paint = np.concatenate([_seen(colour), np.round(255 * light[p.vertex])[:, None].astype(np.uint8)], axis=1)

    striped = [k for k, r in enumerate(p.regions) if MADE[r] == "stripes"]
    if striped:                                # no light is lost in a jersey, so what says how much is free to say which stripe
        plain = _body(_clothes(dress))[0]
        for c in np.flatnonzero(np.isin(p.region, striped)):
            region, v = p.regions[p.region[c]], int(p.vertex[c])
            along = plain.station[v] if plain.part_of[v] != "trunk" else 0.0             # a sleeve starts at the armhole
            paint[c, 3] = round(255 * min(1.0, max(0.0, stripes(region, plain.points[v][2], along))))

    skeleton = K.keeper_skeleton(spec)
    bones, weights = _held(dress)
    pose = feel(skeleton, feeling) if feeling else {}
    felt = deform(points, weights, skeleton.matrices(pose)[bones]) if feeling else points
    closed = np.array([deform(points[p.lids], weights[p.lids], skeleton.matrices(shut(skeleton, pose, s))[bones]) for s in (0.5, 1.0)])
    place = lambda name, side=1: [round(float(c), 5) for c in spec.place(head.spot(name, side))[0]]      # noqa: E731
    spots = {"between": [round(float(c), 5) for c in spec.place((0.0, FORWARD_BY, CHIN + head.long))[0]],
             "eye.R": place("eye"), "eye.L": place("eye", -1), "top": [0.0, 0.0, round(float(points[:, 2].max()), 5)],
             **{n: place(n) for n in ("nose", "mouth", "chin", "brow", "ear", "cheek", "jaw_corner", "crown")}}
    spots |= {"ball": head.ball * scale, "down": FEELINGS[feeling].get("down", 0.0) if feeling else 0.0, "freckle": freckle_colour(spec.skin), "crease": crease_colour(spec.skin)}
    on = marks(spec)
    return Sitter(points, felt, paint, closed, spots, scale, np.concatenate([on["freckle"], on["crease"] * (1, 1, 1, 1, 1, 1, 1, -K.CREASE)]))


def where(spec: K.KeeperSpec, dress: Wears, point: int):
    """For :func:`modelgen.sculpt.pull`: where point ``point`` is on this figure with another face, from between the eyes, in the head's own metres."""
    def at(face: Face) -> np.ndarray:
        sitter = sit(replace(spec, face=face), dress)
        return (sitter.points[point] - np.array(sitter.spots["between"])) / sitter.scale
    return at