"""Quay - a harbour kit: paving, edge, corner, slip, parapet, pier, bollard, lamp post.

Cells are two metres square and the pivot is the middle of the cell, at the height of
the paving; the sea is below. The outward side is +Y. Edges and corners are one
profile (:data:`RIM`) run straight or mitred, so they cannot disagree. Things that
stand on the paving snap to half a cell.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from modelgen.asset import AssetSpec
from modelgen.form import Form
from modelgen.kit import Place, ship_layout
from modelgen.trim import beam, paint_harbour, paving, quad, turned, wall

CELL = 2.0
HALF = CELL / 2
INNER = 0.75             # where the paving stops and the coping starts
SEA = -1.45              # where the water stands
BED = -2.26              # the foot of the walls

# The edge of the quay in section, from the paving out and down: from and to as
# (distance out, height), then the band and the metres up it at each.
RIM = (
    ((INNER, 0.00), (INNER, 0.04), "coping", 0.04, 0.0), ((INNER, 0.04), (1.02, 0.04), "coping", 0.285, 0.015),
    ((1.02, 0.04), (1.04, 0.02), "coping", 0.300, 0.272), ((1.04, 0.02), (1.04, -0.26), "coping", 0.290, 0.010),
    ((1.04, -0.26), (0.98, -0.26), "coping", 0.060, 0.0), ((0.98, -0.26), (1.04, -1.26), "rubble", 1.0, 0.0),
    ((1.04, -1.26), (1.10, BED), "rubble", 1.0, 0.0),
)


def _rim(form: Form, part: str, *, ahead: bool, mitred: bool) -> None:
    """Run the section along one side: the +Y side (``ahead``) or the +X side."""
    for n, ((d0, z0), (d1, z1), band, t0, t1) in enumerate(RIM):
        if ahead:
            near = lambda d: d if mitred else HALF                                    # noqa: E731
            a0, b0, b1, a1 = (near(d0), d0, z0), (-HALF, d0, z0), (-HALF, d1, z1), (near(d1), d1, z1)
            s = [1 - p[0] for p in (a1, b1, b0, a0)]
        else:
            far = lambda d: d if mitred else HALF                                     # noqa: E731
            a0, b0, b1, a1 = (d0, -HALF, z0), (d0, far(d0), z0), (d1, far(d1), z1), (d1, -HALF, z1)
            s = [1 + p[1] for p in (a1, b1, b0, a0)]
        quad(form, f"{part}{n}", band, [a1, b1, b0, a0], [(s[0], t1), (s[1], t1), (s[2], t0), (s[3], t0)])


def floor() -> Form:
    form = Form("floor")
    paving(form, "paving", "setts", (-HALF, HALF), (-HALF, HALF), 0.0)
    return form


def edge() -> Form:
    form = Form("edge")
    paving(form, "paving", "setts", (-HALF, HALF), (-HALF, INNER), 0.0)
    _rim(form, "rim", ahead=True, mitred=False)
    return form


def corner() -> Form:
    """The rim along +Y and +X."""
    form = Form("corner")
    paving(form, "paving", "setts", (-HALF, INNER), (-HALF, INNER), 0.0)
    _rim(form, "rim", ahead=True, mitred=True)
    _rim(form, "side", ahead=False, mitred=True)
    return form


def slip() -> Form:
    """A cell with steps running out of it, down into the water, between two cheeks."""
    form = Form("slip")
    inside, start, run, rise, count = 0.70, 0.50, 0.225, 0.20, 10
    end = start + run * count
    paving(form, "paving", "setts", (-HALF, HALF), (-HALF, start), 0.0)
    for i in range(count):
        y, z = start + run * i, -rise * i
        s = 0.63 * i
        quad(form, f"riser{i}", "coping", [(inside, y, z - rise), (-inside, y, z - rise), (-inside, y, z), (inside, y, z)],
             [(s, 0.04), (s + 1.4, 0.04), (s + 1.4, 0.24), (s, 0.24)])
        quad(form, f"tread{i}", "coping", [(-inside, y, z - rise), (inside, y, z - rise), (inside, y + run, z - rise), (-inside, y + run, z - rise)],
             [(s, 0.03), (s + 1.4, 0.03), (s + 1.4, 0.03 + run), (s, 0.03 + run)])
    top, far = 0.04, end
    for name, x0, x1 in (("right", inside, HALF), ("left", -HALF, -inside)):
        quad(form, f"{name}_lip", "coping", [(x0, start, 0), (x1, start, 0), (x1, start, top), (x0, start, top)], [(0, 0), (0.3, 0), (0.3, top), (0, top)])
        quad(form, f"{name}_top", "coping", [(x1, start, top), (x1, far, top), (x0, far, top), (x0, start, top)],
             [(0, 0), (far - start, 0), (far - start, 0.3), (0, 0.3)])
        wall(form, f"{name}_out", "rubble", (x1, start), (x1, far), BED, top)
        wall(form, f"{name}_in", "rubble", (x0, far), (x0, start), BED, top, s=0.7)
        wall(form, f"{name}_end", "rubble", (x1, far), (x0, far), BED, top, s=1.3)
    return form


def _cap(form: Form, x: float, y: float, z: float, thick: float, *, ends: bool) -> None:
    """A coping course over a wall: sides, a shallow ridge, and the lip underneath."""
    for name, s in (("front", 1), ("back", -1)):
        across = lambda a, h: (a * s, y * s, h)                                       # noqa: E731
        quad(form, f"cap_{name}", "coping", [across(x, z), across(-x, z), across(-x, z + thick), across(x, z + thick)],
             [(0, 0.05), (2 * x, 0.05), (2 * x, 0.05 + thick), (0, 0.05 + thick)])
        ridge = 0.04 if not ends else 0.0
        if not ends:
            quad(form, f"cap_{name}_top", "coping", [across(x, z + thick), across(-x, z + thick), (-x * s, 0, z + thick + ridge), (x * s, 0, z + thick + ridge)],
                 [(0, 0.0), (2 * x, 0.0), (2 * x, y), (0, y)])
        quad(form, f"cap_{name}_lip", "coping", [(x * s, (y - 0.06) * s, z), (-x * s, (y - 0.06) * s, z), across(-x, z), across(x, z)],
             [(0, 0), (2 * x, 0), (2 * x, 0.06), (0, 0.06)])


def parapet() -> Form:
    """A wall two metres long down the middle of its cell. Its ends are left open: a
    pier or another parapet closes them."""
    form = Form("parapet")
    for name, s in (("front", 1), ("back", -1)):
        wall(form, name, "rubble", (HALF * s, 0.20 * s), (-HALF * s, 0.20 * s), 0.0, 0.85)
    _cap(form, HALF, 0.26, 0.85, 0.12, ends=False)
    return form


def pier() -> Form:
    form = Form("pier")
    h, r, top = 0.28, 0.34, 1.02
    ring = [(h, h), (-h, h), (-h, -h), (h, -h)]
    for k in range(4):
        wall(form, f"side{k}", "rubble", ring[k], ring[(k + 1) % 4], 0.0, 0.98, s=0.56 * k)
        a, b = np.array(ring[k]) / h, np.array(ring[(k + 1) % 4]) / h
        lift = lambda p, q, z: (p[0] * q, p[1] * q, z)                                # noqa: E731
        quad(form, f"lip{k}", "coping", [lift(a, h, 0.98), lift(b, h, 0.98), lift(b, r, top), lift(a, r, top)], [(0, 0), (0.6, 0), (0.6, 0.07), (0, 0.07)])
        quad(form, f"slab{k}", "coping", [lift(a, r, top), lift(b, r, top), lift(b, r, top + 0.11), lift(a, r, top + 0.11)],
             [(0.15 + 0.68 * k, 0.1), (0.75 + 0.68 * k, 0.1), (0.75 + 0.68 * k, 0.21), (0.15 + 0.68 * k, 0.21)])
        quad(form, f"cap{k}", "coping", [lift(a, r, top + 0.11), lift(b, r, top + 0.11), (0, 0, top + 0.25)], [(0, 0), (0.6, 0), (0.3, 0.3)])
    return form


def bollard() -> Form:
    form = Form("bollard")
    turned(form, "iron", "iron", ((0.165, 0.0), (0.165, 0.030), (0.112, 0.058), (0.094, 0.120), (0.088, 0.185), (0.094, 0.245), (0.118, 0.285),
                                  (0.160, 0.310), (0.168, 0.345), (0.150, 0.385), (0.095, 0.412), (0.0, 0.422)), 14)
    return form


HOOK = (0.0, 0.52, 2.21)          # where a lantern's grip hangs from the post


def post() -> Form:
    form = Form("post")
    beam(form, "mast", "timber", (0, 0, 0), (0, 0, 2.55), 0.12)
    beam(form, "arm", "timber", (0, -0.14, 2.38), (0, 0.62, 2.38), 0.085)
    beam(form, "brace", "timber", (0, 0.055, 1.98), (0, 0.36, 2.345), 0.060)
    beam(form, "hook", "iron", (0, 0.52, 2.345), HOOK, 0.018, up=(1, 0, 0))
    for z in (0.10, 1.90):
        for k, (a, b) in enumerate((((1, 1), (-1, 1)), ((-1, 1), (-1, -1)), ((-1, -1), (1, -1)), ((1, -1), (1, 1)))):
            wall(form, f"strap{z:.0f}{k}", "iron", np.array(a) * 0.064, np.array(b) * 0.064, z, z + 0.05, s=0.13 * k)
            for lip, h, (p, q) in (("over", z + 0.05, (a, b)), ("under", z, (b, a))):
                quad(form, f"strap{z:.0f}{k}_{lip}", "iron", [(p[0] * 0.064, p[1] * 0.064, h), (q[0] * 0.064, q[1] * 0.064, h),
                                                              (q[0] * 0.06, q[1] * 0.06, h), (p[0] * 0.06, p[1] * 0.06, h)],
                     [(0, 0), (0.13, 0), (0.13, 0.004), (0, 0.004)])
    return form


PIECES = {f.__name__: f for f in (floor, edge, corner, slip, parapet, pier, bollard, post)}


def quay_forms() -> dict[str, Form]:
    return {name: make() for name, make in PIECES.items()}


# An island quay, 8 m by 6: every side closed, so any fault in the rim shows.
ISLAND = [
    Place("corner", -3, 2, 1), Place("edge", -1, 2), Place("slip", 1, 2), Place("corner", 3, 2, 0),
    Place("edge", -3, 0, 1), Place("floor", -1, 0), Place("floor", 1, 0, 2), Place("edge", 3, 0, 3),
    Place("corner", -3, -2, 2), Place("edge", -1, -2, 2), Place("edge", 1, -2, 2), Place("corner", 3, -2, 3),
    Place("pier", -3, -2.45), Place("parapet", -2, -2.45), Place("parapet", 0, -2.45, 2), Place("parapet", 2, -2.45), Place("pier", 3, -2.45),
    Place("bollard", -2.0, 2.45), Place("bollard", 3.0, 2.45), Place("post", 3.0, 0.9, 1),
]


def quay_prefab(name: str) -> str:
    """The layout as ground to stand on: its own triangles are the collider."""
    return f"""# {name}: written by ModelGen (generators/quay.py); metres, Y up, origin at the paving's middle.
[prefab]
name = "{name}"
description = "A granite quay with a slip, a parapet and a lamp post"

[entities.{name}]
[entities.{name}.transform]
position = [0, 0, 0]
[entities.{name}.model]
asset = "{name}"
[entities.{name}.rigidbody]
body_type = "static"
[entities.{name}.collider]
shape = "mesh"
friction = 0.8
"""


def build_quay(out: str | Path, places=None, name: str = "Quay", *, size: int = 1024):
    spec = AssetSpec(name, "kit", sockets={"hook": HOOK})
    return ship_layout(spec, quay_forms(), places or ISLAND, paint_harbour(size), out, prefab=quay_prefab(name.lower()))
