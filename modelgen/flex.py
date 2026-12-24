"""Flex - put a character through its range of motion and measure what happens.

A still mesh can pass every check and fold up when it sits. Each :class:`Trial` is a
pose from the range of motion; for each this measures, over the whole skin:

* **stretch**: every bending edge's posed length over its rest length. The 1st and 99th
  percentiles say how badly the worst places bunch and pull. The single longest edge
  is held to a limit too: a sleeve torn off at the shoulder is a dozen edges in two
  thousand, and passed on percentiles alone;
* **girth**: every ring's enclosed area over its rest area. A named ring that
  closes up is the "candy wrapper" at a wrist or a flattened knee, and it is
  reported by name: "sleeve.R ring 6 keeps 71%".

Numbers find the fault; a person still looks. ``scripts/generate_keeper.py`` renders
the same trials beside the table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modelgen.form import Form
from modelgen.skeleton import Pose, Skeleton, deform
from modelgen.skin import matrix


@dataclass(frozen=True)
class Limits:
    """How much a skin may give in any trial. Set by eye on the keeper: the worst of
    these is his armpit with both arms overhead, which looks like a pulled jumper."""

    bunch: float = 0.40      # the 1st percentile edge keeps at least this much length
    pull: float = 2.20       # the 99th percentile edge grows to at most this
    tear: float = 3.8        # and no edge at all grows past this
    girth: float = 0.62      # every ring keeps at least this share of its area


# A lighter level has a third of the edges to spread a bend over and is never seen close.
FAR = Limits(bunch=0.25, pull=2.60)


@dataclass
class Trial:
    name: str
    bunch: float
    middle: float
    pull: float
    girth: float
    ring: str
    points: np.ndarray
    tear: float = 1.0        # the furthest any one edge pulls
    worst: str = ""          # and where that is

    def problems(self, limits: Limits) -> list[str]:
        out = []
        if self.bunch < limits.bunch:
            out.append(f"{self.name}: edges bunch to {self.bunch:.2f} (limit {limits.bunch})")
        if self.pull > limits.pull:
            out.append(f"{self.name}: edges pull to {self.pull:.2f} (limit {limits.pull}), most at {self.worst}")
        if self.tear > limits.tear:
            out.append(f"{self.name}: torn, an edge pulls to {self.tear:.1f} (limit {limits.tear}) at {self.worst}")
        if self.girth < limits.girth:
            out.append(f"{self.name}: {self.ring} keeps {self.girth:.0%} of its girth (limit {limits.girth:.0%})")
        return out

    def row(self) -> str:
        return (f"{self.name:14s} bunch {self.bunch:.2f}  middle {self.middle:.2f}  pull {self.pull:.2f}  most {self.tear:.2f}  "
                f"girth {self.girth:.2f} ({self.ring})")


def _area(ring: np.ndarray) -> float:
    c = ring - ring.mean(axis=0)
    return float(np.linalg.norm(np.cross(c, np.roll(c, -1, axis=0)).sum(axis=0)) / 2)


def flex(form: Form, skeleton: Skeleton, poses: dict[str, Pose], *, parts=None) -> list[Trial]:
    """Measure every pose. ``parts`` limits it to some parts (default: all that bend)."""
    rest = np.array(form.points)
    weights = matrix(form, skeleton.names)
    faces = [f for f in form.faces if parts is None or f.part in parts]
    used = {v for f in faces for v in f.verts}           # a ring broken by a hole has no girth to keep
    edges = np.array(sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f.verts, f.verts[1:] + f.verts[:1])}))
    length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    # Only skin that can give: an edge held by one bone never changes length, and a
    # figure in boots and a hat would hide its armpits behind them.
    alone = (weights[edges[:, 0]] * weights[edges[:, 1]]).max(axis=1) > 0.999
    keep = (length > 1e-4) & ~alone
    edges, length = edges[keep], length[keep]
    rings = [(f"{g.part} ring {i}", g.ids[i]) for g in form.grids.values() if g.wrap and (parts is None or g.part in parts)
             for i in range(len(g.ids)) if len(set(g.ids[i])) > 2 and used.issuperset(g.ids[i].tolist())]
    rings = [(n, ids, _area(rest[ids])) for n, ids in rings]
    trials = []
    for name, pose in poses.items():
        posed = deform(rest, weights, skeleton.matrices(pose))
        ratio = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1) / length if len(edges) else np.ones(1)
        lo, mid, hi = np.percentile(ratio, [1, 50, 99])
        girth, ring = min((_area(posed[ids]) / area, n) for n, ids, area in rings) if rings else (1.0, "no ring")
        a = edges[int(np.argmax(ratio)), 0] if len(edges) else None
        worst = f"{form.part_of[a]} {form.station[a]:.2f} along, {form.around[a]:.2f} around" if len(edges) else "nothing gives"
        trials.append(Trial(name, float(lo), float(mid), float(hi), girth, ring, posed, float(ratio.max()), worst))
    return trials
