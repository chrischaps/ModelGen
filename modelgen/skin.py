"""Skin - weights that are laid out, not guessed.

Automatic weights see only distance, so a sleeve listens to the ribs beside it. Here
the places whose answer is known are *anchored* by name ("this ring of the sleeve is
all upper arm"), and :func:`spread` fills in what lies between along the surface: each
free vertex takes the average of its neighbours, the way a soap film spans a wire.
Then :func:`share_with` gives the half-turn joints their part.
"""

from __future__ import annotations

import numpy as np

from modelgen.form import Form

Weights = dict[str, float]


def _edges(form: Form, verts: set[int]) -> list[tuple[int, int]]:
    pairs = set()
    for f in form.faces:
        for a, b in zip(f.verts, f.verts[1:] + f.verts[:1]):
            if a in verts and b in verts:
                pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def spread(form: Form, parts, anchors: dict[int, Weights]) -> None:
    """Weight every vertex of ``parts``: anchored ones as given, the rest smoothly
    between them. Close neighbours count for more."""
    parts = set(parts)
    verts = {v for f in form.faces if f.part in parts for v in f.verts}
    order = {v: i for i, v in enumerate(sorted(verts))}
    bones = sorted({b for w in anchors.values() for b in w})
    n = len(order)
    lap = np.zeros((n, n))
    for a, b in _edges(form, verts):
        k = 1.0 / max(np.linalg.norm(form.points[a] - form.points[b]), 1e-4)
        i, j = order[a], order[b]
        lap[i, i] += k
        lap[j, j] += k
        lap[i, j] -= k
        lap[j, i] -= k
    known = np.zeros((n, len(bones)))
    fixed = np.zeros(n, bool)
    for v, w in anchors.items():
        if v in order:
            total = sum(w.values())
            fixed[order[v]] = True
            for b, x in w.items():
                known[order[v], bones.index(b)] = x / total
    free = ~fixed
    if free.any():
        a = lap[np.ix_(free, free)]
        if np.linalg.matrix_rank(a) < len(a):
            raise ValueError(f"part of {sorted(parts)} is reached by no anchor")
        known[free] = np.linalg.solve(a, -lap[np.ix_(free, fixed)] @ known[fixed])
    for v, i in order.items():
        form.weights[v] = {b: float(x) for b, x in zip(bones, known[i]) if x > 1e-4}


def hold(form: Form, verts, weights: Weights) -> None:
    """Weight ``verts`` as given."""
    for v in verts:
        form.weights[int(v)] = dict(weights)


def share_with(form: Form, helper: str, parents, child: str, verts=None) -> None:
    """Where skin is torn between ``parents`` and ``child``, let ``helper`` (which
    turns half as far) carry what they disagree on: at an even split it takes all of
    it, and out where one bone rules it takes nothing."""
    parents = [parents] if isinstance(parents, str) else list(parents)
    for v in form.weights if verts is None else verts:
        w = form.weights.get(v)
        if not w or child not in w:
            continue
        above = sum(w.get(p, 0.0) for p in parents)
        m = min(above, w[child])
        if m <= 1e-4:
            continue
        w[child] -= m
        for p in parents:
            if p in w:
                w[p] -= m * w[p] / above
        w[helper] = w.get(helper, 0.0) + 2 * m


def tidy(form: Form, limit: int = 4) -> None:
    """At most ``limit`` bones a vertex, summing to one."""
    for v, w in form.weights.items():
        best = sorted(w.items(), key=lambda t: -t[1])[:limit]
        best = [(b, x) for b, x in best if x > 0.005] or best[:1]
        total = sum(x for _, x in best)
        form.weights[v] = {b: x / total for b, x in best}


def matrix(form: Form, bones: list[str]) -> np.ndarray:
    """The weights as (every point of the form) x (bones)."""
    out = np.zeros((len(form.points), len(bones)))
    column = {b: i for i, b in enumerate(bones)}
    for v, w in form.weights.items():
        for b, x in w.items():
            out[v, column[b]] = x
    return out
