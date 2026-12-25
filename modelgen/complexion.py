"""Complexion - freckles and wrinkles, each a mark at a place on one face.

A mark is a short line on the skin with a thickness: a freckle's two ends are in the same place. They are laid
out from the features of the head they are on (:class:`modelgen.head.Head`), once, and both the paint and
the creator page draw this same list, so a freckle beside somebody's nose on the page is beside it in the game.

What a face is over broader stretches, where it flushes and where a beard shows through, is
:func:`modelgen.generators.keeper.flushes`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from modelgen.head import EYE_HOLE, HALF, MOUTH_HOLE, Head, head_of

MOST = 90                   # freckles, on somebody covered in them
WORN = {                    # when each wrinkle begins to show, and is as deep as it gets: how lined a face is, 0 to 1
    "crow": (0.10, 0.65), "forehead": (0.12, 0.75), "smile": (0.22, 0.85), "frown": (0.28, 0.85), "under_eye": (0.35, 1.0),
}


def lined(spec) -> float:
    """How lined a face is: its years, and what life has added or spared. A child has nothing to add to."""
    return min(1.0, max(0.0, spec.face.years + 0.75 * spec.wrinkles * (1 - spec.face.youth)))


@lru_cache(maxsize=1)
def _scatter() -> np.ndarray:
    """Where freckles fall on anybody, in the order they come out: (across, up, size, strength). Across is in distances to the
    middle of an eye; up is 0 at the eyes and -1 at the base of the nose. Thickest over the nose and the tops of the cheeks."""
    dice, out = np.random.default_rng(11), []
    while len(out) < 4 * MOST:
        if dice.random() < 0.78:
            x = dice.uniform(-1.62, 1.62)
            z = -0.62 - 0.10 * abs(x) + dice.normal(0, 0.20)
        else:
            x, z = dice.uniform(-1.5, 1.5), dice.uniform(-1.9, 1.05)
        if all((x - a) ** 2 + (1.45 * (z - b)) ** 2 > 0.0066 for a, b, *_ in out):
            out.append((x, z, dice.uniform(0.7, 1.0) if dice.random() < 0.72 else dice.uniform(1.0, 1.5), dice.uniform(0.40, 0.85)))
    return np.array(out)


@lru_cache(maxsize=4)
def _front(spec) -> tuple[np.ndarray, ...]:
    """The flat faces a figure's face is made of, without lids and lips: a corner of each, its two edges, and twice its area seen from
    in front. Six numbers to a point: where it is on the plan, to look in, and on the figure, to answer in."""
    head = head_of(spec.face)
    rows = head.whole()
    plan = head.plan(rows)
    there = np.concatenate([plan, spec.place(plan)], axis=1).reshape(*rows.shape[:2], 6)
    quads = np.stack([there[1:], np.roll(there, -1, axis=1)[1:], np.roll(there, -1, axis=1)[:-1], there[:-1]], axis=2)      # in Form's order, which says how each is cut
    skin = np.ones(quads.shape[:2], bool)
    for (r0, r1), (c0, c1) in (EYE_HOLE, MOUTH_HOLE):
        skin[r0:r1, HALF - c1:HALF - c0] = skin[r0:r1, HALF + c0:HALF + c1] = False
    tri = np.concatenate([quads[skin][:, [0, 1, 2]], quads[skin][:, [0, 2, 3]]])
    a, u, v = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0]
    front = (tri[:, :, 1].min(axis=1) > 0) & (np.abs(area) > 1e-12)
    return a[front], u[front], v[front], area[front]


def _on(spec, head: Head, x, z) -> tuple[np.ndarray, np.ndarray]:
    """Where (x, z), measured from between the eyes, falls on the front of this figure's mesh, and whether that is plain skin rather than
    a lid or a lip. On its flat faces, not on the curve they stand for: between two rings those are further apart than a freckle is wide."""
    a, u, v, area = _front(spec)
    z = z + head.plan(np.zeros(3))[0, 2]
    dx, dz = np.subtract.outer(x, a[:, 0]), np.subtract.outer(z, a[:, 2])
    s, t = (dx * v[:, 2] - dz * v[:, 0]) / area, (dz * u[:, 0] - dx * u[:, 2]) / area
    y = np.where((s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9), a[:, 1] + s * u[:, 1] + t * v[:, 1], -np.inf)
    k, n = y.argmax(axis=1), np.arange(len(x))                                                      # whichever is in front
    hit = np.isfinite(y[n, k])
    s, t = s[n, k, None], t[n, k, None]
    return np.where(hit[:, None], (a[k] + s * u[k] + t * v[k])[:, 3:], spec.place(head.front(x, z))), hit


def _freckles(spec, head: Head, much: float) -> list[tuple]:
    x, z, size, strong = _scatter().T
    x, z = x * head.eye[0], z * abs(head.nose_z)
    at, clear = _on(spec, head, x, z)
    clear = clear & (np.hypot((np.abs(x) - 0.007) / 0.009, (z - head.nose_z) / 0.006) > 1) & (z > -head.long + 0.012)          # nor in a nostril, nor under the chin
    pick = np.flatnonzero(clear)[:round(MOST * much)]
    return [(p, p, 0.00105 * s, m) for p, s, m in zip(at[pick], size[pick], strong[pick])]


def _wrinkles(spec, head: Head, how: float) -> list[tuple]:
    out = []
    deep = {k: float(np.clip((how - a) / (b - a), 0, 1)) for k, (a, b) in WORN.items()}

    def line(kind: str, x, z, wide: float, much: float = 1.0) -> None:
        """Through points on the face, thin at its two ends. In short steps, since a long one cuts under a cheek."""
        if deep[kind] <= 0.02:
            return
        x, z = np.asarray(x, float), np.asarray(z, float)
        far = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
        at = np.linspace(0, far[-1], max(2, round(far[-1] / 0.0055)) + 1)
        p, _ = _on(spec, head, np.interp(at, far, x), np.interp(at, far, z))
        between, _ = _on(spec, head, np.interp((at[1:] + at[:-1]) / 2, far, x), np.interp((at[1:] + at[:-1]) / 2, far, z))
        for i, (a, m, b) in enumerate(zip(p, between, p[1:])):
            end = i in (0, len(p) - 2) and len(p) > 2
            bent = np.linalg.norm(m - (a + b) / 2) > 0.0008                                            # over an edge, or down off the wing of a nose
            for q, r in ((a, m), (m, b)) if bent else ((a, b),):
                out.append((q, r, wide * (0.75 if end else 1.0), much * deep[kind] * (0.6 if end else 1.0)))

    top = head.brow_z
    for k, (up, half) in enumerate(((0.0150, 0.031), (0.0215, 0.036), (0.0280, 0.028))):         # each a little askew: nobody is ruled with a ruler
        x = np.linspace(-half, half, 13) + 0.002 * (k - 1)
        line("forehead", x, top + up + 0.0010 * np.cos(x / half * 4.4 + k) - 0.0024 * (x / half) ** 2, 0.00110, 0.8)
    corner, ball = head.eye[0] + head.eye_w, head.ball
    for side in (-1, 1):
        line("frown", side * np.array([0.0060, 0.0046]), [top - 0.004, top + 0.0065], 0.00110, 0.8)
        for z0, z1, reach in ((0.0030, 0.0072, 0.0080), (-0.0010, -0.0002, 0.0098), (-0.0050, -0.0084, 0.0082)):
            line("crow", side * np.array([corner + 0.0030, corner + 0.0030 + reach]), [z0, z1], 0.00095, 0.85)
        low = -(head.open_low + 0.32 * ball)
        line("under_eye", side * (head.eye[0] + head.eye_w * np.array([-0.85, -0.3, 0.3, 0.85])), low + ball * np.array([0.10, -0.10, -0.08, 0.16]), 0.00110, 0.75)
        wing, w = head.wing[0] + head.wing_r, head.mouth_w
        line("smile", side * np.array([wing + 0.0020, 0.55 * wing + 0.45 * w + 0.0060, w + 0.0068, w + 0.0072]),
             [head.nose_z + 0.0060, 0.45 * head.nose_z + 0.55 * head.mouth_z + 0.004, head.mouth_z + 0.001, head.mouth_z - 0.0075], 0.00130, 0.9)
    return out


@lru_cache(maxsize=96)
def marks(spec) -> dict[str, np.ndarray]:
    """``freckle`` and ``crease``: rows of (one end, other end, thickness, strength) on this figure, in metres."""
    head, k = head_of(spec.face), spec.head * spec.height
    out = {}
    for kind, rows in (("freckle", _freckles(spec, head, spec.freckles)), ("crease", _wrinkles(spec, head, lined(spec)))):
        ends = [np.array([r[i] for r in rows]).reshape(-1, 3) for i in (0, 1)]
        rest = np.array([(k * r, m) for _, _, r, m in rows]).reshape(-1, 2)
        out[kind] = np.concatenate([*ends, rest], axis=1)
    return out


def freckle_colour(skin) -> tuple[float, float, float]:
    """Darker and browner than the skin it is in, whatever that is."""
    return tuple(c * m for c, m in zip(skin, (0.50, 0.33, 0.24)))


def crease_colour(skin) -> tuple[float, float, float]:
    return tuple(c * m for c, m in zip(skin, (0.50, 0.37, 0.31)))
