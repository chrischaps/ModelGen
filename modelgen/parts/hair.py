"""Hair - a shell over the skull, cut to a hem.

Each cut says three things of any bearing round the head: where it ends (:data:`Cut.hem`, by the
features it ends at), how thick it stands, and whether it falls free of the skull. One function
lays them all, so they share columns, and share how they behave under a hat: the shell then starts inside
the hat line, pressed flat, instead of at the crown.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.parts.fit import Fit, ease
from modelgen.skin import hold

# Half the columns, in degrees from straight ahead: closest together round the ear.
HALF = np.array([0, 12, 24, 36, 47, 57, 66, 75, 84, 96, 108, 119, 130, 142, 155, 167, 180], float)
ROUND = np.concatenate([HALF[:0:-1], [0.0], -HALF[1:-1]])          # from the back, by the right
ROWS = np.array([0.0, 0.16, 0.34, 0.52, 0.68, 0.82, 0.93, 1.0])


def _columns(front: int, step: int) -> tuple[np.ndarray, bool]:
    """Bearings from column ``front`` of one side, round the back, to the same on the other; or all the way round."""
    if front == 0:
        return ROUND[::step], True
    return np.roll(ROUND, 16 - front)[: 2 * (16 - front) + 1][::step], False


def _lobe(b) -> np.ndarray:
    """0 in the crease between two locks, 1 along the back of one: eight locks round a head, their
    creases on columns both levels of detail have."""
    return np.array([1.0, 0.72, 0.0, 0.72])[np.abs(np.asarray(b)[..., None] - np.sign(np.asarray(b) + 0.5)[..., None] * HALF).argmin(axis=-1) % 4]


def _shell(fit: Fit, hem, thick, *, front: int = 4, top=None, falls=None, sweep=None, curl: float = 0.0, region: str = "locks", density: float = 0.8) -> None:
    """Lay one shell. ``hem(b)`` is where it ends (degrees -> height), ``thick(b, s)`` how far it stands off,
    ``s`` running 0..1 from its start. Under a hat it begins at column ``front``: further forward the
    hat hides it. ``top(b)`` is where it starts if that is not the crown. ``falls(b)`` is where it
    leaves the skull and hangs; ``curl`` draws the ends in. ``sweep(b, s)`` turns it, in degrees, from the way it ends:
    how a lock is brushed."""
    head, step = fit.head, fit.step
    b, wrap = _columns(front if fit.hatted or top else 0, step)
    q, side = np.radians(b), np.abs(b)
    s = np.array([0.0, 0.18, 0.44, 0.74, 1.0] if fit.hatted else ROWS)
    s = s if step == 1 else s[[0, 2, 4] if fit.hatted else [0, 2, 4, 5, 7]]
    ends, line = hem(b), fit.line(q)
    if fit.hatted:
        ends = np.minimum(ends, line - 0.003)
    leaves = np.maximum(ends, falls(b)) if falls else ends            # where it comes off the skull, if it does
    drop = leaves - ends
    way, low, far = fit.climb(head.round(q, leaves))
    if fit.hatted:
        _, high, _ = fit.climb(head.round(q, line + 0.011 if top is None else np.minimum(top(b), line + 0.011)))
    elif top:
        _, high, _ = fit.climb(head.round(q, top(b)))
    else:
        high = np.full(len(b), math.pi / 2)
    skull = (high - low) * far
    go = s[:, None] * (skull + drop)
    if not falls and not fit.hatted:   # beside a shorter place (over an ear) the upper rows keep level with it, or the sheet would cut through the scalp
        reach, edge = 3 - step, np.pad(skull, 3 - step, mode="wrap" if wrap else "edge")
        level = (np.min([edge[k: k + len(b)] for k in range(2 * reach + 1)], axis=0) + skull) / 2
        go = np.where(s[:, None] <= 0.7, s[:, None] * level, 0.7 * level + (s[:, None] - 0.7) / 0.3 * (skull - 0.7 * level))
    climb = high - np.minimum(go, skull) / far
    off = np.array([np.broadcast_to(thick(b, t), b.shape) for t in s], float)
    off[:-1] = np.maximum(off[:-1], 0.0035)                           # thinner, and the scalp would show between two places
    if top:
        off[0] = -0.003
    n = len(b)
    brushed = 0.25 if fit.hatted else 1.0                             # a hat holds it down, and its line is not level
    ways = way + (brushed * np.radians([np.broadcast_to(sweep(b, t), b.shape) for t in s]) if sweep else np.zeros((len(s), n)))
    if fit.hatted:                                                    # pressed where the hat grips, and out again below it: by where each point is, once brushed
        lies = head.over(ways.ravel(), climb.ravel(), 0.0035)
        below = fit.line(np.arctan2(lies[:, 0], lies[:, 1])) - lies[:, 2]
        off = np.minimum(off, 0.0035 + 0.85 * np.maximum(0.0, below.reshape(off.shape) - 0.002))
    p = head.over(ways.ravel(), climb.ravel(), off.ravel()).reshape(len(s), n, 3)
    if not fit.hatted and top is None:
        p[0] = p[0].mean(axis=0)
    # Tucked in at the hem: into the skin, or up inside itself where it hangs.
    tuck = head.over(way, low + 0.03, -0.003)
    if falls:
        leave = int(np.argmin(np.abs(s - 0.6)))
        ear = _ear_reach(fit, way)
        reach = np.maximum(np.hypot(*(head.over(way, low, off[leave]) - head.middle)[:, :2].T), ear)
        under = (go - skull) / np.maximum(drop, 1e-6)
        hang = drop > 0.004
        z = leaves - (go - skull)
        flat = head.round(ways.ravel(), np.maximum(z, fit.z("under_chin") + 0.004).ravel(), 0.0055).reshape(len(s), n, 3) - head.middle
        r = reach * (1 + 0.05 * np.sin(math.pi * np.clip(under, 0, 1))) - curl * np.clip(under, 0, 1) ** 2 + (off - off[leave])
        r = np.maximum(r, np.hypot(flat[..., 0], flat[..., 1]))
        for i in range(len(s)):
            d = np.stack([np.sin(ways[i]), np.cos(ways[i])], axis=1)
            free = hang & (go[i] > skull)
            p[i, free] = np.c_[head.middle[:2] + r[i, free, None] * d[free], z[i, free]]
            near = hang & ~free                                       # and it swells towards that before it leaves
            here = np.hypot(*(p[i] - head.middle)[:, :2].T)
            want = here + (np.maximum(reach, here) - here) * ease(go[i] / np.maximum(skull, 1e-6), 0.45, 1.0)
            p[i, near] = np.c_[head.middle[:2] + want[near, None] * d[near], p[i, near, 2]]
        inner = np.c_[head.middle[:2] + (r[-1] - 0.011)[:, None] * d, ends + 0.007]
        tuck = np.where(hang[:, None], inner, tuck)
    _off_the_scalp(fit, p, wrap)
    fit.form.grid("hair", np.array([*p, tuck]), region=region, wrap=wrap, density=density, flip=True,
                  stations=np.concatenate([s * 0.96, [1.0]]))
    fit.fix("hair")
    if falls:                                                         # what hangs gives a little to the neck, so it does not go through a collar
        for t, ids in zip([*s, 1.0], fit.form.grids["hair"].ids):
            hold(fit.form, ids[drop > 0.004], {"head": 1 - 0.3 * float(ease(t, 0.6, 1.0)), "neck": 0.3 * float(ease(t, 0.6, 1.0))})


def _off_the_scalp(fit: Fit, p: np.ndarray, wrap: bool, least: float = 0.0016) -> None:
    """A flat face between four points that clear a round skull may still cut into it. Where one would, its corners are moved out."""
    out = fit.head.middle
    for _ in range(2):
        ring = np.concatenate([p, p[:, :1]], axis=1) if wrap else p
        middles = (ring[1:-1, :-1] + ring[1:-1, 1:] + ring[2:, 1:] + ring[2:, :-1]) / 4
        short = np.maximum(0.0, least - fit.head.near(middles.reshape(-1, 3)).reshape(middles.shape[:2]))
        short[-1] = 0.0                                               # the hem is meant to go in
        need = np.zeros(p.shape[:2])
        for i, j in ((1, 0), (1, 1), (2, 0), (2, 1)):
            cols = (np.arange(short.shape[1]) + j) % p.shape[1]
            rows = slice(i, i + len(short))
            need[rows, cols] = np.maximum(need[rows, cols], short)
        away = p - out
        p += away / np.linalg.norm(away, axis=2, keepdims=True) * need[..., None]


def _ear_reach(fit: Fit, way: np.ndarray) -> np.ndarray:
    """How far from the middle hair must hang to go over an ear."""
    ear = fit.head.plan(fit.head.ear_rings()[1:4].reshape(-1, 3)) - fit.head.middle
    at, far = np.arctan2(ear[:, 0], ear[:, 1]), np.hypot(ear[:, 0], ear[:, 1])
    gap = np.abs(np.abs(way)[:, None] - at[None])
    return ((far + 0.0035) * (1 - ease(gap, 0.10, 0.62) * 0.35)).max(axis=1)


def _by(b, *stops) -> np.ndarray:
    """Between stops of (degrees, value), the same on both sides."""
    at, value = zip(*stops)
    return np.interp(np.abs(b), at, value)


def _clean(fit: Fit, *, nape: float = 0.0, ragged: float = 0.0035):
    """The hem of short hair: the hairline, a sideburn, over the ear and down to the nape. Each lock ends in a point."""
    top, ear, line = fit.z("ear_top"), fit.z("ear"), fit.z("hairline")
    burn = ear - (0.012 if fit.wears.beard in ("full", "short", "chops") else -0.004)
    low = fit.z("nape") + nape
    temple = 0.5 * line + 0.5 * top
    return lambda b: (_by(b, (0, line), (24, line + 0.005), (36, line + 0.001), (47, temple + 0.008), (57, top + 0.007), (66, burn + 0.010), (75, burn), (84, top + 0.001), (96, top + 0.0035),
                          (108, top + 0.001), (119, 0.5 * ear + 0.5 * low), (130, low + 0.002), (180, low))
                      - ragged * _lobe(b) * _by(b, (0, 1), (50, 1), (62, 0.2), (125, 0.2), (140, 1.4)))


def _hug(b, off):
    """Behind an ear hair lies close, or it would come through."""
    return np.where((np.abs(b) > 90) & (np.abs(b) < 125), 0.0045, off)


def _taper(s: float, end: float = 0.30, start: float = 0.72) -> float:
    """Locks thin towards their ends."""
    return 1 - (1 - end) * float(ease(s, start, 1.0))


# --- The cuts -------------------------------------------------------------------------------------


def horseshoe(fit: Fit) -> None:
    """What is left when the top has gone."""
    top, low = fit.z("ear_top"), _clean(fit)
    _shell(fit, low, lambda b, s: _hug(b, (0.0075 + 0.0050 * _lobe(b)) * math.sin(math.pi * (0.14 + 0.70 * s)) ** 0.7),
           front=6, sweep=lambda b, s: np.sign(b) * 16 * (1 - s) * ease(np.abs(b), 90, 130),
           top=lambda b: np.maximum(low(b) + 0.012, top + _by(b, (66, 0.004), (84, 0.018), (110, 0.024), (180, 0.012)) - 0.004 * _lobe(b)))


def cropped(fit: Fit) -> None:
    _shell(fit, _clean(fit, ragged=0.0012), lambda b, s: _hug(b, (0.0048 + 0.0008 * _lobe(b)) * _taper(s, 0.45, 0.85)))


def short(fit: Fit) -> None:
    """Parted on their left, brushed up and across."""
    def thick(b, s):
        part = np.exp(-(((b + 36) / 8.0) ** 2)) * ease(s, 0.12, 0.35)
        crest = np.exp(-(((b - 12) / 40.0) ** 2)) * ease(s, 0.15, 0.65)
        side = 0.0110 - 0.0045 * ease(np.abs(b), 50, 84) * ease(s, 0.35, 0.7)
        return _hug(b, (side + 0.0105 * crest + (0.0045 + 0.0030 * crest) * (_lobe(b) - 0.5) * ease(s, 0.06, 0.40)) * (1 - 0.74 * part) * _taper(s, 0.22, 0.58))
    _shell(fit, _clean(fit), thick, sweep=lambda b, s: (1 - s) * (-30 * _by(b, (0, 1), (60, 0.8), (110, 0)) + 34 * _by(b, (90, 0), (180, 1))) * float(ease(s, 0.0, 0.25)))


def mop(fit: Fit) -> None:
    """Not brushed, and falling in their eyes."""
    clean, brow, top = _clean(fit, nape=-0.006, ragged=0.009), fit.z("brow"), fit.z("ear_top")
    fringe = lambda b: _by(b, (0, brow + 0.016), (36, brow + 0.013), (50, brow + 0.004), (66, top - 0.012), (75, top - 0.014)) - 0.013 * _lobe(b)      # noqa: E731
    _shell(fit, lambda b: np.where(np.abs(b) < 80, fringe(b), clean(b)),
           lambda b, s: _hug(b, (0.0165 + 0.0095 * (_lobe(b) - 0.4) * ease(s, 0.12, 0.60)) * _taper(s, 0.42, 0.70)), front=0,
           sweep=lambda b, s: 52 * (1 - s) ** 1.3 + 9 * math.sin(7 * s) * (1 - s))


def curls(fit: Fit) -> None:
    clean = _clean(fit, nape=0.004, ragged=0.002)

    def thick(b, s):
        k = np.abs(np.asarray(b)[:, None] - np.sign(np.asarray(b) + 0.5)[:, None] * HALF).argmin(axis=1)
        row = int(round(s * 7))
        lump = np.where((k // 2 + row) % 2 == 0, 1.0, -0.6) * np.where(k % 2 == 0, 1.0, 0.15)
        full = 0.0300 - 0.0125 * ease(np.abs(b), 28, 62) * ease(s, 0.25, 0.70) * (1 - 0.5 * ease(np.abs(b), 100, 150))
        return full * _taper(s, 0.20, 0.62) + 0.0072 * lump * ease(s, 0.08, 0.30) * _taper(s, 0.25, 0.75)
    _shell(fit, clean, thick, region="curls")


def bob(fit: Fit) -> None:
    """To the jaw, with a fringe."""
    brow, jaw, top = fit.z("brow"), fit.z("under_chin"), fit.z("ear_top")
    hem = lambda b: _by(b, (0, brow + 0.012), (36, brow + 0.008), (47, brow - 0.010), (57, jaw + 0.024), (66, jaw + 0.012), (120, jaw + 0.010), (180, jaw + 0.018)) - 0.0050 * _lobe(b)      # noqa: E731
    _shell(fit, hem, lambda b, s: (0.0105 + 0.0062 * (_lobe(b) - 0.3) * ease(s, 0.10, 0.55)) * _taper(s, 0.5, 0.85), front=0, curl=0.020,
           falls=lambda b: np.where(np.abs(b) > 50, top + 0.004, -9.0), sweep=lambda b, s: 14 * (1 - s) ** 2 * np.sign(b + 0.5) * ease(np.abs(b), 8, 60))


def _drawn_back(fit: Fit, parted: bool = False) -> None:
    """Combed flat towards the back, where something gathers it."""
    def thick(b, s):
        part = np.exp(-((b / 9.0) ** 2)) * ease(s, 0.0, 0.2) if parted else 0.0
        return _hug(b, (0.0085 + 0.0026 * (_lobe(b) - 0.5) * ease(s, 0.1, 0.4)) * (1 - 0.62 * part) * _taper(s, 0.35, 0.80))
    _shell(fit, _clean(fit, nape=0.006, ragged=0.001), thick, sweep=lambda b, s: np.sign(b) * (24 if parted else 40) * (1 - s) * float(ease(s, 0.0, 0.3)) * np.sin(np.radians(np.minimum(np.abs(b), 180))))


def _knot(fit: Fit) -> np.ndarray:
    """Where hair drawn back is gathered: behind, and under any hat - lower still where a brim comes down the neck."""
    return fit.head.round(math.pi, fit.line(math.pi) - {"souwester": 0.062, "straw": 0.034}.get(fit.wears.hat, 0.024), 0.0)[0]


def bun(fit: Fit) -> None:
    _drawn_back(fit)
    sides, step = 12, fit.step
    t = math.tau * np.arange(0, sides, step) / sides
    rows = []
    for up, r in ((-0.004, 0.0190), (0.009, 0.0270), (0.023, 0.0290), (0.036, 0.0225), (0.043, 0.0110), (0.041, 0.0)):
        swirl = 1 + 0.10 * np.cos(3 * t + 55 * up) if r else 1.0
        rows.append(np.stack([r * swirl * np.cos(t), np.full(len(t), -up), r * swirl * np.sin(t)], axis=1))
    rows = np.array(rows) + _knot(fit)
    fit.form.grid("bun", rows if step == 1 else rows[[0, 2, 3, 5]], region="locks", wrap=True, flip=False, density=0.8)
    fit.fix("bun")


def _hank(fit: Fit, part: str, path, radius, chart: str) -> None:
    """A tail or a plait: a rod of hair that ends in a point."""
    path, radius = np.array(path), np.array(radius)
    keep = slice(None) if fit.detail == 0 else [0, *range(1, len(path) - 1, 2), len(path) - 1]
    fit.form.tube(part, path[keep], radius=radius[keep], sides=6 if fit.detail == 0 else 4, region="locks", up=(0, 1, 0), chart=chart, density=0.8)
    for t, ids in zip(np.linspace(0, 1, len(path))[keep], fit.form.grids[part].ids):
        hold(fit.form, ids, {"head": 1 - 0.6 * t, "neck": 0.6 * t})


def tail(fit: Fit) -> None:
    _drawn_back(fit)
    k = _knot(fit)
    path = [k + (0, y, z) for y, z in ((0.010, 0.000), (-0.010, 0.000), (-0.022, -0.008), (-0.030, -0.026), (-0.032, -0.050), (-0.027, -0.076), (-0.016, -0.100))]
    _hank(fit, "tail", path, (0.0140, 0.0100, 0.0160, 0.0225, 0.0220, 0.0160, 0.0015), "tail")


def plaits(fit: Fit) -> None:
    """Two, from behind the ears, over the shoulders."""
    _drawn_back(fit, parted=True)
    low = fit.z("ear") - 0.024
    for tag, side in ((".R", 1), (".L", -1)):
        root = fit.head.round(math.radians(122) * side, low, 0.002)[0]
        path, radius = [root], [0.0125]
        for i in range(1, 10):
            t = i / 9
            path.append(root + (side * (0.005 + 0.021 * math.sin(math.pi * min(1.0, 0.8 * t + 0.1))), 0.004 + 0.026 * t, -0.112 * t))
            radius.append({8: 0.0062, 9: 0.0020}.get(i, (0.0178 if i % 2 else 0.0118) * (1 - 0.22 * t)))
        _hank(fit, f"plait{tag}", path, radius, "plait")
