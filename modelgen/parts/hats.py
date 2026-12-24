"""Hats - every rim on the same hat line, so any of them goes on anybody, over any hair."""

from __future__ import annotations

import math

import numpy as np

from modelgen.parts.fit import Fit, ease, ring


def _rows(fit: Fit, n: int, rim, crown) -> list[np.ndarray]:
    """``rim``: (up from the hat line, out from the skull) for each ring that goes round. ``crown``: (share of the way
    from the last of those to the top, out). Either ``out`` may be a function of the bearing."""
    head, q = fit.head, ring(n, fit.step)
    value = lambda v: v(q) if callable(v) else v                                     # noqa: E731
    line = fit.line(q)
    rows = [head.round(q, line + value(up), value(out)) for up, out in rim]
    way, start, _ = fit.climb(rows[-1])
    for share, out in crown:
        rows.append(head.over(way, start + (math.pi / 2 - start) * share, value(out)))
    rows[-1][:] = rows[-1].mean(axis=0)
    return rows


def _lay(fit: Fit, rows, region, light, *, density: float = 1.2) -> None:
    """The hat's one skin; ``light`` picks the rings of the lighter level. A skin with two regions has them by ring."""
    rows = np.array(rows)
    kept = list(range(len(rows))) if fit.detail == 0 else list(light)
    wears = region if isinstance(region, str) else (lambda i, j: region(kept[i]))
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=2).max(axis=1))])
    fit.form.grid("cap", rows[kept], region=wears, wrap=True, density=density, stations=(along / along[-1])[kept])
    fit.fix("cap")


def _front(q):
    return (0.5 + 0.5 * np.cos(q)) ** 1.5


def watch(fit: Fit) -> None:
    """A roll above the brows and the ears, and a crown that stands a little off the skull."""
    _lay(fit, _rows(fit, 20, ((0.004, 0.0010), (-0.004, 0.0085), (0.006, 0.0145), (0.024, 0.0150), (0.033, 0.0085)),
                    ((0.10, 0.0095), (0.35, 0.0140), (0.61, 0.0175), (0.86, 0.0185), (1.0, 0.0165))), "wool", (1, 2, 3, 6, 7, 9))


def bobble(fit: Fit) -> None:
    """The same with a pompom, and somebody at home who knits."""
    _lay(fit, _rows(fit, 20, ((0.004, 0.0010), (-0.004, 0.0085), (0.006, 0.0145), (0.024, 0.0150), (0.033, 0.0085)),
                    ((0.10, 0.0095), (0.35, 0.0150), (0.61, 0.0200), (0.86, 0.0240), (1.0, 0.0250))), "wool", (1, 2, 3, 6, 7, 9))
    top = fit.head.over(0.0, math.pi / 2, 0.041)[0]
    q = ring(10, fit.step)
    rows = []
    for i, a in enumerate(np.radians([-90, -52, -16, 18, 54, 90])):
        r = 0.0215 * (1 + 0.09 * np.cos(5 * q + 2.2 * i))
        rows.append(top + np.stack([r * math.cos(a) * np.sin(q), r * math.cos(a) * np.cos(q), np.full(len(q), 0.0205 * math.sin(a))], axis=1))
    rows[0][:], rows[-1][:] = rows[0].mean(axis=0), rows[-1].mean(axis=0)
    fit.form.grid("bobble", np.array(rows)[slice(None) if fit.detail == 0 else [0, 2, 3, 5]], region="wool", wrap=True, density=0.8)
    fit.fix("bobble")


def _peak(fit: Fit, region: str, *, reach: float, droop: float, half: float, up: float, out: float) -> None:
    """A stiff peak over the brows: upper side, edge and underside in one sheet."""
    b = np.radians(np.linspace(half, -half, 9)[:: fit.step])
    across = b / math.radians(half)
    root = fit.head.round(b, fit.line(b) + up, out)
    far = root + np.c_[0.10 * root[:, 0], reach * np.sqrt(np.clip(1.0 - across**2, 0, 1)) + 0.0015, -droop * np.clip(1 - across**2, 0, 1) - 0.001]
    mid = (root + far) / 2 + np.c_[np.zeros((len(b), 2)), 0.0032 * (1 - across**2)]
    under = np.array([0.0, -0.0006, -0.0032])
    fit.form.grid("peak", np.array([far + under, mid + under, root + under] if fit.detail == 0 else [far + under, root + under])[::-1], region=region, flip=True, chart="peak_under", density=0.6)
    fit.form.grid("peak_top", np.array([root, mid, far, far + under] if fit.detail == 0 else [root, far, far + under]), region=region, flip=True, chart="peak", density=1.0)
    fit.fix("peak", "peak_top")


def flat(fit: Fit) -> None:
    """Tweed, full at the back and pulled down over its own peak."""
    puff = lambda q: 0.0170 + 0.0150 * _front(q) + 0.0030 * np.cos(4 * q)               # noqa: E731
    _lay(fit, _rows(fit, 24, ((0.004, 0.0010), (-0.002, 0.0080), (0.006, 0.0105), (lambda q: 0.017 - 0.0095 * _front(q), puff), (lambda q: 0.029 - 0.012 * _front(q), lambda q: puff(q) + 0.001)),
                    ((0.30, lambda q: 0.0165 + 0.0075 * _front(q)), (0.56, 0.0140), (0.80, 0.0110), (1.0, 0.0100))), "tweed", (1, 3, 4, 5, 6, 8))
    _peak(fit, "tweed", reach=0.036, droop=0.0085, half=56, up=0.0065, out=0.0090)


def peaked(fit: Fit) -> None:
    """Somebody is in charge: a dark band, a crown spread wide on it, and a peak that shines."""
    spread = lambda q: 0.0300 + 0.0060 * _front(q)                                       # noqa: E731
    rows = _rows(fit, 24, ((0.004, 0.0010), (-0.003, 0.0075), (0.007, 0.0095), (0.021, 0.0105), (0.023, 0.0120), (lambda q: 0.036 + 0.010 * _front(q), spread),
                           (lambda q: 0.041 + 0.012 * _front(q), lambda q: spread(q) - 0.001)),
                 ((0.42, lambda q: 0.0195 + 0.0110 * _front(q)), (0.74, 0.0130), (1.0, 0.0110)))
    _lay(fit, rows, lambda i: "band" if i < 3 else "cloth", (1, 3, 5, 6, 7, 9))
    fit.form.harden(fit.form.grids["cap"].ring(3 if fit.detail == 0 else 1))
    _peak(fit, "leather", reach=0.032, droop=0.0150, half=50, up=0.000, out=0.0080)


def _brimmed(fit: Fit, region, reach, droop, rim, crown, light, **more) -> None:
    """A brim is the hat's first rings: out along its underside and back over the top."""
    q = ring(24, fit.step)
    root = fit.head.round(q, fit.line(q) - 0.001, 0.0065)
    way = np.stack([np.sin(q), np.cos(q), np.zeros(len(q))], axis=1)
    out = lambda share, lift: root + (reach(q) * share)[:, None] * way - np.c_[np.zeros((len(q), 2)), droop(q) * share**1.4 - lift]       # noqa: E731
    inside = fit.head.round(q, fit.line(q) + 0.008, 0.0010)
    brim = [inside, root, out(0.55, 0.0), out(1.0, 0.0), out(1.0, 0.0030), out(0.55, 0.0032)]
    _lay(fit, [*brim, *_rows(fit, 24, rim, crown)], region, light, **more)


def souwester(fit: Fit) -> None:
    """Oilskin: turned up a little in front, and long behind to keep the sea out of a collar."""
    behind = lambda q: (0.5 - 0.5 * np.cos(q)) ** 1.3                                     # noqa: E731
    seams = lambda base: lambda q: base + 0.0016 * np.abs(np.cos(3 * q)) ** 0.5          # noqa: E731
    _brimmed(fit, "oilskin", lambda q: 0.021 + 0.050 * behind(q), lambda q: -0.005 + 0.063 * behind(q) + 0.012 * np.sin(q) ** 2,
             ((0.004, 0.0100), (0.014, 0.0100)), ((0.20, seams(0.0100)), (0.45, seams(0.0110)), (0.72, seams(0.0105)), (1.0, 0.0090)), (0, 1, 3, 4, 6, 8, 9, 11), density=1.0)


def straw(fit: Fit) -> None:
    """For the one week of summer."""
    wave = lambda q: 0.0040 * np.sin(2 * q + 0.6) + 0.0045                                # noqa: E731
    _brimmed(fit, lambda i: "band" if i == 6 else "straw", lambda q: np.full(len(q), 0.050), wave,
             ((0.002, 0.0100), (0.016, 0.0112), (0.030, 0.0140)), ((0.42, 0.0175), (0.66, 0.0200), (0.84, 0.0165), (1.0, 0.0120)), (0, 1, 3, 4, 6, 7, 9, 10, 12), density=0.9)
