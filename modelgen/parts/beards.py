"""Beards - shells off the jaw, and moustaches.

A beard is a grid from one bearing to another: off the cheek along its top line, out to its depth,
and back in under the chin. What moves with the jaw is a matter of where on the beard a point is, so it is the same on every face.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.parts.fit import Fit, ease
from modelgen.skin import hold

SPAN = 82.0             # degrees round from the middle of the chin to in front of an ear
LIP, END = (0.90, 0.70, 0.20, 0.0, 0.0), (0.0, 0.25, 0.75, 0.90, 0.80)      # how far a moustache, from the middle out, goes with the lip and with the mouth's corner


def moustache(fit: Fit) -> None:
    """Each half swept out and down from under the nose, past the corner of the mouth."""
    head = fit.head
    nose, mouth, corner = fit.z("nose_base"), fit.z("mouth"), head.mouth_w
    gap = nose - mouth
    x = np.array([0.0020, 0.42 * corner, 0.86 * corner, 1.28 * corner, 1.50 * corner])
    z = np.array([nose - 0.34 * gap, nose - 0.40 * gap, mouth + 0.36 * gap, mouth - 0.10 * gap, mouth - 0.80 * gap])
    thick = np.array([0.0055, 0.0088, 0.0090, 0.0072, 0.0020])
    for tag, side in ((".R", 1), (".L", -1)):
        path = head.front(x * side, z, 0.35 * thick)
        path, r = (path, thick) if fit.detail == 0 else (path[::2], np.array([0.0070, 0.0095, 0.0020]))
        fit.form.tube(f"moustache{tag}", path, radius=r, sides=8 if fit.detail == 0 else 4, region="hair", up=(0, 0, 1), chart="moustache", density=1.4)
        ids = fit.form.grids[f"moustache{tag}"].ids
        for ring, lip, end in zip(ids, *((LIP, END) if fit.detail == 0 else (LIP[::2], END[::2]))):
            hold(fit.form, ring, {b: s for b, s in (("lip_up", lip), ("corner" + tag, end), ("head", 1 - lip - end)) if s > 1e-6})


def _shell(fit: Fit, part: str, degrees, top, low, depth, *, rows, hang: float = 0.0, chart: str | None = None, gives=None) -> None:
    """``top`` and ``low`` are heights at each of ``degrees``; ``depth(turned, t)`` is how far it stands off,
    ``t`` running down it. ``hang`` is how much of its lower half comes back towards the neck,
    ``gives(turned)`` how much of the jaw's movement a place takes, if not all."""
    head, chin = fit.head, fit.z("under_chin")
    q = np.radians(degrees)
    turned = np.abs(np.asarray(degrees, float))
    front = np.cos(q / 2.05) ** 2
    grid = []
    for t in rows:
        z = top + (low - top) * t
        skin = head.round(q, np.maximum(z, chin + 0.008))
        r = np.hypot(skin[:, 0], skin[:, 1])
        reach = (r + (-0.003 if t else -0.007) + depth(turned, t)) * (1.0 - hang * front * max(0.0, t - 0.45) ** 1.4 / 0.55**1.4) * (1.0 + 0.030 * np.cos(q * 7.0) * t)
        grid.append(np.stack([reach * np.sin(q), reach * np.cos(q), z], axis=1))
    last = grid[-1] * (0.55, 0.55, 1) + (0, 0, 0.016) if hang else np.array(grid[-1])
    if not hang:                                                         # it ends on the skin, and goes in
        skin = head.round(q, np.maximum(low, chin + 0.008), -0.008)
        last = np.c_[skin[:, :2] * np.where(low < chin + 0.008, 0.72, 1.0)[:, None], low + 0.004]
    made = fit.form.grid(part, np.array([*grid, last]), region="hair", density=1.4, chart=chart or part)
    for i, ids in enumerate(made.ids):
        t = rows[min(i, len(rows) - 1)]
        # Its top edge runs under the lip and round the corner of the mouth, and has to go where they go.
        near = 1 - ease(t, 0.0, 0.45)
        chin_ = np.maximum(min(1.0, t * 1.4), 1 - ease(turned, 12, 30))
        for v, f, deg, side in zip(ids, front * chin_ if gives is None else front * chin_ * gives(turned), turned, np.sign(degrees)):
            corner = 0.80 * float(near * math.exp(-(((deg - 24) / (12 if deg < 24 else 20)) ** 2)))
            lip = 0.6 * float(near * (1 - ease(deg, 6, 20)))
            jaw = 0.85 * float(f) * (1 - corner - lip)
            shares = {"corner" + (".R" if side > 0 else ".L"): corner, "lip_low": lip, "jaw": jaw, "head": 1 - corner - lip - jaw}
            hold(fit.form, [v], {b: s for b, s in shares.items() if s > 1e-3})


def _full_depth(most: float, least: float):
    def depth(turned, t):
        front = np.cos(np.radians(turned) / 2.05) ** 2
        return (least + most * front) * (1.0 - (turned / SPAN) ** 5) * math.sin(math.pi * min(1.0, 0.06 + 0.86 * t**0.62))
    return depth


def _cheek_line(fit: Fit, turned) -> np.ndarray:
    """Under the lip, up round the corner of the mouth, along the cheek to the ear."""
    mouth, nose, ear = fit.z("mouth"), fit.z("nose_base"), fit.z("ear")
    lip = mouth - fit.head.lip_low
    return np.interp(turned, [0, 10, 20, 32, 52, 68, SPAN], [lip - 0.005, lip - 0.003, mouth + 0.002, nose - 0.008, nose + 0.002, ear - 0.012, ear - 0.004])


def full(fit: Fit) -> None:
    """Ear to ear and down to a blunt point on the chest."""
    moustache(fit)
    a = np.linspace(-SPAN, SPAN, 21 if fit.detail == 0 else 11)
    chin, jaw, ear = fit.z("under_chin"), fit.z("jaw_corner"), fit.z("ear")
    low = np.interp(np.abs(a), [0, 28, 56, 72, SPAN], [chin - 0.052, chin - 0.040, jaw - 0.030, jaw - 0.012, 0.5 * ear + 0.5 * jaw])
    _shell(fit, "beard", a, _cheek_line(fit, np.abs(a)), low, _full_depth(0.024, 0.007), hang=0.30,
           rows=(0.0, 0.10, 0.28, 0.50, 0.72, 0.90, 1.0) if fit.detail == 0 else (0.0, 0.2, 0.6, 1.0))


def short(fit: Fit) -> None:
    """The same, kept to the shape of the jaw."""
    moustache(fit)
    a = np.linspace(-SPAN, SPAN, 21 if fit.detail == 0 else 11)
    chin, jaw, ear = fit.z("under_chin"), fit.z("jaw_corner"), fit.z("ear")
    low = np.interp(np.abs(a), [0, 28, 56, 72, SPAN], [chin - 0.010, chin - 0.006, jaw - 0.016, jaw - 0.006, 0.5 * ear + 0.5 * jaw])
    _shell(fit, "beard", a, _cheek_line(fit, np.abs(a)), low, _full_depth(0.0085, 0.0055),
           rows=(0.0, 0.12, 0.34, 0.58, 0.80, 1.0) if fit.detail == 0 else (0.0, 0.34, 0.8, 1.0))


def chin(fit: Fit) -> None:
    """A tuft on the chin, and a moustache."""
    moustache(fit)
    a = np.linspace(-34, 34, 9 if fit.detail == 0 else 5)
    lip, under = fit.z("mouth") - fit.head.lip_low, fit.z("under_chin")
    edge = np.abs(a) / 34
    depth = lambda turned, t: (0.0040 + 0.0130 * np.cos(np.radians(turned) * 2.4)) * (1 - 0.85 * (turned / 34) ** 4) * math.sin(math.pi * min(1.0, 0.08 + 0.84 * t**0.7))      # noqa: E731
    _shell(fit, "beard", a, lip - 0.005 - 0.004 * edge**2, under - 0.026 + 0.024 * edge**2, depth, hang=0.22,
           rows=(0.0, 0.14, 0.34, 0.58, 0.82, 1.0) if fit.detail == 0 else (0.0, 0.34, 1.0))


def chops(fit: Fit) -> None:
    """Whiskers down both cheeks to meet the moustache, and a bare chin."""
    moustache(fit)
    jaw, ear = fit.z("jaw_corner"), fit.z("ear")
    for tag, side in ((".R", 1), (".L", -1)):
        a = np.linspace(26, SPAN, 9 if fit.detail == 0 else 5)[::side] * side
        turned = np.abs(a)
        low = np.interp(turned, [26, 40, 56, 72, SPAN], [fit.z("mouth") - 0.007, fit.z("mouth") - 0.018, jaw - 0.018, jaw - 0.010, 0.5 * ear + 0.5 * jaw])
        depth = lambda turned, t: 0.0165 * np.sin(math.pi * np.clip((turned - 24) / 62, 0, 1)) ** 0.7 * math.sin(math.pi * min(1.0, 0.08 + 0.84 * t**0.6))      # noqa: E731
        _shell(fit, f"whiskers{tag}", a, _cheek_line(fit, turned) - 0.002, low, depth, chart="whiskers", gives=lambda turned: np.clip((turned - 26) / 22, 0, 1),      # its tip stays with the moustache
               rows=(0.0, 0.12, 0.34, 0.60, 0.84, 1.0) if fit.detail == 0 else (0.0, 0.34, 1.0))
