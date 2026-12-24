"""Glasses - frames measured from the eyes, resting on the nose and the ears. There is no glass in
them: at this size nobody can tell, and it would cost every character a second material."""

from __future__ import annotations

import math

import numpy as np

from modelgen.parts.fit import Fit

CLEAR = 0.0024             # metres between a frame and any skin


def _frames(fit: Fit, outline, *, wire: float, down: float = 0.0, tall: float = 1.0) -> None:
    """``outline(t)`` is a lens's edge as (across, up), each -1..1, from the outer side over the top."""
    head, form = fit.head, fit.form
    n = 14 if fit.detail == 0 else 8
    t = math.tau * np.arange(n) / n
    across, up = outline(t)
    inner_most = 0.0078
    half = min(1.20 * head.eye_w + 0.0030, float(head.eye[0]) - inner_most)
    sides, inner = 4 if fit.detail == 0 else 3, []
    lens = []
    for side in (1, -1):
        eye = head.spot("eye", side)
        x, z = eye[0] + side * half * across, eye[2] - down + half * tall * up
        # One flat plane for each lens, leaning back towards the ear, as far forward as the nearest skin asks.
        look = np.array([1.0, 0.7, 0.35, 0.0])
        px, pz = ((eye[k] + (v - eye[k]) * look[:, None]).ravel() for k, v in ((0, x), (2, z)))
        skin = head.front(px, pz)[:, 1]
        skin = np.where(np.hypot(px - eye[0], pz - eye[2]) < 1.02 * head.eye_w, np.maximum(skin, eye[1] + 1.13 * head.ball), skin)
        brow = np.exp(-(((pz - fit.z("brow")) / 0.0055) ** 2)) * (0.0085 if fit.wears.brows != "none" else 0.0)
        lean = -0.20 * (np.abs(px) - abs(eye[0]))
        y = (skin + brow - lean).max() + CLEAR + wire
        lens.append((x, y - 0.20 * (np.abs(x) - abs(eye[0])), z))
    for (tag, side), (x, y, z) in zip(((".R", 1), (".L", -1)), lens):
        path = np.stack([x, y, z], axis=1)
        path = path if side > 0 else path[::-1]
        form.tube(f"rim{tag}", path, radius=wire, sides=sides, region="frames", up=(0, 1, 0), closed=True, chart="rim", density=0.7)
        k = int(np.argmin(np.abs(x)))
        inner.append(np.array([x[k], y[k], z[k]]))
        _arm(fit, tag, side, np.array([x[0], y[0], z[0]]), wire)
    a, b = inner
    top = head.front(0.0, max(a[2], b[2]) + 0.002)[0]
    middle = np.array([(a[0] + b[0]) / 2, max(top[1] + CLEAR + wire, (a[1] + b[1]) / 2 + 0.002), top[2]])
    form.tube("bridge", [a, middle, b], radius=wire * 1.1, sides=sides, region="frames", up=(0, 0, 1), caps=False, density=0.7)
    fit.fix("rim.R", "rim.L", "bridge")


def _arm(fit: Fit, tag: str, side: int, hinge: np.ndarray, wire: float) -> None:
    """From the hinge back along the temple, over the ear and down behind it."""
    head = fit.head
    ear = head.spot("ear", side)
    over = np.array([ear[0], ear[1] + 0.004, ear[2] + 0.021 * head.ear_size])
    turn = np.degrees(np.arctan2(np.abs([hinge[0], over[0]]), [hinge[1], over[1]]))
    points = [hinge]
    for share in (0.34, 0.70, 1.0) if fit.detail == 0 else (0.45, 1.0):
        q = math.radians(turn[0] + (turn[1] - turn[0]) * share)
        z = hinge[2] + (over[2] - hinge[2]) * share
        straight = hinge + (over - hinge) * share
        skin = head.round(side * q, z, CLEAR + wire)[0]
        points.append(skin if share == 1.0 or np.hypot(*skin[:2]) > np.hypot(*straight[:2]) else straight)
    back = head.round(side * math.radians(turn[1] + 18), ear[2] + 0.012 * head.ear_size, wire + 0.001)[0]
    fit.form.tube(f"arm{tag}", [*points, back], radius=wire * 1.05, sides=4 if fit.detail == 0 else 3, region="frames", up=(0, 0, 1), chart="arm", density=0.7)
    fit.fix(f"arm{tag}")


def _power(t, p):
    c, s = np.cos(t), np.sin(t)
    return np.sign(c) * np.abs(c) ** p, np.sign(s) * np.abs(s) ** p


def round_(fit: Fit) -> None:
    _frames(fit, lambda t: _power(t, 1.0), wire=0.00125, tall=0.96)


def square(fit: Fit) -> None:
    _frames(fit, lambda t: _power(t, 0.55), wire=0.00230, tall=0.74)


def half(fit: Fit) -> None:
    """For reading, and for looking over."""
    def outline(t):
        x, z = _power(t, 0.9)
        return x, np.where(z > 0, 0.16 * z, z)
    _frames(fit, outline, wire=0.00125, down=0.0085, tall=0.86)
