"""Plan - the figure everybody is cut from: its measurements, and how a ring is drawn round it.

Skeleton, hands, clothes and paint all read these, so they agree on where an elbow is. Nothing here
is anybody's in particular: :meth:`modelgen.generators.keeper.KeeperSpec.place` carries the plan to a person.

Faces +Y, right side on +X, feet on the ground plane. Metres.
"""

from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
FORWARD = np.array([0.0, 1.0, 0.0])
ARM = np.array([math.cos(math.radians(45)), 0.0, -math.sin(math.radians(45))])   # the A-pose
ARM_BACK = np.array([-ARM[2], 0.0, ARM[0]])       # the back of the hand: up and out

SHOULDER = np.array([0.172, 0.0, 1.245])
UPPER, FOREARM = 0.270, 0.225                     # shoulder to elbow, elbow to wrist
WRIST = SHOULDER + ARM * (UPPER + FOREARM)
HIP = np.array([0.095, 0.0, 0.790])
KNEE_Z, ANKLE_Z = 0.455, 0.105
NECK = np.array([0.0, -0.008, 1.325])
SKULL = np.array([0.0, -0.005, 1.385])


def section(front, back, half: float, n: int, *, square: float = 2.0, x: float = 0.0, lift: float = 0.0,
            step: int = 1, turn=None) -> np.ndarray:
    """One ring, drawn as an artist's two views: its front and back points (y, z) in
    the side view and its half width in the front view. Starts at the back and runs
    to the figure's right. ``square`` above 2 fills the corners; ``lift`` raises the sides.
    ``turn`` gives the places round it, in radians from the back, when they are not even."""
    t = (2 * math.pi * np.arange(0, n) / n if turn is None else np.asarray(turn, float))[::step]
    curve = lambda v: np.sign(v) * np.abs(v) ** (2.0 / square)                     # noqa: E731
    along, side = curve(-np.cos(t)), curve(np.sin(t))
    front, back = np.asarray(front, float), np.asarray(back, float)
    yz = (front + back) / 2 + along[:, None] * (front - back) / 2
    return np.stack([x + half * side, yz[:, 0], yz[:, 1] + lift * side**2], axis=1)


def hoop(center, down, forward, radius, n: int, *, step: int = 1) -> np.ndarray:
    """A ring round a limb, from its underside, by the front, over the top."""
    t = 2 * math.pi * np.arange(0, n, step) / n
    return np.asarray(center) + np.cos(t)[:, None] * radius * np.asarray(down) + np.sin(t)[:, None] * radius * np.asarray(forward)


def ease(v, a: float, b: float):
    """0 below ``a``, 1 above ``b``, smoothly between."""
    t = np.clip((np.asarray(v, float) - a) / (b - a), 0, 1)
    return t**2 * (3 - 2 * t)


def bell(v, middle: float, wide: float):
    return np.exp(-(((np.asarray(v, float) - middle) / wide) ** 2))
