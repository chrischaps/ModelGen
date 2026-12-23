"""Keeper clips - keeping watch, walking the rocks, and raising the light.

Each clip is ``pose_at(phase)``, phase 0..1, and starts where it ends. Feet are placed
and the legs worked back from them (:func:`modelgen.acting.stand`), so nothing slides
while it stands. Parts do not move together: the chest follows the hips, the head
follows the chest, a hand follows its arm. That lag is most of what reads as weight.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.acting import arm, both, grip, look, merge, stand, trunk
from modelgen.skeleton import Move, Pose, Skeleton, mirrored, turn

TAU = math.tau


def _ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _hold(phase: float, start: float, up: float, down: float, end: float) -> float:
    """0, rising from ``start`` to ``up``, held, falling from ``down`` to ``end``."""
    return _ease((phase - start) / (up - start)) * (1 - _ease((phase - down) / (end - down)))


def _blink(phase: float, *times: float, length: float = 0.018) -> Pose:
    shut = max(max(0.0, 1 - abs((phase - t + 0.5) % 1.0 - 0.5) / length) for t in times)
    return both({"lid.R": Move(turn("x", -58.0 * min(1.0, shut * 1.6)))})


def _legs(skeleton: Skeleton, hips: Move, right: dict, left: dict) -> Pose:
    """Both legs. The left is posed as a right leg in a looking glass."""
    glass = mirrored({"hips": hips})["hips"]
    return merge(stand(skeleton, hips, **right), mirrored(stand(skeleton, glass, **left)))


def _ankle(skeleton: Skeleton) -> np.ndarray:
    return np.asarray(skeleton["foot.R"].head, float)


def _stature(skeleton: Skeleton) -> tuple[float, float]:
    """(leg, foot) lengths against the keeper's. The distances below are his; a
    shorter leg takes a shorter step, or its feet would slide."""
    leg = (skeleton["thigh.R"].head[2] - skeleton["foot.R"].head[2]) / 0.6165
    return leg, skeleton["toes.R"].head[1] / 0.150


# --- Watch: standing, breathing, looking out ------------------------------------------------


def watch(skeleton: Skeleton, phase: float) -> Pose:
    """Two slow breaths. The weight goes from one hip to the other between them."""
    s = skeleton
    breath = 0.5 - 0.5 * math.cos(2 * TAU * phase)
    sway = math.sin(TAU * phase)
    tall, _ = _stature(s)
    hips = Move(turn("y", -1.6 * sway) @ turn("z", 1.5 * sway), tall * np.array([0.014 * sway, 0.004, -0.0035 - 0.0025 * abs(sway)]))
    foot = _ankle(s) + (0.016, 0.0, 0.0)
    gaze = 17.0 * (_hold(phase, 0.12, 0.24, 0.40, 0.52) - _hold(phase, 0.58, 0.68, 0.84, 0.96))
    rest = both(arm(s, (0.25, -0.02 + 0.02 * breath, -1.0), elbow=14 + 3 * breath, roll=-6, wrist=4, shrug=2.2 * breath))
    return merge(
        {"hips": hips}, _legs(s, hips, dict(ankle=foot, spin=9), dict(ankle=foot, spin=9)),
        trunk(bend=3.0 - 2.0 * breath, lean=1.8 * sway),
        {"chest": Move(scale=np.array([1 + 0.012 * breath, 1 + 0.022 * breath, 1.0]))},
        look(down=2.0 - 1.5 * breath, left=gaze, tilt=-1.2 * sway), rest, both(grip(s, 0.30)),
        both({"eye.R": Move(turn("z", 0.0))}), _blink(phase, 0.13, 0.55, 0.59),
        both({"brow.R": Move(shift=np.array([0.0, 0.0, 0.0015 * breath]))}),
    )


# --- Walk ---------------------------------------------------------------------------------------

STANCE = 0.60          # the share of a cycle each foot is down
STEP = 0.42            # metres a planted foot travels under the keeper


def _foot(skeleton: Skeleton, p: float) -> dict:
    """One foot through the cycle: heel strike at 0, flat, heel up, then swung through."""
    ankle = _ankle(skeleton)
    leg, long = _stature(skeleton)
    step = STEP * leg
    heel, ball = np.array([ankle[0], -0.090 * long, 0.0]), np.asarray(skeleton["toes.R"].head)

    def down(s):
        pitch = 20.0 * (1 - _ease(s / 0.16)) - 44.0 * _ease((s - 0.52) / 0.48) ** 1.5
        pivot = heel if pitch > 0 else ball
        where = pivot + turn("x", pitch) @ (ankle - pivot) + np.array([0.0, step * (0.52 - s), 0.0])
        return where, pitch, max(0.0, -pitch)          # it hinges at the toes, which stay flat

    if p < STANCE:
        where, pitch, toes = down(p / STANCE)
        return dict(ankle=where + (-0.012, 0, 0), pitch=pitch, toes=toes, spin=7)
    u = (p - STANCE) / (1 - STANCE)
    (a, pa, ta), (b, pb, _tb) = down(1.0), down(0.0)
    speed = -step / STANCE * (1 - STANCE)                 # leaves and lands at the speed of the ground
    h = lambda t: (2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, 3 * t**2 - 2 * t**3, t**3 - t**2)      # noqa: E731
    w = h(u)
    where = w[0] * a + w[2] * b
    where[1] += (w[1] + w[3]) * speed
    where[2] += 0.050 * leg * math.sin(math.pi * u) ** 1.3
    pitch = pa + (pb - pa) * _ease(u * 1.15)
    return dict(ankle=where + (-0.012, 0, 0), pitch=pitch, toes=ta * (1 - _ease(u * 2.5)), spin=7)


def walk(skeleton: Skeleton, phase: float) -> Pose:
    """A solid man on uneven ground: a roll from side to side, arms a little out."""
    s = skeleton
    c = lambda lag=0.0: math.cos(TAU * (phase - lag))                                 # noqa: E731
    # Over a straight leg in the middle of a step, down between two in the change: the
    # head draws a wave. Too low throughout and he creeps.
    dip = -0.0225 - 0.0165 * math.cos(2 * TAU * (phase - 0.05))
    roll = c(0.30)                                          # +1 with all his weight on the right leg
    hips = Move(turn("z", 7.0 * c(0.02)) @ turn("y", -3.6 * roll) @ turn("x", -3.0), _stature(s)[0] * np.array([0.024 * roll, 0.0, dip]))
    swing = c(0.04)                                         # right leg ahead, so right arm behind
    drag = c(0.11)                                          # the forearm and hand are late

    def limb(forward, late):
        return merge(arm(s, (0.30, 0.02 + 0.40 * forward, -1.0), elbow=24 + 15 * late, roll=-6, wrist=-6 * late), grip(s, 0.42))

    return merge(
        {"hips": hips}, _legs(s, hips, _foot(s, phase), _foot(s, (phase + 0.5) % 1.0)),
        trunk(bend=6.0 + 1.5 * math.cos(2 * TAU * (phase - 0.12)), lean=3.0 * c(0.34), twist=-13.0 * c(0.06)),
        look(down=-4.0 - 2.0 * math.cos(2 * TAU * (phase - 0.18)), left=6.0 * c(0.08), tilt=-2.6 * c(0.36)),
        limb(-swing, -drag), mirrored(limb(swing, drag)), _blink(phase, 0.62, length=0.05),
    )


# --- Raise the light ---------------------------------------------------------------------------------


def raise_light(skeleton: Skeleton, phase: float) -> Pose:
    """He lifts a lantern, leans after it, searches the dark, and lets it down."""
    s = skeleton
    up = _hold(phase, 0.06, 0.24, 0.78, 0.96)
    late = _hold(phase, 0.10, 0.29, 0.80, 0.98)
    dread = math.sin(math.pi * phase) * math.sin(3 * TAU * phase)
    hips = Move(turn("z", 9.0 * up) @ turn("y", -1.5 * up), _stature(s)[0] * np.array([-0.014 * up, 0.022 * up, -0.0035 - 0.006 * up]))
    foot = _ankle(s) + (0.016, 0.0, 0.0)
    low, high = np.array([0.28, 0.02, -1.0]), np.array([0.46, 0.84, -0.02 + 0.05 * dread])
    toward = low / np.linalg.norm(low) * (1 - up) + high / np.linalg.norm(high) * up
    lift = merge(arm(s, toward, elbow=14 + 46 * up + 22 * math.sin(math.pi * up), roll=-6 - 44 * up, wrist=-6 * up, turn_hand=4 * dread),
                 grip(s, 0.95, thumb=0.8))
    shade = arm(s, (0.30, -0.02 - 0.12 * late, -1.0), elbow=14 + 10 * late, roll=-6)
    search = 15.0 * (_hold(phase, 0.32, 0.42, 0.50, 0.60) - _hold(phase, 0.54, 0.64, 0.72, 0.82))
    return merge(
        {"hips": hips}, _legs(s, hips, dict(ankle=foot, spin=9), dict(ankle=foot, spin=9)),
        trunk(bend=3.0 + 7.0 * late, twist=11.0 * late), look(down=2.0 - 8.0 * late, left=search - 8.0 * late, tilt=3.0 * late),
        lift, mirrored(merge(shade, grip(s, 0.35))),
        both({"brow.R": Move(turn("y", 0.0), np.array([0.0, 0.0, 0.0045 * late]))}),
        both({"lid.R": Move(turn("x", 10.0 * late))}), _blink(phase, 0.05, 0.63, 0.97, length=0.014),
    )


def stride(skeleton: Skeleton) -> float:
    """Metres a walking figure covers in one WalkCycle: move it at this over the clip's
    length and its feet hold the ground."""
    return STEP * _stature(skeleton)[0] / STANCE


CLIPS = {"Watch": (watch, 6.0), "WalkCycle": (walk, 1.10), "RaiseLight": (raise_light, 5.0)}
