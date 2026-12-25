"""Keeper clips - keeping watch, walking the rocks, raising the light, and five faces.

Each clip is ``pose_at(phase)``, phase 0..1, and starts where it ends. Feet are placed
and the legs worked back from them (:func:`modelgen.acting.stand`), so nothing slides
while it stands. Parts do not move together: the chest follows the hips, the head
follows the chest, a hand follows its arm. That lag is most of what reads as weight.

The faces (:data:`FACES`) key a face and nothing below it. In Flint each is a layer over whatever the body is
doing: ``layers = [{ clip = "Keeper_Happy", mode = "override", weight = 1.0 }]``, faded in and out by its weight.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.acting import arm, both, grip, look, merge, stand, trunk
from modelgen.feeling import FEELINGS, feel, shut
from modelgen.skeleton import Move, Pose, Skeleton, mirrored, turn

TAU = math.tau


def _ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _hold(phase: float, start: float, up: float, down: float, end: float) -> float:
    """0, rising from ``start`` to ``up``, held, falling from ``down`` to ``end``."""
    return _ease((phase - start) / (up - start)) * (1 - _ease((phase - down) / (end - down)))


def _climb(skeleton: Skeleton, lid: str) -> float:
    """Degrees above level that a lid's edge stands at rest, seen from the middle of its eye."""
    d = skeleton[lid].direction
    return math.degrees(math.atan2(d[2], d[1]))


def blink(skeleton: Skeleton, shut: float) -> Pose:
    """Close the eyes by ``shut`` (0..1): the upper lid does most of it, and they meet low."""
    pose = {}
    for tag in (".R", ".L"):
        up, low = _climb(skeleton, "lid" + tag), _climb(skeleton, "lid_low" + tag)
        meet = low + 0.22 * (up - low)
        # Skinned lids fall short of their bones, so they go further; and each is flat between its rings, so it rides out over the ball.
        out = 0.070 * float(np.linalg.norm(np.subtract(skeleton["lid" + tag].tail, skeleton["lid" + tag].head)))
        pose["lid" + tag] = Move(turn("x", 1.22 * (meet - up) * shut), np.array([0.0, out * shut, 0.0]))
        pose["lid_low" + tag] = Move(turn("x", 1.50 * (meet - low) * shut))
    return pose


def _blink(skeleton: Skeleton, phase: float, *times: float, length: float = 0.018) -> Pose:
    return blink(skeleton, min(1.0, 1.6 * max(max(0.0, 1 - abs((phase - t + 0.5) % 1.0 - 0.5) / length) for t in times)))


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
        both({"eye.R": Move(turn("z", 0.0))}), _blink(s, phase, 0.13, 0.55, 0.59),
        both({"brow.R": Move(shift=np.array([0.0, 0.0, 0.0015 * breath]))}),
    )


# --- Walk ---------------------------------------------------------------------------------------

STANCE = 0.60          # the share of a cycle each foot is down
STEP = 0.54            # metres a planted foot travels under the keeper
# Degrees the knee is bent while its foot is down: nearly straight as the heel lands, giving
# as it takes the weight, straight again as the body goes over it.
KNEE = ((0.0, 5.0), (0.07, 14.0), (0.16, 13.0), (0.27, 6.0))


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


def _round(keys, t: float, period: float) -> float:
    """A smooth curve through (time, value) ``keys`` that repeats every ``period``."""
    x, y = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    x, y = np.concatenate([x - period, x, x + period]), np.concatenate([y, y, y])
    slope = np.gradient(y, x)
    t = t % period
    i = int(np.searchsorted(x, t, side="right")) - 1
    h, u = x[i + 1] - x[i], (t - x[i]) / (x[i + 1] - x[i])
    return float((2 * u**3 - 3 * u**2 + 1) * y[i] + (u**3 - 2 * u**2 + u) * h * slope[i]
                 + (3 * u**2 - 2 * u**3) * y[i + 1] + (u**3 - u**2) * h * slope[i + 1])


def _walking_hips(skeleton: Skeleton, phase: float) -> Move:
    """How the hips turn, tilt and shift in a walk, before they are given a height."""
    c = lambda lag: math.cos(TAU * (phase - lag))                                     # noqa: E731
    roll = c(0.30)                                          # +1 with all his weight on the right leg
    return Move(turn("z", 7.0 * c(0.02)) @ turn("y", -3.6 * roll) @ turn("x", -3.0), _stature(skeleton)[0] * np.array([0.024 * roll, 0.0, 0.0]))


def _drop(skeleton: Skeleton, phase: float, bend: float) -> float:
    """How far the hips must come down at ``phase`` for the right knee to be ``bend``
    degrees bent with its foot where the walk puts it."""
    hip, knee, foot = (np.asarray(skeleton[b].head) for b in ("thigh.R", "shin.R", "foot.R"))
    a, b = np.linalg.norm(knee - hip), np.linalg.norm(foot - knee)
    leg = math.sqrt(a * a + b * b + 2 * a * b * math.cos(math.radians(bend)))
    hips, centre = _walking_hips(skeleton, phase), np.asarray(skeleton["hips"].head)
    socket = centre + hips.shift + hips.rotate @ (hip - centre)
    off = np.asarray(_foot(skeleton, phase)["ankle"]) - socket
    return -float(off[2] + math.sqrt(leg**2 - off[0] ** 2 - off[1] ** 2))


def walk(skeleton: Skeleton, phase: float) -> Pose:
    """A solid man on uneven ground: a roll from side to side, arms a little out."""
    s = skeleton
    c = lambda lag=0.0: math.cos(TAU * (phase - lag))                                 # noqa: E731
    # The body rides over each leg as over a stilt. Its height comes from the leg, so it
    # lands straight whoever's it is; a set drop had every heel landing on a bent knee.
    dip = _round([(p, _drop(s, p, bend)) for p, bend in KNEE], phase, 0.5)
    hips = _walking_hips(s, phase)
    hips = Move(hips.rotate, hips.shift - np.array([0.0, 0.0, dip]))
    swing = c(0.04)                                         # right leg ahead, so right arm behind
    drag = c(0.11)                                          # the forearm and hand are late

    def limb(forward, late):
        return merge(arm(s, (0.30, 0.02 + 0.40 * forward, -1.0), elbow=24 + 15 * late, roll=-6, wrist=-6 * late), grip(s, 0.42))

    return merge(
        {"hips": hips}, _legs(s, hips, _foot(s, phase), _foot(s, (phase + 0.5) % 1.0)),
        trunk(bend=6.0 + 1.5 * math.cos(2 * TAU * (phase - 0.12)), lean=3.0 * c(0.34), twist=-13.0 * c(0.06)),
        look(down=-4.0 - 2.0 * math.cos(2 * TAU * (phase - 0.18)), left=6.0 * c(0.08), tilt=-2.6 * c(0.36)),
        limb(-swing, -drag), mirrored(limb(swing, drag)), _blink(s, phase, 0.62, length=0.05),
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
        both({"lid.R": Move(turn("x", 10.0 * late))}), _blink(s, phase, 0.05, 0.63, 0.97, length=0.014),
    )


def stride(skeleton: Skeleton) -> float:
    """Metres a walking figure covers in one WalkCycle: move it at this over the clip's
    length and its feet hold the ground."""
    return STEP * _stature(skeleton)[0] / STANCE


# --- Faces ----------------------------------------------------------------------------------------------

SECONDS = 4.0
# A held face goes dead, so none of these is: when they blink, how long over it, how much the feeling comes and goes,
# and where the eyes go, in degrees to the left at moments of the clip.
ALIVE: dict[str, dict] = {
    "happy": dict(blinks=(0.36, 0.86), length=0.030, swell=0.12, glances=()),
    "sad": dict(blinks=(0.30, 0.78), length=0.075, swell=0.10, glances=((0.42, 0.72, -7.0),)),
    "angry": dict(blinks=(0.62,), length=0.026, swell=0.08, glances=()),
    "afraid": dict(blinks=(0.18, 0.23, 0.70), length=0.022, swell=0.10, glances=((0.28, 0.46, 13.0), (0.50, 0.66, -13.0)), shake=0.05),
    "surprised": dict(blinks=(0.55, 0.61), length=0.024, swell=0.10, glances=()),
}


def face(feeling: str):
    """A clip of one feeling, at full strength from end to end: its layer's weight brings it on."""
    alive = ALIVE[feeling]

    def pose(skeleton: Skeleton, phase: float) -> Pose:
        much = 1.0 - alive["swell"] * (0.5 - 0.5 * math.cos(TAU * phase)) + alive.get("shake", 0.0) * math.sin(14 * TAU * phase) * math.sin(math.pi * phase) ** 2
        aside = sum(degrees * _hold(phase, start, start + 0.04, end - 0.04, end) for start, end, degrees in alive["glances"])
        made = feel(skeleton, feeling, much)
        for tag in (".R", ".L"):
            made["eye" + tag] = Move(turn("z", aside) @ made["eye" + tag].rotate)
        closed = min(1.0, 1.5 * max(max(0.0, 1 - abs(phase - t) / alive["length"]) for t in alive["blinks"]))
        return shut(skeleton, made, closed)

    return pose


CLIPS = {"Watch": (watch, 6.0), "WalkCycle": (walk, 1.10), "RaiseLight": (raise_light, 5.0)}
FACES = {name.capitalize(): (face(name), SECONDS) for name in FEELINGS}
