"""Acting - poses said the way an animator says them: "arm up", "knee bent ninety".

Everything is written for the right side and mirrored. Directions are the figure's
own: +X its right, +Y ahead, +Z up. Results are :data:`modelgen.skeleton.Pose`
dictionaries; :func:`merge` puts them together.

**The collarbone moves whenever the arm does.** Lifting an arm to vertical is about
two thirds shoulder joint and one third shoulder girdle; a rig whose collarbone stays
put has to fold that last third into the armpit, whatever its weights.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.skeleton import Move, Pose, Skeleton, aim, mirrored, partly, turn

FORWARD = np.array([0.0, 1.0, 0.0])
FINGERS = ("index", "middle", "ring", "pinky")


def merge(*poses: Pose) -> Pose:
    """Later poses add to earlier ones: rotations follow on, shifts sum."""
    out: Pose = {}
    for pose in poses:
        for name, move in pose.items():
            if name in out:
                was = out[name]
                out[name] = Move(move.rotate @ was.rotate, was.shift + move.shift, was.scale * move.scale)
            else:
                out[name] = move
    return out


def both(pose: Pose) -> Pose:
    return merge(pose, mirrored(pose))


def girdle(toward) -> np.ndarray:
    """What the right collarbone does for an arm pointing ``toward``."""
    d = np.asarray(toward, float) / np.linalg.norm(toward)
    lifted = math.degrees(math.acos(max(-1.0, min(1.0, -d[2]))))          # 0 hanging, 180 overhead
    lift = -3.0 + 30.0 * max(0.0, (lifted - 40.0) / 140.0)
    ahead = 14.0 * d[1] * math.sin(math.radians(lifted))
    return turn("z", ahead) @ turn("y", -lift)


def arm(skeleton: Skeleton, toward, *, elbow: float = 0.0, roll: float = 0.0, wrist: float = 0.0, turn_hand: float = 0.0,
        shrug: float = 0.0) -> Pose:
    """The right arm: upper arm pointing ``toward`` (in the chest's axes), ``elbow``
    degrees bent. ``roll`` spins it about its own length (positive swings a bent
    forearm outward), ``turn_hand`` spins the hand (palm forward), ``wrist`` drops it."""
    rest = skeleton["upper_arm.R"].direction
    hinge = np.cross(rest, FORWARD)
    clavicle = turn("y", -shrug) @ girdle(toward)
    upper = aim(rest, clavicle.T @ np.asarray(toward, float)) @ turn(rest, -roll)
    side = np.cross(hinge, rest)
    return {
        "shoulder.R": Move(clavicle), "upper_arm.R": Move(upper), "forearm.R": Move(turn(hinge, elbow)),
        "hand.R": Move(turn(rest, -turn_hand) @ turn(side, wrist)),
    }


def leg(skeleton: Skeleton, *, forward: float = 0.0, out: float = 0.0, knee: float = 0.0, foot: float = 0.0, toes: float = 0.0,
        spin: float = 0.0) -> Pose:
    """The right leg, in degrees: thigh ``forward`` and ``out`` to the side, ``knee``
    bent, ``foot`` and ``toes`` lifted."""
    return {
        "thigh.R": Move(turn("x", forward) @ turn("y", -out) @ turn("z", -spin)), "shin.R": Move(turn("x", -knee)),
        "foot.R": Move(turn("x", foot)), "toes.R": Move(turn("x", toes)),
    }


def stand(skeleton: Skeleton, hips: Move, ankle, *, pitch: float = 0.0, toes: float = 0.0, spin: float = 0.0) -> Pose:
    """The right leg, worked back from where its foot is: ankle at ``ankle``, sole
    pitched (toes up positive). The knee bends as much as it has to, so a planted
    foot stays planted whatever the hips do."""
    hip, knee, foot = (np.asarray(skeleton[b].head) for b in ("thigh.R", "shin.R", "foot.R"))
    centre = np.asarray(skeleton["hips"].head)
    socket = centre + hips.shift + hips.rotate @ (hip - centre)
    want = hips.rotate.T @ (np.asarray(ankle, float) - socket)
    a, b = knee - hip, foot - knee
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    reach = min(np.linalg.norm(want), (la + lb) * 0.9995)
    inside = math.degrees(math.acos(max(-1.0, min(1.0, (reach**2 - la**2 - lb**2) / (2 * la * lb)))))
    already = math.degrees(math.atan2(np.cross(b, a)[0], a @ b))
    shin = turn("x", -(inside - already))
    turned = turn("z", -spin)
    thigh = aim(turned @ (a + shin @ b), want) @ turned
    sole = turn("z", -spin) @ turn("x", pitch)
    return {"thigh.R": Move(thigh), "shin.R": Move(shin), "foot.R": Move((hips.rotate @ thigh @ shin).T @ sole),
            "toes.R": Move(turn("x", toes))}


def grip(skeleton: Skeleton, amount: float = 1.0, *, thumb: float | None = None) -> Pose:
    """The right hand closing: 0 as modelled, 1 a fist."""
    along = skeleton["hand.R"].direction
    curl = FORWARD if np.dot(np.cross(FORWARD, along), (-1, 0, -1)) > 0 else -FORWARD
    pose = {}
    for name in FINGERS:
        for k, degrees in ((1, 68.0), (2, 82.0), (3, 48.0)):
            pose[f"{name}{k}.R"] = Move(turn(curl, degrees * amount))
    t = amount if thumb is None else thumb
    # The thumb comes in under the palm, then folds back across the fingers.
    palm = np.cross(along, curl) if np.cross(along, curl)[2] < 0 else np.cross(curl, along)
    root = skeleton["thumb1.R"].direction
    first = partly(aim(root, along * 0.80 + FORWARD * 0.30 + palm * 0.75), t)
    across = first.T @ -FORWARD
    pose["thumb1.R"] = Move(first)
    for name, degrees in (("thumb2.R", 52.0), ("thumb3.R", 40.0)):
        pose[name] = Move(turn(np.cross(skeleton[name].direction, across), degrees * t))
    return pose


def trunk(*, bend: float = 0.0, lean: float = 0.0, twist: float = 0.0) -> Pose:
    """Hips to chest, in degrees: ``bend`` forward, ``lean`` to the right, ``twist`` to the left."""
    def part(share):
        return Move(turn("z", twist * share) @ turn("y", lean * share) @ turn("x", -bend * share))
    return {"spine": part(0.5), "chest": part(0.5)}


def look(*, down: float = 0.0, left: float = 0.0, tilt: float = 0.0) -> Pose:
    """The head, shared with the neck."""
    def part(share):
        return Move(turn("z", left * share) @ turn("y", tilt * share) @ turn("x", -down * share))
    return {"neck": part(0.4), "head": part(0.6)}


HANG = (0.16, 0.05, -1.0)


def range_of_motion(skeleton: Skeleton) -> dict[str, Pose]:
    """The poses a character has to survive before it is allowed to act."""
    s = skeleton
    hang = both(arm(s, HANG, elbow=12))
    return {
        "arms down": hang,
        "arms level": both(arm(s, (1, 0, 0))),
        "arms up": both(arm(s, (0.22, 0.05, 1))),
        "arms forward": both(arm(s, (0.12, 1, 0))),
        "arms back": both(arm(s, (0.30, -0.75, -0.80))),
        "elbows bent": both(arm(s, (0.30, 0.25, -1), elbow=130)),
        "palms turned": both(arm(s, (0.7, 0.2, -0.7), elbow=60, turn_hand=85)),
        "sitting": merge(hang, both(leg(s, forward=90, out=8, knee=90))),
        "squatting": merge(both(arm(s, (0.2, 1, 0), elbow=20)), both(leg(s, forward=112, out=16, knee=132, foot=26)), trunk(bend=22)),
        "lunging": merge(hang, leg(s, forward=70, knee=75, foot=5), mirrored(leg(s, forward=-28, knee=30, foot=-5, toes=30))),
        "high kick": merge(hang, leg(s, forward=95, knee=8)),
        "twisting": merge(hang, trunk(twist=50), look(left=45)),
        "stooping": merge(hang, trunk(bend=55), look(down=25)),
        "leaning": merge(hang, trunk(lean=30), look(tilt=20)),
        "looking up": merge(hang, look(down=-35)),
        "fists": merge(both(arm(s, (0.5, 0.5, -0.7), elbow=80)), both(grip(s))),
    }
