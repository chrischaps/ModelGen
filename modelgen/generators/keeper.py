"""Keeper - a lighthouse keeper: watch cap, beard, roll-neck, sea boots.

A stylised, animated character inside a *character's* budget, not a hero's. The body
is a fixed plan (:func:`keeper_form`): the same rings in the same order for every
figure, so weights, UVs and clothes hold for any :class:`KeeperSpec`.

How it is put together, and why:

* **He is his clothes.** Sweater, trousers, boots, hands and head are separate skins
  that tuck into each other (wrist into cuff, shin into boot). There is no hidden body
  to pay for, and no seam has to be modelled where a real one is.
* **Bound in an A-pose**, arms 45 degrees down: halfway between hanging and level, so
  a shoulder never has to travel further than half its range.
* **Each sleeve grows from a hole** in the sweater, 12 vertices round, and its first
  ring is tilted halfway to the arm's own angle, as an armscye is cut.
* **Three rings at each elbow and knee**, close together inside the bend and further
  apart outside it, where the skin has to stretch.
* **Every count is even**, so the lighter level is every second ring and every second
  place around: the same plan, a third of the triangles.

Faces +Y, right side on +X, feet on the ground plane. Metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from modelgen.asset import AssetSpec
from modelgen.form import Form
from modelgen.skeleton import Bone, Skeleton
from modelgen.skin import hold, share_with, spread, tidy

UP = np.array([0.0, 0.0, 1.0])
FORWARD = np.array([0.0, 1.0, 0.0])
ARM = np.array([math.cos(math.radians(45)), 0.0, -math.sin(math.radians(45))])   # the A-pose
ARM_BACK = np.array([-ARM[2], 0.0, ARM[0]])       # the back of the hand: up and out

SHOULDER = np.array([0.172, 0.0, 1.245])
UPPER, FOREARM = 0.270, 0.225                     # shoulder to elbow, elbow to wrist
HIP = np.array([0.095, 0.0, 0.790])
KNEE_Z, ANKLE_Z = 0.455, 0.105


@dataclass(frozen=True)
class KeeperSpec:
    """What may change from one figure to the next, as multiples of the plan. The
    defaults are the keeper: short in the leg, broad in the beam, a big head."""

    height: float = 1.0
    legs: float = 0.90         # length below the hip
    girth: float = 1.06        # round the trunk
    shoulders: float = 0.98
    head: float = 1.14
    beard: bool = True

    sweater: tuple[float, float, float] = (0.045, 0.075, 0.120)
    trousers: tuple[float, float, float] = (0.060, 0.052, 0.045)
    boots: tuple[float, float, float] = (0.230, 0.135, 0.022)
    cap: tuple[float, float, float] = (0.330, 0.055, 0.030)
    hair: tuple[float, float, float] = (0.560, 0.530, 0.490)
    skin: tuple[float, float, float] = (0.560, 0.270, 0.170)
    iris: tuple[float, float, float] = (0.080, 0.200, 0.260)

    def place(self, points) -> np.ndarray:
        """Carry points of the plan to this figure: the one place proportions are
        applied, so the skin and the joints under it always move together."""
        p = np.array(points, float).reshape(-1, 3)
        x, y, z = p.T.copy()
        ease = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))  # noqa: E731
        trunk = ease(z, 0.70, 0.86) * (1 - ease(z, 1.24, 1.33)) * (1 - ease(np.abs(x), 0.17, 0.24))
        x *= 1 + (self.girth - 1) * trunk
        y *= 1 + (self.girth - 1) * trunk
        x += np.sign(x) * (self.shoulders - 1 + (self.girth - 1) * 0.6) * 0.172 * ease(np.abs(x), 0.06, 0.18) * ease(z, 0.0, 1.0)
        head = ease(z, 1.33, 1.40) * (np.abs(x) < 0.17)
        x *= 1 + (self.head - 1) * head
        y *= 1 + (self.head - 1) * head
        z += (self.head - 1) * head * (z - 1.37)
        hip = HIP[2]
        z = np.where(z < hip, z * self.legs, z + hip * (self.legs - 1))
        return np.stack([x, y, z], axis=1) * self.height


# The same plan, three people. Everything but these numbers is shared.
PRESETS: dict[str, KeeperSpec] = {
    "keeper": KeeperSpec(),
    "mate": KeeperSpec(height=1.03, legs=1.10, girth=0.80, shoulders=0.92, head=0.98, sweater=(0.150, 0.130, 0.095),
                       trousers=(0.030, 0.038, 0.055), boots=(0.035, 0.035, 0.038), cap=(0.035, 0.075, 0.085), hair=(0.250, 0.085, 0.028),
                       iris=(0.110, 0.180, 0.070)),
    "boy": KeeperSpec(height=0.74, legs=0.84, girth=0.92, shoulders=0.88, head=1.42, beard=False, sweater=(0.330, 0.090, 0.045),
                      trousers=(0.055, 0.065, 0.085), boots=(0.045, 0.110, 0.095), cap=(0.330, 0.210, 0.060), hair=(0.140, 0.070, 0.030),
                      skin=(0.500, 0.250, 0.160), iris=(0.120, 0.060, 0.025)),
}


# --- Laying out rings ----------------------------------------------------------------


def section(front, back, half: float, n: int, *, square: float = 2.0, x: float = 0.0, lift: float = 0.0,
            step: int = 1) -> np.ndarray:
    """One ring, drawn as an artist's two views: its front and back points (y, z) in
    the side view and its half width in the front view. Starts at the back and runs
    to the figure's right. ``square`` above 2 fills the corners; ``lift`` raises the sides."""
    t = 2 * math.pi * np.arange(0, n, step) / n
    curve = lambda v: np.sign(v) * np.abs(v) ** (2.0 / square)                     # noqa: E731
    along, side = curve(-np.cos(t)), curve(np.sin(t))
    front, back = np.asarray(front, float), np.asarray(back, float)
    yz = (front + back) / 2 + along[:, None] * (front - back) / 2
    return np.stack([x + half * side, yz[:, 0], yz[:, 1] + lift * side**2], axis=1)


def hoop(center, down, forward, radius, n: int, *, step: int = 1) -> np.ndarray:
    """A ring round a limb, from its underside, by the front, over the top."""
    t = 2 * math.pi * np.arange(0, n, step) / n
    return np.asarray(center) + np.cos(t)[:, None] * radius * np.asarray(down) + np.sin(t)[:, None] * radius * np.asarray(forward)


# Sweater: (front (y, z), back (y, z), half width, squareness, side lift), hem to neck.
SWEATER = (
    ((0.128, 0.845), (-0.126, 0.845), 0.168, 2.3, 0.000),     # tucked up inside
    ((0.150, 0.800), (-0.146, 0.805), 0.190, 2.3, 0.000),     # the hem
    ((0.158, 0.850), (-0.146, 0.855), 0.192, 2.3, 0.000),
    ((0.163, 0.925), (-0.138, 0.925), 0.188, 2.3, 0.000),
    ((0.160, 1.000), (-0.132, 1.000), 0.186, 2.4, 0.000),
    ((0.154, 1.080), (-0.137, 1.080), 0.192, 2.5, 0.000),
    ((0.146, 1.155), (-0.143, 1.160), 0.196, 2.5, -0.006),    # the bottom of the armhole
    ((0.130, 1.220), (-0.140, 1.235), 0.184, 2.5, 0.000),
    ((0.104, 1.272), (-0.118, 1.298), 0.150, 2.4, 0.013),     # the top of it
    ((0.080, 1.302), (-0.092, 1.328), 0.108, 2.1, 0.008),
    ((0.066, 1.318), (-0.076, 1.342), 0.074, 2.0, 0.008),     # the neck
)
HOLE = range(4, 8)              # the armhole's columns (of 24) and rows
HOLE_ROWS = range(6, 8)

# Sleeve: distance along the arm, radius. The first two rings are placed by hand.
SLEEVE = (
    (0.150, 0.0625), (0.205, 0.0585), (0.243, 0.0565), (UPPER, 0.0570), (0.297, 0.0560), (0.345, 0.0560),
    (0.400, 0.0540), (0.448, 0.0510), (0.478, 0.0545), (0.476, 0.0400),
)

# Trousers: hips, then one leg down into the boot (z, centre x, half width, front y, back y).
HIPS = (
    ((0.128, 0.900), (-0.122, 0.900), 0.166, 2.3, 0.0),
    ((0.134, 0.835), (-0.134, 0.835), 0.176, 2.3, 0.0),
    ((0.126, 0.775), (-0.138, 0.780), 0.184, 2.3, 0.0),
    ((0.112, 0.735), (-0.124, 0.735), 0.186, 2.3, -0.012),
)
LEG = (
    (0.690, 0.0970, 0.0900, 0.106, -0.112), (0.630, 0.0980, 0.0880, 0.102, -0.100),
    (0.560, 0.0990, 0.0820, 0.096, -0.088), (0.498, 0.1000, 0.0770, 0.090, -0.080),
    (KNEE_Z, 0.1000, 0.0750, 0.088, -0.076), (0.412, 0.1000, 0.0740, 0.082, -0.076),
    (0.350, 0.1000, 0.0720, 0.076, -0.080), (0.280, 0.1000, 0.0640, 0.066, -0.070),
)

# Boot: front and back points in the side view, half width, squareness; top to toe.
BOOT = (
    ((0.066, 0.290), (-0.070, 0.290), 0.0640, 2.1), ((0.094, 0.345), (-0.092, 0.350), 0.0900, 2.1),
    ((0.095, 0.318), (-0.094, 0.322), 0.0905, 2.1), ((0.084, 0.255), (-0.084, 0.255), 0.0810, 2.1),
    ((0.074, 0.180), (-0.076, 0.170), 0.0700, 2.1), ((0.080, 0.135), (-0.084, 0.098), 0.0660, 2.2),
    ((0.106, 0.116), (-0.094, 0.026), 0.0660, 2.4), ((0.142, 0.103), (-0.030, 0.022), 0.0650, 2.6),
    ((0.182, 0.094), (0.050, 0.022), 0.0700, 2.7), ((0.222, 0.086), (0.130, 0.022), 0.0740, 2.6),
    ((0.255, 0.070), (0.195, 0.022), 0.0670, 2.4), ((0.274, 0.046), (0.245, 0.024), 0.0450, 2.2),
)

# Head, throat to crown: front, back, half width. The cap hides everything above.
HEAD = (
    ((0.050, 1.300), (-0.060, 1.320), 0.058), ((0.052, 1.350), (-0.066, 1.360), 0.058),
    ((0.094, 1.374), (-0.080, 1.385), 0.080), ((0.118, 1.398), (-0.102, 1.410), 0.096),
    ((0.126, 1.430), (-0.118, 1.435), 0.108), ((0.129, 1.462), (-0.126, 1.462), 0.114),
    ((0.130, 1.490), (-0.130, 1.490), 0.118), ((0.127, 1.515), (-0.132, 1.515), 0.119),
    ((0.124, 1.538), (-0.132, 1.538), 0.119), ((0.123, 1.562), (-0.131, 1.562), 0.117),
    ((0.118, 1.590), (-0.126, 1.590), 0.112), ((0.108, 1.618), (-0.116, 1.618), 0.102),
)
NECK = np.array([0.0, -0.008, 1.325])
SKULL = np.array([0.0, -0.005, 1.385])
EYE = np.array([0.0445, 0.0, 1.522])


def _bump(p: np.ndarray, center, radii, push) -> np.ndarray:
    """Push the surface by ``push`` where it is near ``center``, fading over ``radii``."""
    d = (((p - np.asarray(center)) / np.asarray(radii)) ** 2).sum(axis=-1)
    return p + np.exp(-d)[..., None] * np.asarray(push)


def _head_rows(step: int = 1) -> np.ndarray:
    rows = np.array([section(f, b, w, 20, square=2.15, step=step) for f, b, w in HEAD])
    for side in (1, -1):
        rows = _bump(rows, (side * EYE[0], 0.125, EYE[2]), (0.026, 0.05, 0.020), (0, -0.011, 0))            # sockets
        rows = _bump(rows, (side * 0.062, 0.110, 1.482), (0.028, 0.05, 0.022), (side * 0.004, 0.009, 0))     # cheeks
        rows = _bump(rows, (side * 0.040, 0.125, 1.556), (0.034, 0.05, 0.012), (0, 0.006, 0))                # brow
    return rows


def face_front(x: float, z: float) -> float:
    """How far forward the face stands at (x, z): where to set things on it."""
    rows = _head_rows()
    front = rows[:, 5:16]                                  # the forward half, right to left
    ys = [np.interp(x, r[::-1, 0], r[::-1, 1]) for r in front]
    return float(np.interp(z, front[:, 5, 2], ys))


# --- Joints ------------------------------------------------------------------------------


def keeper_joints() -> dict[str, np.ndarray]:
    """Right side and centre, in the plan's own measurements."""
    elbow, wrist = SHOULDER + ARM * UPPER, SHOULDER + ARM * (UPPER + FOREARM)
    knee, ankle = np.array([0.099, 0.004, KNEE_Z]), np.array([0.100, -0.008, ANKLE_Z])
    joints = {
        "root": np.zeros(3), "hips": np.array([0, 0, 0.800]), "spine": np.array([0, -0.004, 0.930]),
        "chest": np.array([0, -0.010, 1.075]), "neck": NECK, "head": SKULL, "head_tip": np.array([0, -0.005, 1.700]),
        "clavicle": np.array([0.030, 0.012, 1.275]), "shoulder": SHOULDER, "elbow": elbow, "wrist": wrist,
        "hand_tip": wrist + ARM * 0.09, "hip": HIP, "knee": knee, "ankle": ankle,
        "ball": np.array([0.100, 0.150, 0.030]), "toe_tip": np.array([0.100, 0.265, 0.030]),
        "jaw": np.array([0, 0.020, 1.455]), "jaw_tip": np.array([0, 0.120, 1.400]),
        "eye": np.array([EYE[0], face_front(EYE[0], EYE[2]) - 0.010, EYE[2]]),
        "brow": np.array([0.042, 0.118, 1.560]),
    }
    for name, finger in fingers().items():
        for k, p in enumerate(finger["joints"]):
            joints[f"{name}{k}"] = p
    return joints


def keeper_skeleton(spec: KeeperSpec | None = None) -> Skeleton:
    spec = spec or KeeperSpec()
    j = {k: tuple(spec.place(v)[0]) for k, v in keeper_joints().items()}
    up = lambda p, d=0.05: (p[0], p[1], p[2] + d)                                   # noqa: E731
    centre = [
        Bone("root", None, j["root"], (0, 0.15, 0), deform=False), Bone("hips", "root", j["hips"], j["spine"]),
        Bone("spine", "hips", j["spine"], j["chest"]), Bone("chest", "spine", j["chest"], j["neck"]),
        Bone("neck", "chest", j["neck"], j["head"]), Bone("head", "neck", j["head"], j["head_tip"]),
        Bone("jaw", "head", j["jaw"], j["jaw_tip"]),
    ]
    side = [
        Bone("eye", "head", j["eye"], tuple(np.add(j["eye"], (0, 0.03, 0)))),
        Bone("lid", "head", j["eye"], tuple(np.add(j["eye"], (0, 0.03, 0.01)))),
        Bone("brow", "head", j["brow"], tuple(np.add(j["brow"], (0, 0.03, 0)))),
        Bone("shoulder", "chest", j["clavicle"], j["shoulder"]),
        Bone("shoulder_half", "shoulder", j["shoulder"], up(j["shoulder"]), follow=("part", "upper_arm", 0.5)),
        Bone("upper_arm_swing", "shoulder", j["shoulder"], j["elbow"], follow=("swing", "upper_arm", 1.0)),
        Bone("upper_arm", "shoulder", j["shoulder"], j["elbow"]),
        Bone("elbow_half", "upper_arm", j["elbow"], up(j["elbow"]), follow=("part", "forearm", 0.5)),
        Bone("forearm", "upper_arm", j["elbow"], j["wrist"]),
        Bone("forearm_twist", "forearm", tuple(np.mean([j["elbow"], j["wrist"]], axis=0)), j["wrist"],
             follow=("twist", "hand", 0.6)),
        Bone("hand", "forearm", j["wrist"], j["hand_tip"]),
    ]
    for name in fingers():
        for k in range(3):
            side.append(Bone(f"{name}{k + 1}", "hand" if k == 0 else f"{name}{k}", j[f"{name}{k}"], j[f"{name}{k + 1}"]))
    side += [
        Bone("hip_half", "hips", j["hip"], up(j["hip"]), follow=("part", "thigh", 0.5)),
        Bone("thigh", "hips", j["hip"], j["knee"]),
        Bone("knee_half", "thigh", j["knee"], up(j["knee"]), follow=("part", "shin", 0.5)),
        Bone("shin", "thigh", j["knee"], j["ankle"]),
        Bone("foot", "shin", j["ankle"], j["ball"]), Bone("toes", "foot", j["ball"], j["toe_tip"]),
    ]
    own = {b.name for b in side}
    flip = lambda p: (-p[0], p[1], p[2])                                             # noqa: E731
    bones = list(centre)
    for tag, turn_ in ((".R", lambda p: p), (".L", flip)):
        for b in side:
            follow = b.follow and (b.follow[0], b.follow[1] + tag, b.follow[2])
            parent = b.parent + tag if b.parent in own else b.parent
            bones.append(Bone(b.name + tag, parent, turn_(b.head), turn_(b.tail), follow, b.deform))
    return Skeleton(bones)


# --- Hands ---------------------------------------------------------------------------------

WRIST = SHOULDER + ARM * (UPPER + FOREARM)
FINGER_PLAN = {               # across the palm (thumb side +1), knuckle distance, length, radius
    "index": (0.75, 0.092, 0.074, 0.0125), "middle": (0.25, 0.097, 0.080, 0.0130),
    "ring": (-0.25, 0.093, 0.075, 0.0125), "pinky": (-0.75, 0.084, 0.060, 0.0112),
}
HAND = 1.18                   # hands a size too big: they carry the acting
PALM = 0.0480                 # half its width at the knuckles
CURL = 14.0                   # degrees each finger joint rests bent


def _hand(a: float, across: float, back: float) -> np.ndarray:
    """A point by distance along the hand, across it (towards the thumb) and off its back."""
    return WRIST + HAND * (ARM * a + FORWARD * across + ARM_BACK * back)


def fingers() -> dict[str, dict]:
    """Each finger's joints (knuckle, two bends, tip) and thickness."""
    out = {}
    for name, (across, start, length, radius) in FINGER_PLAN.items():
        p, angle, joints = np.array([start, across * PALM, 0.0]), 4.0, []
        joints.append(_hand(*p))
        for share in (0.44, 0.30, 0.26):
            angle += CURL
            p = p + length * share * np.array([math.cos(math.radians(angle)), 0.05 * across, -math.sin(math.radians(angle))])
            joints.append(_hand(*p))
        out[name] = {"joints": joints, "radius": radius * HAND}
    out["thumb"] = {"joints": [_hand(0.014, 0.016, -0.008), _hand(0.052, 0.053, -0.018), _hand(0.080, 0.069, -0.024),
                               _hand(0.103, 0.076, -0.028)], "radius": 0.0150 * HAND}
    return out


def _build_hand(form: Form, tag: str, side: int, detail: int) -> None:
    flip = side < 0
    m = np.array([side, 1, 1])
    region = "skin"
    keep = range(0, 9) if detail == 0 else range(0, 9, 2)
    rows = []
    for a, width, thick, arch in ((-0.030, 0.0300, 0.0245, 0.0), (0.004, 0.0330, 0.0240, 0.0), (0.045, 0.0440, 0.0230, 0.002),
                                  (0.082, PALM, 0.0190, 0.004)):
        ring = []
        for face in (1, -1):
            for i in (keep if face > 0 else reversed(keep)):
                t = 1 - i / 4.0                                      # thumb side to little finger
                reach = a + (0.012 * (1 - (t - 0.2) ** 2) if a > 0.06 else 0.0)
                h = thick * math.sqrt(max(0.0, 1 - 0.72 * t * t))
                ring.append(_hand(reach, t * width, face * h + arch * (1 - t * t)))
        rows.append(ring)
    if detail:
        rows = [rows[0], rows[2], rows[3]]
    palm = form.grid(f"palm{tag}", np.array(rows) * m, region=region, wrap=True, chart="palm", flip=flip, density=1.15)
    along = [0.0, 0.33, 0.44, 0.56, 0.74, 0.90, 1.0] if detail == 0 else [0.0, 0.44, 0.74, 1.0]
    count = len(keep)
    span = 2 if detail == 0 else 1
    for k, name in enumerate(FINGER_PLAN):
        plan = fingers()[name]
        top = [k * span + i for i in range(span + 1)]
        under = [2 * count - 1 - i for i in reversed(top)]
        base = [palm.ring(-1)[i] for i in top + under]
        _finger(form, name + tag, plan, along[1:], base, m, flip, detail, region)
    thumb = fingers()["thumb"]
    _finger(form, "thumb" + tag, thumb, [0.02, *along[1:]], None, m, flip, detail, region)


def _finger(form, part, plan, along, base, m, flip, detail, region) -> None:
    joints, radius = np.array(plan["joints"]), plan["radius"]
    lengths = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(joints, axis=0), axis=1))])
    sides = 6 if detail == 0 else 4
    rows = [] if base is None else [np.array([form.points[v] for v in base]) * m]
    for t in along:
        s = t * lengths[-1]
        c = np.stack([np.interp(s, lengths, joints[:, q]) for q in range(3)], axis=0)
        k = min(int(np.searchsorted(lengths, s, side="right")) - 1, 2)
        d = joints[k + 1] - joints[k]
        d = d / np.linalg.norm(d)
        across = FORWARD - d * (FORWARD @ d)
        across /= np.linalg.norm(across)
        back = np.cross(across, d)
        back = back if back @ ARM_BACK > 0 else -back
        r = radius * (1.0 if t < 0.8 else 0.90 if t < 0.95 else 0.52)
        if base is None:                                  # the thumb swells into the ball of the palm
            r *= 1.0 + 0.30 * max(0.0, 1 - t / 0.44)
        # Same order as the palm: over the back from the thumb side, then home underneath.
        angles = (35, 90, 145, 215, 270, 325) if sides == 6 else (45, 135, 225, 315)
        rows.append(np.array([c + r * (math.cos(math.radians(q)) * across + math.sin(math.radians(q)) * back) for q in angles]))
    grid = form.grid(part, np.array(rows) * m, region=region, wrap=True, first=base, flip=flip, chart=part[:-2], density=1.15)
    end = joints[-1] - joints[-2]
    form.disc(f"{part}_tip", grid.ring(-1), region=region, facing=end * m, chart="fingertip", hard=False)


# --- The figure -----------------------------------------------------------------------------


def keeper_form(spec: KeeperSpec | None = None, detail: int = 0, name: str = "Keeper") -> Form:
    """Lay out the figure at level of detail ``detail`` (0 or 1) and weight it."""
    if detail not in (0, 1):
        raise ValueError("the keeper is planned at two levels, 0 and 1")
    spec = spec or KeeperSpec()
    form = Form(name)
    step = 1 + detail
    _trunk(form, step)
    _legs(form, step)
    for tag, side in ((".R", 1), (".L", -1)):
        _build_hand(form, tag, side, detail)
        _boot(form, tag, side, step)
    _head(form, detail, spec.beard)
    _weights(form, step)
    form.points = list(spec.place(form.points))
    return form


def _trunk(form: Form, step: int) -> None:
    rows = np.array([section(f, b, w, 24, square=q, lift=up, step=step) for f, b, w, q, up in SWEATER])
    if step == 2:
        rows[0] = rows[1]                      # the light level has no tucked hem, so it ends at the hem itself
    rows = rows[::step]
    holes = {(i, j) for side in (0, 12) for i in range(6 // step, 8 // step) for j in range((side + 4) // step, (side + 8) // step)}
    body = form.grid("sweater", rows, region=lambda i, j: None if (i, j) in holes else "knit", wrap=True,
                     stations=_shares(SWEATER)[::step])
    lo, mid, hi = 6 // step, 7, 8 // step
    c = lambda j: j // step                                                         # noqa: E731
    for tag, side in ((".R", 1), (".L", -1)):
        at = lambda i, j: int(body.ids[i, c(j if side > 0 else (24 - j) % 24)])      # noqa: E731
        around = [(lo, 6), (lo, 7), (lo, 8), (mid, 8), (hi, 8), (hi, 7), (hi, 6), (hi, 5), (hi, 4), (mid, 4), (lo, 4), (lo, 5)]
        ring = [at(i, j) for i, j in around[::step]]
        m = np.array([side, 1, 1])
        rows = [np.array([form.points[v] for v in ring]) * m]
        # Two rings turn the hole's upright plane into the arm's own.
        for centre, tilt, r in (((0.211, 0.0, 1.201), 10, 0.0660), ((0.244, 0.0, 1.168), 28, 0.0640)):
            down = np.array([-math.sin(math.radians(tilt)), 0, -math.cos(math.radians(tilt))])
            rows.append(hoop(centre, down, FORWARD, r, 12, step=step))
        for s, r in SLEEVE:
            ring_ = hoop(SHOULDER + ARM * s, -ARM_BACK, FORWARD, r, 12, step=step)
            near = s - UPPER
            if 0 < abs(near) < 0.05:           # closer together inside the elbow (the front), wider outside
                ring_ = ring_ - ARM * (near * 0.42 * ((ring_ - SHOULDER) @ FORWARD / r))[:, None]
            rows.append(ring_)
        if step == 2:
            rows[-1] = rows[-2]                # nor a turned cuff
        rows = np.array(rows)[::step]
        form.grid(f"sleeve{tag}", rows * m, region="sleeve", wrap=True, first=ring, flip=side < 0, chart="sleeve")
    # The roll-neck swells out of the last ring, up the outside and over into the neck.
    roll = [section((0.066 + d, z - 0.012), (-0.076 - d, z + 0.012), 0.074 + d, 24, step=step)
            for d, z in ((0.015, 1.327), (0.021, 1.346), (0.017, 1.375), (0.008, 1.384), (0.000, 1.374), (-0.002, 1.342))]
    form.grid("collar", [np.array([form.points[v] for v in body.ring(-1)]), *roll], region="collar", wrap=True, first=body.ring(-1))


def _shares(rows) -> np.ndarray:
    mids = np.array([[(f[0] - b[0]) / 2, (f[1] + b[1]) / 2, w] for f, b, w, *_ in rows])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(mids, axis=0), axis=1))])
    return s / s[-1]


def _legs(form: Form, step: int) -> None:
    # Two rings of the hips, then the split; the lighter level keeps the first and the split.
    rows = [section(f, b, w, 24, square=q, lift=up, step=step) for f, b, w, q, up in HIPS]
    rows = rows if step == 1 else [rows[0], rows[2], rows[3]]
    hips = form.grid("hips", rows, region="canvas", wrap=True, flip=True)
    split = hips.ring(-1)
    n = len(split)
    front, back = form.points[split[n // 2]], form.points[split[0]]
    crotch = [form.point((0, y, z), "hips", 1.0, 0.5) for y, z in ((0.062, 0.712), (0.0, 0.700), (-0.066, 0.712))]
    crotch = crotch if step == 1 else crotch[1:2]
    del front, back
    for tag, side in ((".R", 1), (".L", -1)):
        half = [split[(k if side > 0 else n - k) % n] for k in range(n // 2 + 1)]
        ring = half + crotch
        m = np.array([side, 1, 1])
        rows = [np.array([form.points[v] for v in ring]) * m]
        for z, x, w, f, b in LEG:
            ring_ = section((f, z), (b, z), w, 16, square=2.1, x=x, step=step)
            near = z - KNEE_Z
            if 0 < abs(near) < 0.06:           # the knee folds at the back
                ring_[:, 2] += near * 0.38 * ring_[:, 1] / 0.085
            rows.append(ring_)
        rows = np.array(rows)
        rows = rows if step == 1 else rows[[0, 2, 4, 5, 6, 8]]
        form.grid(f"leg{tag}", rows * m, region="leg", wrap=True, first=ring, flip=side > 0, chart="leg")


def _boot(form: Form, tag: str, side: int, step: int) -> None:
    m = np.array([side, 1, 1])
    out = 0.012                                                        # toes turn out a little
    rows = []
    for f, b, w, q in BOOT:
        ring = section(f, b, w, 16, square=q, x=0.100, step=step)
        ring[:, 0] += out * np.clip(ring[:, 1] / 0.25, 0, 1.1)
        rows.append(ring)
    rows = np.array(rows)
    if step == 2:
        rows = rows[[1, 3, 4, 6, 8, 9, 11]]
    boot = form.grid(f"boot{tag}", rows * m, region="rubber", wrap=True, flip=side > 0, chart="boot")
    form.disc(f"toe{tag}", boot.ring(-1), region="rubber", facing=(0, 1, 0), chart="toe", hard=False)
    # The sole: the boot's outline seen from below, a finger thick.
    outline = np.array([(0.0, -0.100), (0.042, -0.090), (0.062, -0.050), (0.062, 0.010), (0.066, 0.080), (0.076, 0.150),
                        (0.072, 0.215), (0.044, 0.268), (0.0, 0.284), (-0.044, 0.268), (-0.070, 0.215), (-0.072, 0.150),
                        (-0.064, 0.080), (-0.062, 0.010), (-0.062, -0.050), (-0.042, -0.090)])[::step]
    flat = np.stack([0.100 + outline[:, 0] + out * np.clip(outline[:, 1] / 0.25, 0, 1.1), outline[:, 1]], axis=1)
    lay = lambda z, k=1.0: np.c_[(flat - flat.mean(axis=0)) * k + flat.mean(axis=0), np.full(len(flat), z)]   # noqa: E731
    sole = form.grid(f"sole{tag}", np.array([lay(0.0), lay(0.026), lay(0.030, 0.95), lay(0.034, 0.70)]) * m, region="sole", wrap=True,
                     flip=side < 0, chart="sole", hard_rows=(0, 1))
    form.disc(f"tread{tag}", sole.ring(0), region="sole", facing=(0, 0, -1), chart="tread", density=0.5)


def _head(form: Form, detail: int, beard: bool) -> None:
    step = 1 + detail
    rows = _head_rows(step)
    rows = rows if detail == 0 else rows[[1, 3, 5, 7, 9, 11]]
    around = rows.shape[1]
    # Hair from the nape round behind the ears.
    form.grid("head", rows, region=lambda i, j: "hair" if rows[i, 0, 2] > 1.40 and min(j, around - 1 - j) < around * 0.2 else "skin",
              wrap=True, density=1.7)
    # Nose: sliced level, bridge to tip to underneath.
    nose = [((0.126, 1.548), 0.0090), ((0.140, 1.528), 0.0115), ((0.156, 1.506), 0.0175), ((0.164, 1.491), 0.0225),
            ((0.156, 1.478), 0.0210), ((0.136, 1.472), 0.0140)]
    nose = nose if detail == 0 else nose[::2] + nose[-1:]
    grid = form.grid("nose", [section(f, (0.092, f[1] + 0.004), w, 10 if detail == 0 else 6, square=2.0) for f, w in nose][::-1],
                     region="skin", wrap=True, density=1.7)
    form.disc("nostrils", grid.ring(0), region="skin", facing=(0, 0, -1), hard=False)
    for tag, side in ((".R", 1), (".L", -1)):
        m = np.array([side, 1, 1])
        _face_side(form, tag, side, m, detail, beard)
    if beard:
        _beard(form, detail)
    _cap(form, step)


def _face_side(form: Form, tag: str, side: int, m: np.ndarray, detail: int, beard: bool) -> None:
    flip = side < 0
    eye = np.array([EYE[0], face_front(EYE[0], EYE[2]) - 0.010, EYE[2]])
    # Eyeball: the front half only, poles pointing forward; the lid is a cap over the top of it.
    rings, sides = (6, 12) if detail == 0 else (3, 8)
    t = np.radians(np.linspace(100, 0, rings))
    rows = [eye + 0.0205 * np.stack([np.sin(a) * np.cos(q), np.full(sides, np.cos(a)), np.sin(a) * np.sin(q)], axis=1)
            for a in t for q in [2 * math.pi * np.arange(sides) / sides]]
    form.grid(f"eye{tag}", np.array(rows) * m, region="eye", wrap=True, flip=side > 0, chart="eye", density=2.4)
    cols = 9 if detail == 0 else 5
    lid = []
    for pitch in (np.linspace(150, 14, 5) if detail == 0 else np.linspace(150, 14, 3)):
        a, across = math.radians(pitch), np.radians(np.linspace(0, 180, cols))
        lid.append(eye + (0.0228 if detail == 0 else 0.0250) * np.stack([-np.cos(across), np.sin(across) * math.cos(a), np.sin(across) * math.sin(a)], axis=1))
    form.grid(f"lid{tag}", np.array(lid) * m, region="skin", chart="lid", flip=side < 0, density=1.7)
    # Eyebrow: a thick tuft, heavier towards the nose.
    line = [(0.015, 1.557), (0.029, 1.566), (0.046, 1.568), (0.063, 1.559), (0.077, 1.543)]
    path = [(x, face_front(x, z) + 0.004, z) for x, z in line]
    form.tube(f"brow{tag}", np.array(path if detail == 0 else path[::2]) * m, radius=np.array([0.005, 0.0095, 0.0095, 0.0075, 0.003] if detail == 0 else [0.006, 0.0095, 0.003]) * (1.0 if beard else 0.62),
              sides=6 if detail == 0 else 4, region="hair", up=(0, 0, 1), chart="brow", density=1.4)
    # Moustache, each half swept out and down from under the nose.
    line = [(0.002, 0.146, 1.468), (0.022, 0.151, 1.463), (0.044, 0.141, 1.452), (0.062, 0.124, 1.436), (0.074, 0.107, 1.416)]
    line = line if detail == 0 else line[::2]
    if beard:
        form.tube(f"moustache{tag}", np.array(line) * m, radius=np.array([0.0085, 0.0150, 0.0150, 0.0115, 0.003] if detail == 0 else [0.010, 0.015, 0.003]),
                  sides=8 if detail == 0 else 4, region="hair", up=(0, 0, 1), chart="moustache", density=1.4)
    # Ear: a shell standing off the head, its lower half below the cap.
    ear = [(0.106, 0.019, 0.027), (0.124, 0.024, 0.034), (0.130, 0.020, 0.030), (0.123, 0.012, 0.020), (0.119, 0.001, 0.002)]
    sides = 10 if detail == 0 else 6
    q = 2 * math.pi * np.arange(sides) / sides
    rows = [np.stack([np.full(sides, x) + 0.12 * a * -np.cos(q), -0.012 + a * np.cos(q), 1.512 + b * np.sin(q)], axis=1)
            for x, a, b in (ear if detail == 0 else ear[1:4])]
    ear_grid = form.grid(f"ear{tag}", np.array(rows) * m, region="skin", wrap=True, flip=flip, chart="ear", density=1.5)
    form.disc(f"ear_in{tag}", ear_grid.ring(-1), region="skin", facing=(side, 0, 0), chart="ear_in", hard=False)


def _beard(form: Form, detail: int) -> None:
    """A shell from ear to ear: off the cheek, out to its full depth, down to a blunt
    point on the chest and back under the chin."""
    cols, rows_ = (21, (0.0, 0.10, 0.28, 0.50, 0.72, 0.90, 1.0)) if detail == 0 else (11, (0.0, 0.2, 0.6, 1.0))
    angles = np.radians(np.linspace(-104, 104, cols))
    face = _head_rows()
    heights = face[:, 10, 2]
    rounds = [(np.arctan2(r[1:, 0], r[1:, 1])[::-1], np.hypot(r[1:, 0], r[1:, 1])[::-1]) for r in face]
    grid = []
    for t in rows_:
        row = []
        for q in angles:
            front = math.cos(q / 2.05) ** 2
            top = 1.548 - 0.092 * front ** 1.6
            low = 1.448 - 0.140 * front ** 1.9
            z = top + (low - top) * t
            reach = [np.interp(q, a, d) for a, d in rounds]
            r = np.interp(max(z, 1.42), heights, reach)
            edge = 1.0 - (abs(q) / abs(angles[0])) ** 5            # tucks in behind the ear
            depth = -0.004 + (0.010 + 0.034 * front) * edge * math.sin(math.pi * min(1.0, 0.06 + 0.86 * t ** 0.62))
            taper = 1.0 - 0.30 * front * max(0.0, t - 0.45) ** 1.4 / 0.55 ** 1.4
            tuft = 1.0 + 0.030 * math.cos(q * 7.0) * t
            row.append(((r + depth) * taper * tuft * math.sin(q), (r + depth) * taper * tuft * math.cos(q) + 0.004, z))
        grid.append(row)
    under = [((x * 0.55), y * 0.55, z + 0.018) for x, y, z in grid[-1]]
    form.grid("beard", np.array([*grid, under]), region="hair", density=1.4)


def _cap(form: Form, step: int) -> None:
    lean = lambda z, d: ((0.121 + d, z + 0.008), (-0.133 - d, z - 0.024))           # noqa: E731
    rows = []
    for z, d, w in ((1.592, 0.000, 0.113), (1.580, 0.012, 0.131), (1.594, 0.021, 0.139), (1.622, 0.021, 0.138), (1.634, 0.011, 0.128)):
        f, b = lean(z, d)
        rows.append(section(f, b, w, 20, square=2.1, step=step))
    for z, f, b, w in ((1.640, 0.128, -0.140, 0.124), (1.676, 0.118, -0.140, 0.116), (1.706, 0.090, -0.122, 0.092),
                       (1.726, 0.045, -0.084, 0.054), (1.732, -0.019, -0.0191, 0.0)):
        rows.append(section((f, z + 0.004), (b, z - 0.012), w, 20, square=2.0, step=step))
    rows[-1][:] = (0.0, -0.019, 1.730)
    rows = np.array(rows)
    form.grid("cap", rows if step == 1 else rows[[1, 2, 3, 6, 7, 9]], region="wool", wrap=True, density=1.2)


# --- Paint ---------------------------------------------------------------------------------------


def keeper_materials(spec: KeeperSpec | None = None) -> dict:
    """A painted material for each region. Knit is drawn on the garment (station and
    around), faces are painted in space, where the features are."""
    from modelgen.materials import MaterialSpec, make_material_from_spec
    from modelgen.paint import BIG, Painter

    spec = spec or KeeperSpec()
    at = lambda *p: tuple(float(c) for c in spec.place(p)[0])                        # noqa: E731
    k = spec.head * spec.height
    mats = {}

    def canvas(key, colour, roughness):
        mats[key] = make_material_from_spec(f"Keeper_{key}", MaterialSpec((*colour, 1.0), roughness=roughness))
        return Painter(mats[key])

    # A gansey: ribbed at hem, cuff and collar, moss stitch in the body, chevrons on the
    # yoke. Fishing villages each had their own pattern; this one is his. Places are
    # shares of the garment's own length, so the pattern follows a sleeve round its elbow.
    def knit(key, ribs_round, rows, hem=None, yoke=None, welts=()):
        p = canvas(key, spec.sweater, 0.88)
        around, station = p.along("around"), p.along("station")
        height = p.math("MULTIPLY", station, rows)
        relief = p.wave(around, ribs_round)
        if yoke:
            moss = p.math("MULTIPLY", p.both(p.wave(around, ribs_round * 1.5), p.wave(height, 46.0)), 0.75)
            point = p.math("MULTIPLY", p.zigzag(around, ribs_round / 5.0), 0.075)
            chevron = p.step(p.wave(p.math("ADD", height, point), 15.0), 0.30, 0.70)
            soft = 0.004
            in_hem, in_yoke = p.band(station, *hem, soft), p.band(station, *yoke, soft)
            plain = p.math("SUBTRACT", 1.0, p.either(in_hem, in_yoke))
            relief = p.either(p.either(p.both(in_hem, relief), p.both(in_yoke, chevron)), p.both(plain, moss))
            for lo, hi in welts:
                relief = p.either(relief, p.band(station, lo, hi, soft))
        p.shade(p.remap(relief, 0.50, 1.22))
        p.shade(p.remap(p.noise(9.0, detail=3.0), 0.82, 1.18))
        p.tint((0.20, 0.24, 0.27), p.both(relief, p.step(p.noise(38.0, detail=4.0), 0.45, 0.75)), 0.28)     # salt and years
        p.bump(relief, 0.85, 0.0042)
        p.finish()

    knit("knit", 60, 1.0, (-1.0, 0.16), (0.52, 0.80), ((0.495, 0.515), (0.805, 0.825)))
    knit("sleeve", 20, 0.72, (0.835, 2.0), (0.16, 0.34), ((0.125, 0.150), (0.350, 0.375)))
    knit("collar", 40, 0.2)

    # Canvas trousers: pale where they bend, dark where they do not, tar at the hem.
    for key in ("canvas", "leg"):
        p = canvas(key, spec.trousers, 0.90)
        p.shade(p.remap(p.noise(14.0, detail=5.0), 0.78, 1.22))
        knee, seat = at(0.10, 0.09, KNEE_Z + 0.01), at(0.09, -0.13, 0.76)
        p.tint((0.155, 0.135, 0.112), p.both(p.spot(knee, (0.075, 0.06, 0.085)), p.step(p.noise(60.0, detail=4.0), 0.25, 0.6)), 0.75)
        p.tint((0.120, 0.105, 0.090), p.spot(seat, (0.09, 0.07, 0.08)), 0.5)
        low = at(0, 0, 0.36)[2]
        p.shade(0.55, p.remap(p.axis("z"), 1, 0, src=(low - 0.02, low + 0.06)))
        if key == "leg":
            p.shade(0.55, p.band(p.along("around"), 0.248, 0.262, 0.004))      # the outside seam
        p.bump(p.noise(16.0, stretch=(1.0, 1.0, 2.4), detail=2.0), 0.45, 0.010)
        p.bump(p.noise(420.0, detail=1.0), 0.20, 0.0008)
        p.finish()

    # Sea boots: rubber, scuffed pale at the toe, a moulded band at the top.
    p = canvas("rubber", spec.boots, 0.36)
    station = p.along("station")
    p.shade(p.remap(p.noise(11.0, detail=4.0), 0.80, 1.16))
    band = p.either(p.band(station, 0.055, 0.115, 0.008), p.band(station, 0.150, 0.162, 0.006))
    p.shade(0.62, band)
    scuff = p.both(p.either(p.spot(at(0.11, 0.25, 0.05), (0.10, 0.10, 0.06)), p.spot(at(0.10, -0.10, 0.05), (0.08, 0.05, 0.07))),
                   p.step(p.noise(95.0, stretch=(1, 1, 0.35), detail=5.0), 0.48, 0.62))
    p.tint((0.55, 0.43, 0.24), scuff, 0.55)
    mud = p.both(p.remap(p.axis("z"), 1, 0, src=(0.030, 0.105)), p.step(p.noise(32.0, detail=5.0), 0.38, 0.62))
    p.tint((0.075, 0.052, 0.034), mud, 0.80)
    p.roughness(p.remap(p.noise(26.0, detail=3.0), 0.28, 0.50))
    p.roughness(0.88, p.either(mud, p.math("MULTIPLY", scuff, 0.6)))
    p.bump(band, 0.6, 0.0025)
    p.finish()

    p = canvas("sole", (0.030, 0.026, 0.023), 0.85)
    p.tint((0.095, 0.070, 0.048), p.step(p.noise(40.0, detail=4.0), 0.45, 0.65), 0.7)
    p.finish()

    # A face that has faced the weather.
    p = canvas("skin", spec.skin, 0.52)
    p.shade(p.remap(p.noise(30.0, detail=3.0), 0.90, 1.08))
    red = (0.66, 0.155, 0.095)
    p.tint(red, p.spot(at(0.066, 0.110, 1.486), (0.046 * k, 0.07, 0.034 * k)), 0.55)
    p.tint(red, p.spot(at(0.0, 0.160, 1.492), (0.034 * k, 0.045, 0.030 * k)), 0.62)
    p.tint(red, p.spot(at(0.128, -0.012, 1.512), (0.03, 0.05, 0.05)), 0.40)
    p.tint((0.36, 0.145, 0.105), p.spot(at(EYE[0], 0.12, EYE[2] - 0.003), (0.034 * k, 0.05, 0.027 * k), core=0.3), 0.50)
    if not spec.beard:                     # a mouth, a little pleased about something
        middle = at(0, 0, 1.452)[2]
        curve = p.math("SUBTRACT", p.axis("z"), p.math("MULTIPLY", p.math("MULTIPLY", p.axis("x"), p.axis("x")), 5.0 / k))
        front = p.both(p.step(p.axis("y"), 0.05 * k, 0.07 * k), p.remap(p.axis("x"), 1, 0, src=(0.029 * k, 0.034 * k)))
        p.tint((0.50, 0.150, 0.110), p.both(front, p.band(curve, middle - 0.0085 * k, middle + 0.005 * k, 0.003 * k)), 0.65)
        p.tint((0.085, 0.022, 0.018), p.both(front, p.band(curve, middle - 0.0012 * k, middle + 0.0012 * k, 0.0008 * k)), 0.95)
    lines = p.both(p.spot(at(0, 0.12, 1.575), (0.075 * k, 0.06, 0.024 * k), core=0.5), p.wave(p.axis("z"), 1 / 0.0125 / k))
    age = 1.0 if spec.beard else 0.15
    p.shade(0.72, p.math("MULTIPLY", lines, 0.55 * age))
    crow = p.both(p.spot(at(0.078, 0.10, 1.520), (0.018 * k, 0.04, 0.020 * k)), p.wave(p.axis("z"), 1 / 0.009 / k))
    p.shade(0.70, p.math("MULTIPLY", crow, 0.6 * age))
    p.shade(0.78, p.both(p.spot(at(*NECK), (0.12, 0.12, 0.07)), 1.0))
    for name, finger in fingers().items():
        for joint in finger["joints"][:2]:
            p.tint(red, p.spot(at(*(np.asarray(joint) + ARM_BACK * finger["radius"])), (0.017, 0.017, 0.017)), 0.38)
        tip = np.asarray(finger["joints"][3])
        back = ARM_BACK if name != "thumb" else ARM_BACK * 0.75 + FORWARD * 0.5
        nail = p.spot(at(*(tip - ARM * 0.006 + back * finger["radius"] * 0.85)), (0.0085, 0.0085, 0.0085), core=0.6)
        p.tint((0.78, 0.50, 0.40), nail, 0.75)
    p.roughness(p.remap(p.noise(80.0), 0.46, 0.60))
    p.bump(p.math("ADD", p.math("MULTIPLY", lines, 0.6), p.math("MULTIPLY", crow, 0.5)), 0.5 * age, 0.0016)
    p.bump(p.cells(300.0), 0.10, 0.0008)
    p.finish()

    # Beard, brows and hair: strands that fall, yellowed a little round the mouth.
    p = canvas("hair", spec.hair, 0.72)
    fall = p.noise(210.0, stretch=(1.0, 1.0, 0.09), detail=2.0)
    locks = p.noise(46.0, stretch=(1.0, 1.0, 0.16), detail=2.0)
    p.shade(p.remap(fall, 0.55, 1.28))
    p.shade(p.remap(locks, 0.62, 1.22))
    p.tint((0.46, 0.33, 0.17), p.spot(at(0, 0.15, 1.445), (0.045 * k, 0.05, 0.032 * k)), 0.40)
    p.shade(0.60, p.remap(p.axis("z"), 1, 0, src=(at(0, 0, 1.305)[2], at(0, 0, 1.365)[2])))
    p.bump(locks, 0.75, 0.0060)
    p.bump(fall, 0.55, 0.0022)
    p.finish()

    # Eyes: the iris sits where the ball looks; a painted glint keeps them alive at a distance.
    p = canvas("eye", (0.78, 0.74, 0.68), 0.16)
    eye = at(EYE[0], 0.0, EYE[2])
    far = p.distance(eye, (0.0105 * k, BIG, 0.0105 * k))
    p.tint((0.60, 0.26, 0.20), p.step(p.distance(eye, (0.020 * k, BIG, 0.020 * k)), 0.72, 1.1), 0.5)
    iris = p.remap(far, 1, 0, src=(0.94, 1.04))
    p.tint(spec.iris, iris)
    p.tint(tuple(min(1.0, c * 2.3) for c in spec.iris), p.both(iris, p.both(p.band(far, 0.46, 0.80, 0.10), p.step(p.radial((eye[0], 0, eye[2]), "y", 9.0, mirror=True), 0.35, 0.65))), 0.8)
    p.shade(0.30, p.band(far, 0.86, 1.02, 0.06))
    p.tint((0.006, 0.006, 0.008), p.remap(far, 1, 0, src=(0.42, 0.50)))
    p.tint((0.95, 0.96, 1.0), p.remap(p.distance((eye[0] - 0.0035 * k, 0, eye[2] + 0.0030 * k), (0.0026 * k, BIG, 0.0026 * k)), 1, 0, src=(0.8, 1.1)))
    p.finish()

    p = canvas("wool", spec.cap, 0.92)
    around, station = p.along("around"), p.along("station")
    ribs = p.wave(around, 38.0)
    stitches = p.wave(station, 40.0)
    knit = p.math("ADD", p.math("MULTIPLY", ribs, 0.72), p.math("MULTIPLY", stitches, 0.28))
    p.shade(p.remap(knit, 0.48, 1.25))
    p.shade(p.remap(p.noise(16.0, detail=4.0), 0.80, 1.20))
    p.bump(knit, 0.8, 0.0038)
    p.finish()
    return mats


# --- Weights ------------------------------------------------------------------------------------


def _weights(form: Form, step: int) -> None:
    grids = form.grids
    body, collar = grids["sweater"], grids["collar"]
    trunk = {0: {"hips": 1}, 1: {"hips": 1}, 2: {"hips": 0.7, "spine": 0.3}, 3: {"hips": 0.2, "spine": 0.8},
             4: {"spine": 0.75, "chest": 0.25}, 5: {"spine": 0.2, "chest": 0.8}}
    pins: dict[int, dict[str, float]] = {}
    for i in range(len(body.ids)):
        plan = i * step
        for j in range(body.ids.shape[1]):
            v, col = int(body.ids[i, j]), j * step
            middle = min(abs(col - 12), col, 24 - col) <= 2
            tag = ".R" if col < 12 else ".L"
            if plan in trunk:
                pins[v] = trunk[plan]
            elif plan == 10:
                pins[v] = {"chest": 0.7, "neck": 0.3}
            elif plan == 9:
                pins[v] = {"chest": 0.85, "neck": 0.1, "shoulder" + tag: 0.05} if middle else {"chest": 0.55, "shoulder" + tag: 0.45}
            elif middle:
                pins[v] = {"chest": 1}
            elif plan == 8 and (col % 12) in (5, 6, 7):
                pins[v] = {"shoulder" + tag: 0.8, "chest": 0.2} if step == 1 else {"shoulder" + tag: 0.8, "chest": 0.2}
    for i in range(1, len(collar.ids)):
        for v in collar.ring(i):
            pins[v] = {"neck": 0.65, "chest": 0.35}
    bend = {5: 0.08, 6: 0.5, 7: 0.92}                      # rings of the sleeve through the elbow
    roll = {2: 1.0, 3: 0.7, 4: 0.35}                       # how far the swing-only joint reaches down the arm
    for tag in (".R", ".L"):
        sleeve = grids[f"sleeve{tag}"]
        for i in range(len(sleeve.ids)):
            plan = i * step
            if plan < 2:
                continue
            fore = 0.0 if plan < 5 else bend.get(plan, 1.0)
            twist = max(0.0, min(1.0, (plan - 8) / 3.0)) * 0.8
            w = {"upper_arm" + tag: 1 - fore, "forearm" + tag: fore * (1 - twist), "forearm_twist" + tag: fore * twist}
            for v in sleeve.ring(i):
                pins[v] = {b: x for b, x in w.items() if x > 0}
    spread(form, ["sweater", "collar", "sleeve.R", "sleeve.L"], pins)
    for tag in (".R", ".L"):
        sleeve = grids[f"sleeve{tag}"]
        share_with(form, "shoulder_half" + tag, ["chest", "shoulder" + tag], "upper_arm" + tag,
                   [v for i in range(2 if step == 1 else 1) for v in sleeve.ring(i)] + [int(v) for v in body.ids.ravel()])
        share_with(form, "elbow_half" + tag, "upper_arm" + tag, "forearm" + tag, [int(v) for v in sleeve.ids[3 // step:].ravel()])
        reach = {int(v): roll.get(i * step, 0.0) for i in range(2 // step, len(sleeve.ids)) for v in sleeve.ring(i)}
        reach |= {int(v): 1.0 for v in np.r_[body.ids.ravel(), sleeve.ids[: 2 // step].ravel()]}
        for v, share in reach.items():
            w = form.weights.get(v)            # None inside the armhole, where no face is
            if w and share and "upper_arm" + tag in w:
                moved = w["upper_arm" + tag] * share
                w["upper_arm" + tag] -= moved
                w["upper_arm_swing" + tag] = w.get("upper_arm_swing" + tag, 0.0) + moved

    # Trousers.
    hips = grids["hips"]
    pins = {v: {"hips": 1} for i in range(len(hips.ids) - (2 if step == 1 else 1)) for v in hips.ring(i)}
    split = hips.ring(-1)
    for v in (split[0], split[len(split) // 2]):
        pins[v] = {"hips": 1}
    for v in set(grids["leg.R"].ring(0)) & set(grids["leg.L"].ring(0)):
        pins.setdefault(v, {"hips": 1})
    knee = {3: 0.02, 4: 0.17, 5: 0.5, 6: 0.83, 7: 0.98}
    plan_of = list(range(9)) if step == 1 else [0, 2, 4, 5, 6, 8]
    for tag in (".R", ".L"):
        leg = grids[f"leg{tag}"]
        for i, plan in enumerate(plan_of):
            if plan < 2:
                continue
            low = 0.0 if plan < 3 else knee.get(plan, 1.0)
            for v in leg.ring(i):
                pins[v] = {b: x for b, x in (("thigh" + tag, 1 - low), ("shin" + tag, low)) if x > 0}
    spread(form, ["hips", "leg.R", "leg.L"], pins)
    for tag in (".R", ".L"):
        share_with(form, "hip_half" + tag, "hips", "thigh" + tag)
        share_with(form, "knee_half" + tag, "thigh" + tag, "shin" + tag)

    for tag in (".R", ".L"):
        _boot_weights(form, tag, step)
        _hand_weights(form, tag)
        for part, bone in ((f"eye{tag}", f"eye{tag}"), (f"brow{tag}", f"brow{tag}"), (f"lid{tag}", f"lid{tag}"), (f"ear{tag}", "head"),
                           (f"moustache{tag}", "head")):
            if part in grids:
                hold(form, grids[part].ids.ravel(), {bone: 1})
    for part in ("head", "nose", "cap"):
        hold(form, grids[part].ids.ravel(), {"head": 1})
    head = grids["head"]
    low = 2 if step == 1 else 1
    for i in range(low):
        hold(form, head.ring(i), {"neck": 0.65, "chest": 0.35} if i == 0 else {"neck": 0.8, "head": 0.2})
    beard = grids.get("beard")
    for i in range(len(beard.ids) if beard else 0):
        t = min(1.0, i / (len(beard.ids) - 2))
        for j, v in enumerate(beard.ring(i)):
            front = math.cos(math.radians(-104 + 208 * j / (beard.ids.shape[1] - 1)) / 2.05) ** 2
            hold(form, [v], {"head": 1 - 0.85 * front * min(1.0, t * 1.4), "jaw": 0.85 * front * min(1.0, t * 1.4) + 1e-6})
    tidy(form)


def _boot_weights(form: Form, tag: str, step: int) -> None:
    ankle, ball = ANKLE_Z, 0.150
    names = [f"boot{tag}", f"sole{tag}"]
    for part in names:
        for v in form.grids[part].ids.ravel():
            p = form.points[int(v)]
            up = min(1.0, max(0.0, (p[2] - ankle) / 0.075)) * (1.0 if p[1] < 0.10 else 0.0)
            toe = min(1.0, max(0.0, (p[1] - ball + 0.020) / 0.040))
            w = {"shin" + tag: up, "foot" + tag: (1 - up) * (1 - toe), "toes" + tag: (1 - up) * toe}
            hold(form, [v], {b: x for b, x in w.items() if x > 0})


def _hand_weights(form: Form, tag: str) -> None:
    for i, ring in enumerate(form.grids[f"palm{tag}"].ids):
        hold(form, ring, {"forearm_twist" + tag: 0.35, "hand" + tag: 0.65} if i == 0 else {"hand" + tag: 1})
    for name in fingers():
        grid = form.grids[name + tag]
        first = 0 if name == "thumb" else 1
        rest = len(grid.ids) - first
        shares = np.array([0.33, 0.44, 0.56, 0.74, 0.90, 1.0] if rest >= 6 else [0.44, 0.74, 1.0])
        if name == "thumb":
            shares = np.r_[0.02, shares]
        for t, ring in zip(shares, grid.ids[first:]):
            w = {1: float(np.clip((0.50 - t) / 0.12, 0, 1)), 3: float(np.clip((t - 0.69) / 0.10, 0, 1))}
            w[2] = 1 - w[1] - w[3]
            hold(form, ring, {f"{name}{k}{tag}": x for k, x in w.items() if x > 0})
        if first:
            hold(form, grid.ids[0], {"hand" + tag: 0.7, f"{name}1{tag}": 0.3})
    palm = form.grids[f"palm{tag}"]
    hold(form, palm.ids[-1], {"hand" + tag: 1})


def fist(spec: KeeperSpec | None = None) -> np.ndarray:
    """The middle of the right fist, where a handle goes, in the rest pose."""
    return (spec or KeeperSpec()).place(_hand(0.098, 0.0, -0.026))[0]


def held(skeleton: Skeleton, pose, spec: KeeperSpec | None = None) -> tuple[np.ndarray, float]:
    """Where a thing in the right hand is in ``pose``, in glTF axes, and its yaw in
    degrees with its handle lying along the grip."""
    grip = skeleton.at(pose, "hand.R", fist(spec))
    along = skeleton.matrices(pose)[skeleton.index["hand.R"]][:3, :3] @ FORWARD
    return np.array([grip[0], grip[2], -grip[1]]), math.degrees(math.atan2(along[1], along[0]))


# --- The whole pipeline ---------------------------------------------------------------------------


def keeper_spec(name: str = "Keeper") -> AssetSpec:
    from modelgen.animations.keeper_clips import CLIPS

    return AssetSpec(name, "character", clips=tuple(f"{name}_{clip}" for clip in CLIPS), sockets={"grip": tuple(fist())})


def build_keeper(out: str | Path, spec: KeeperSpec | None = None, name: str = "Keeper", *, size: int = 1024, samples: int = 48,
                 levels: int = 2):
    """Lay out, paint, bake, rig, animate, export and check; returns a :class:`modelgen.ship.Shipped`."""
    from modelgen.animations.keeper_clips import CLIPS
    from modelgen.ship import ship_character

    spec = spec or KeeperSpec()
    skeleton = keeper_skeleton(spec)
    forms = [keeper_form(spec, d, name) for d in range(levels)]
    twins = [p for p in forms[0].grids if p.endswith(".L")] + [f.part for f in forms[0].faces if ".L" in f.part]
    # The clips are this figure's own: hips and feet are placed for these legs.
    clips = {f"{name}_{key}": (partial(pose, skeleton), seconds) for key, (pose, seconds) in CLIPS.items()}
    return ship_character(keeper_spec(name), forms, keeper_materials(spec), skeleton, clips, out, size=size, samples=samples,
                          aside=twins)
