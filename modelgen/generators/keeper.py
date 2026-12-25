"""Keeper - a lighthouse keeper: roll-neck, sea boots, and whatever he has on his head.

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
* **His head is somebody's** (:mod:`modelgen.head`): one skin on its own fixed plan, shaped by a
  :class:`modelgen.face.Face`. Joints and paint ask it where things are, and so do hat, hair,
  beard and glasses, which come from :mod:`modelgen.parts`.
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
from modelgen.complexion import crease_colour, freckle_colour, marks
from modelgen.face import Control, Face
from modelgen.form import Form
from modelgen.head import Head, head_of, plain_head
from modelgen.parts import STUFF, Fit, Place, Tailor, Wears, covered, tailored, wear
from modelgen.plan import ANKLE_Z, ARM, ARM_BACK, FOREARM, FORWARD, HIP, KNEE_Z, NECK, SHOULDER, SKULL, UPPER, WRIST, bell, ease
from modelgen.skeleton import Bone, Skeleton
from modelgen.skin import hold, tidy


@dataclass(frozen=True)
class KeeperSpec:
    """What may change from one figure to the next, as multiples of the plan. The
    defaults are the keeper: short in the leg, broad in the beam, a big head."""

    height: float = 1.0
    legs: float = 0.90         # length below the hip
    girth: float = 1.06        # round the trunk
    shoulders: float = 0.98
    head: float = 1.36         # and round the head: the face itself is ``face``
    belly: float = 0.0         # these add to the plan rather than multiply it: nought is the plan's own
    bust: float = 0.0          # comes with growing up: a child's has none, whatever this says
    hips: float = 0.0
    limbs: float = 1.0         # round the arms and legs
    face: Face = Face.of(age=66, weight=0.25, rugged=0.7, cartoon=0.55, brow_thick=0.9, tip_size=0.8, nose_out=0.3, eye_tilt=-0.4,
                         cheekbone_out=0.4, mouth_corners=0.3, ear_size=0.3, uneven=0.2)

    wears: Wears = Wears()     # from hat to shoes: names off the shelf

    freckles: float = 0.0      # what the skin has on it, besides its colour (:mod:`modelgen.complexion`)
    blush: float = 0.0
    wrinkles: float = 0.0      # added to those that come with the years

    sweater: tuple[float, float, float] = (0.045, 0.075, 0.120)
    trousers: tuple[float, float, float] = (0.060, 0.052, 0.045)
    coat: tuple[float, float, float] = (0.052, 0.062, 0.078)
    boots: tuple[float, float, float] = (0.230, 0.135, 0.022)
    cap: tuple[float, float, float] = (0.330, 0.055, 0.030)
    hair: tuple[float, float, float] = (0.560, 0.530, 0.490)
    skin: tuple[float, float, float] = (0.560, 0.270, 0.170)
    iris: tuple[float, float, float] = (0.080, 0.200, 0.260)
    frames: tuple[float, float, float] = (0.045, 0.032, 0.024)

    def place(self, points) -> np.ndarray:
        """Carry points of the plan to this figure: the one place proportions are
        applied, so the skin and the joints under it always move together."""
        p = np.array(points, float).reshape(-1, 3)
        x, y, z = _shaped(self, *p.T.copy())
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


def _shaped(spec: KeeperSpec, x, y, z):
    """What a body carries and where, in the plan's own measurements. Each is a smooth push on the space the
    figure stands in, so a coat goes out with the belly under it and nothing has to be fitted twice."""
    side, near = np.sign(x), 1 - ease(np.abs(x), 0.23, 0.30)               # near: the trunk, and not a hand beside it
    ahead = ease(y, 0.0, 0.12) * near
    below = np.where(z < 1.135, 0.095, 0.055)                               # cloth hangs from a bust and does not tuck in under it
    paunch = bell(z, 0.945, np.where(z < 0.945, 0.200, 0.135))
    y = y + ahead * (0.085 * spec.belly * paunch * (1 - 0.35 * ease(np.abs(x), 0.0, 0.16))
                     + 0.050 * spec.bust * float(np.clip((spec.face["age"] - 18) / 3, 0, 1)) * bell(z, 1.135, below) * bell(np.abs(x), 0.070, 0.078))
    wide = spec.hips * bell(z, 0.785, 0.150) * near
    x, y = x * (1 + 0.15 * wide + 0.10 * spec.belly * paunch * near), np.where(y < 0, y * (1 + 0.22 * wide), y)
    much = spec.limbs - 1
    if much:
        # Legs: about the line down the middle of each, and nothing at the midline, where a skirt is one piece.
        leg = much * (1 - ease(z, 0.58, 0.76)) * ease(z, 0.09, 0.30)
        x, y = x + leg * (x - side * 0.0995) * ease(np.abs(x), 0.0, 0.04), y * (1 + leg)
        # Arms: about the line from the shoulder to the wrist.
        at = np.stack([np.abs(x) - SHOULDER[0], y, z - SHOULDER[2]], axis=1)
        along = at @ ARM
        off = at - along[:, None] * ARM
        arm = much * ease(along, 0.04, 0.17) * (1 - 0.55 * ease(along, 0.36, 0.48)) * (1 - ease(along, 0.49, 0.56)) * ease(np.abs(x), 0.19, 0.25)
        x, y, z = x + side * arm * off[:, 0], y + arm * off[:, 1], z + arm * off[:, 2]
    return x, y, z


# How far each proportion may go. Every corner of this is put through the range of motion.
BODY: dict[str, Control] = {c.name: c for c in (
    Control("height", "body", "small", "tall", 0.62, 1.12, 1.0),
    Control("legs", "body", "short legs", "long legs", 0.78, 1.16, KeeperSpec.legs),
    Control("girth", "body", "slight", "stout", 0.76, 1.24, KeeperSpec.girth),
    Control("shoulders", "body", "narrow shoulders", "broad shoulders", 0.84, 1.10, KeeperSpec.shoulders),
    Control("head", "body", "small head", "big head", 1.12, 1.62, KeeperSpec.head),
    Control("belly", "body", "flat belly", "round belly", 0.0, 1.0, KeeperSpec.belly),
    Control("bust", "body", "flat chest", "full chest", 0.0, 1.0, KeeperSpec.bust),
    Control("hips", "body", "narrow hips", "wide hips", -0.5, 1.0, KeeperSpec.hips),
    Control("limbs", "body", "thin limbs", "thick limbs", 0.86, 1.18, KeeperSpec.limbs),
)}

# What the skin has on it. None of it moves a vertex.
SKIN: dict[str, Control] = {c.name: c for c in (
    Control("freckles", "skin", "none", "covered in them", 0.0, 1.0, KeeperSpec.freckles),
    Control("blush", "skin", "pale cheeks", "ruddy cheeks and nose", -1.0, 1.0, KeeperSpec.blush),
    Control("wrinkles", "skin", "smooth for their age", "very lined", -1.0, 1.0, KeeperSpec.wrinkles),
)}

# The same plan, three people, each in their own clothes. Everything but this is shared.
PRESETS: dict[str, KeeperSpec] = {
    "keeper": KeeperSpec(),
    "mate": KeeperSpec(height=1.03, legs=1.10, girth=0.80, shoulders=0.92, head=1.22,
                       face=Face.of(age=33, weight=-0.4, rugged=0.35, cartoon=0.45, nose_hump=0.6, nose_out=0.5, brow_thick=0.4, face_length=0.4,
                                    eye_tilt=0.3, lid_heavy=0.4, mouth_corners=0.3), sweater=(0.150, 0.130, 0.095),
                       trousers=(0.030, 0.038, 0.055), boots=(0.035, 0.035, 0.038), cap=(0.035, 0.075, 0.085), hair=(0.250, 0.085, 0.028),
                       iris=(0.110, 0.180, 0.070), coat=(0.022, 0.034, 0.058), wears=Wears(beard="short", over="jacket", shoes="boots")),
    "boy": KeeperSpec(height=0.74, legs=0.84, girth=0.92, shoulders=0.88, head=1.58, wears=Wears(haircut="mop", beard="none", top="breton", bottom="dungarees", shoes="boots"),
                      face=Face.of(age=8, cartoon=0.6, ear_out=0.9, ear_size=0.3, mouth_corners=0.8, tip_angle=0.4, eye_spacing=0.2, uneven=0.2), sweater=(0.330, 0.090, 0.045),
                      trousers=(0.055, 0.065, 0.085), boots=(0.045, 0.110, 0.095), cap=(0.330, 0.210, 0.060), hair=(0.140, 0.070, 0.030),
                      skin=(0.500, 0.250, 0.160), iris=(0.120, 0.060, 0.025)),
}


# --- Joints ------------------------------------------------------------------------------


FACE_JOINTS = ("eye", "lid", "lid_low", "brow", "brow_up", "apple", "apple_up", "corner")


def keeper_joints(head: Head | None = None) -> dict[str, np.ndarray]:
    """Right side and centre, in the plan's own measurements; the left of a face, which is
    never quite the mirror of its right, under names ending in ``.L``."""
    head = head or plain_head()
    elbow, wrist = SHOULDER + ARM * UPPER, SHOULDER + ARM * (UPPER + FOREARM)
    knee, ankle = np.array([0.099, 0.004, KNEE_Z]), np.array([0.100, -0.008, ANKLE_Z])
    joints = {
        "root": np.zeros(3), "hips": np.array([0, 0, 0.800]), "spine": np.array([0, -0.004, 0.930]),
        "chest": np.array([0, -0.010, 1.075]), "neck": NECK, "head": SKULL, "head_tip": np.array([0, -0.005, 1.700]),
        "clavicle": np.array([0.030, 0.012, 1.275]), "shoulder": SHOULDER, "elbow": elbow, "wrist": wrist,
        "hand_tip": wrist + ARM * 0.09, "hip": HIP, "knee": knee, "ankle": ankle,
        "ball": np.array([0.100, 0.150, 0.030]), "toe_tip": np.array([0.100, 0.265, 0.030]),
        "jaw": head.spot("jaw"), "jaw_tip": head.spot("chin"), "lip_up": head.spot("lip_up"), "lip_low": head.spot("lip_low"),
        **{name + tag: head.spot(name, side) for name in FACE_JOINTS for tag, side in (("", 1), (".L", -1))},
    }
    for name, finger in fingers().items():
        for k, p in enumerate(finger["joints"]):
            joints[f"{name}{k}"] = p
    return joints


def keeper_skeleton(spec: KeeperSpec | None = None) -> Skeleton:
    spec = spec or KeeperSpec()
    j = {k: tuple(spec.place(v)[0]) for k, v in keeper_joints(head_of(spec.face)).items()}
    up = lambda p, d=0.05: (p[0], p[1], p[2] + d)                                   # noqa: E731
    centre = [
        Bone("root", None, j["root"], (0, 0.15, 0), deform=False), Bone("hips", "root", j["hips"], j["spine"]),
        Bone("spine", "hips", j["spine"], j["chest"]), Bone("chest", "spine", j["chest"], j["neck"]),
        Bone("neck", "chest", j["neck"], j["head"]), Bone("head", "neck", j["head"], j["head_tip"]),
        Bone("jaw", "head", j["jaw"], j["jaw_tip"]),
        Bone("lip_up", "head", tuple(np.subtract(j["lip_up"], (0, 0.02, 0))), j["lip_up"]),
        Bone("lip_low", "jaw", tuple(np.subtract(j["lip_low"], (0, 0.02, 0))), j["lip_low"]),
    ]
    # A brow's joint is as long as there is room to raise it: a great tuft of one would come out through the peak of a cap.
    room = 0.35 if spec.wears.hat != "none" and spec.wears.brows == "awnings" else 1.0
    raised = lambda t: tuple(np.add(j["brow" + t], room * np.subtract(j["brow_up" + t], j["brow" + t])))       # noqa: E731
    # A lid turns about the middle of its eye and points at its own edge, so a blink knows how far it has to go.
    looks = lambda t: [                                                              # noqa: E731
        Bone("eye", "head", j["eye" + t], tuple(np.add(j["eye" + t], (0, 0.03, 0)))),
        Bone("lid", "head", j["eye" + t], j["lid" + t]), Bone("lid_low", "head", j["eye" + t], j["lid_low" + t]),
        # A brow and a cheek point the way they rise, along the skin. A corner of the mouth hangs from the hinge of the jaw
        # and turns half as far as it, so that it stays between the lips; its other end is where they meet.
        Bone("brow", "head", j["brow" + t], raised(t)), Bone("cheek", "head", j["apple" + t], j["apple_up" + t]),
        Bone("corner", "head", j["jaw"], j["corner" + t], follow=("part", "jaw", 0.5)),
    ]
    side = [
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
    for tag, t in ((".R", ""), (".L", ".L")):
        bones += [Bone(b.name + tag, b.parent, b.head, b.tail, b.follow) for b in looks(t)]
    for tag, turn_ in ((".R", lambda p: p), (".L", flip)):
        for b in side:
            follow = b.follow and (b.follow[0], b.follow[1] + tag, b.follow[2])
            parent = b.parent + tag if b.parent in own else b.parent
            bones.append(Bone(b.name + tag, parent, turn_(b.head), turn_(b.tail), follow, b.deform))
    return Skeleton(bones)


# --- Hands ---------------------------------------------------------------------------------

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
    head = head_of(spec.face)
    suit = _body(form, detail, head, spec.wears)
    _head(form, detail, head, spec.wears)
    _weights(form, suit, detail, head, first_row(spec.wears))
    form.points = list(spec.place(form.points))
    return form


def _body(form: Form, detail: int, head: Head, wears: Wears) -> Tailor:
    """Everything below the head: clothes, hands and shoes, and whatever shows between them."""
    suit = tailored(form, 1 + detail, head, wears)
    suit.make()
    for tag, side in ((".R", 1), (".L", -1)):
        _build_hand(form, tag, side, detail)
        suit.shoe.make(suit, tag, side)
    suit.finish()
    return suit


UNDER_CAP = 4                 # the first row of the head's plan that is made where hair or a hat hides the rest


def first_row(wears: Wears) -> int:
    return UNDER_CAP if covered(wears) else 0


def _head(form: Form, detail: int, head: Head, wears: Wears) -> None:
    head.lay(form, detail, first_row=first_row(wears))
    wear(Fit(form, head, detail, wears))


# --- Paint ---------------------------------------------------------------------------------------


RED = (0.66, 0.155, 0.095)
FAIR = (0.50, 0.24, 0.14)       # skin at least this light takes a flush at its full strength


CREASE = 0.62                   # how much of its own colour a crease shows, at its deepest


def under(skin, colour, how: float = 1.0) -> tuple[float, float, float]:
    """``colour`` as it shows through this skin. Blood under fair skin is lighter than under dark,
    where the same red laid on flat would look like powder."""
    light = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]                   # noqa: E731
    much = min(1.0, light(skin) / light(FAIR)) ** how
    return tuple(c * much for c in colour)


def flushes(spec: KeeperSpec) -> list[tuple]:
    """Where a face is not the colour of its skin: (colour, middle, radii, how much, core). Paint
    dabs it on, and the creator page tints its flat colours with the same."""
    head, k = head_of(spec.face), spec.head * spec.height
    at = lambda name, *shift: tuple(float(c) for c in spec.place(head.spot(name) + np.array(shift or (0, 0, 0)))[0])      # noqa: E731
    red, tired, dark = under(spec.skin, RED), under(spec.skin, (0.36, 0.145, 0.105)), under(spec.skin, (0.10, 0.035, 0.028), 0.5)
    b = spec.blush
    blood, wide = 1 + (0.75 if b > 0 else 0.85) * b, 1 + 0.20 * max(0.0, b)
    return [
        (red, at("cheek", 0, 0, 0.004), (0.030 * k * wide, 0.05, 0.022 * k * wide), 0.45 * blood, 0.0),
        (red, at("nose"), (0.018 * k, 0.026 * k, 0.018 * k), 0.50 * blood, 0.0),
        (red, at("ear"), (0.03 * k, 0.05, 0.04 * k), 0.40 * blood, 0.0),
        (tired, at("eye", 0, 0.012, 0), (0.024 * k, 0.05, 0.018 * k), 0.28, 0.3),
        (dark, at("nostril"), (0.0052 * k, 0.0075 * k, 0.0048 * k), 0.85, 0.35),
        *(_stubble(spec, at, k) if spec.wears.beard in ("stubble", "short", "chops") else ()),
    ]


def _stubble(spec: KeeperSpec, at, k: float) -> list[tuple]:
    """Hair that is only just there: its colour in the skin of the jaw and the upper lip."""
    grey = tuple(0.35 * h + 0.65 * s * 0.45 for h, s in zip(spec.hair, spec.skin))
    much = 0.55 if spec.wears.beard == "stubble" else 0.40
    spots = [("jaw_corner", (0.030, 0.060, 0.030))] if spec.wears.beard == "chops" else [("chin", (0.036, 0.040, 0.026)), ("jaw_corner", (0.030, 0.052, 0.026)), ("nose_base", (0.026, 0.030, 0.012))]
    return [(grey, at(name), tuple(k * r for r in radii), much, 0.45) for name, radii in spots]


INSIDE, TEETH = (0.060, 0.012, 0.012), (0.66, 0.60, 0.48)


def lip_colour(spec: KeeperSpec) -> tuple[float, float, float]:
    """The skin's own colour, gone to blood."""
    return tuple(a + (b - a) * 0.62 for a, b in zip(spec.skin, under(spec.skin, (0.46, 0.125, 0.095), 0.6)))


def keeper_materials(spec: KeeperSpec | None = None) -> dict:
    """A painted material for each region. Knit is drawn on the garment (station and
    around), faces are painted in space, where the features are."""
    from modelgen.materials import MaterialSpec, make_material_from_spec
    from modelgen.paint import BIG, Painter

    spec = spec or KeeperSpec()
    at = lambda *p: tuple(float(c) for c in spec.place(p)[0])                        # noqa: E731
    k = spec.head * spec.height
    head = head_of(spec.face)
    here = lambda name, *shift: at(*(head.spot(name) + np.array(shift or (0, 0, 0))))    # noqa: E731
    mats = {}

    def canvas(key, colour, roughness):
        mats[key] = make_material_from_spec(f"Keeper_{key}", MaterialSpec((*colour, 1.0), roughness=roughness))
        return Painter(mats[key])

    # A face that has faced the weather.
    p = canvas("skin", spec.skin, 0.52)
    p.shade(p.remap(p.noise(30.0, detail=3.0), 0.90, 1.08))
    for colour, middle, radii, much, core in flushes(spec):
        p.tint(colour, p.spot(middle, radii, core=core), much)
    on = marks(spec)
    creases = p.marks(on["crease"])
    if len(on["freckle"]):
        p.tint(freckle_colour(spec.skin), p.marks(on["freckle"]))
    if creases is not None:
        p.tint(crease_colour(spec.skin), creases, CREASE)
    p.shade(0.78, p.both(p.spot(at(*NECK), (0.12, 0.12, 0.07)), 1.0))
    for name, finger in fingers().items():
        for joint in finger["joints"][:2]:
            p.tint(under(spec.skin, RED), p.spot(at(*(np.asarray(joint) + ARM_BACK * finger["radius"])), (0.017, 0.017, 0.017)), 0.38)
        tip = np.asarray(finger["joints"][3])
        back = ARM_BACK if name != "thumb" else ARM_BACK * 0.75 + FORWARD * 0.5
        nail = p.spot(at(*(tip - ARM * 0.006 + back * finger["radius"] * 0.85)), (0.0085, 0.0085, 0.0085), core=0.6)
        p.tint(under(spec.skin, (0.78, 0.50, 0.40), 0.35), nail, 0.75)
    p.roughness(p.remap(p.noise(80.0), 0.46, 0.60))
    if creases is not None:
        p.bump(p.math("SUBTRACT", 1.0, creases), 0.50, 0.0005)
    p.bump(p.cells(300.0), 0.10, 0.0008)
    p.finish()

    # Lips: the skin's own colour, gone to blood; dark inside.
    p = canvas("lips", lip_colour(spec), 0.42)
    p.shade(p.remap(p.noise(150.0, stretch=(1.0, 1.0, 0.2), detail=2.0), 0.86, 1.10))
    p.finish()

    # What shows when they part.
    p = canvas("inside", INSIDE, 0.92)
    p.finish()
    p = canvas("teeth", TEETH, 0.30)
    p.shade(0.62, p.step(p.wave(p.axis("x"), 1 / 0.0066 / k), 0.90, 1.0))
    p.finish()

    # What they wear, each part with its own paint.
    place = Place(here, k, spec.wears, at, spec)
    for key, stuff in STUFF.items():
        p = canvas(key, stuff.colour(spec), stuff.rough)
        stuff.paint(p, place)
        p.finish()

    # Eyes: the iris sits where the ball looks; a painted glint keeps them alive at a distance.
    p = canvas("eye", (0.78, 0.74, 0.68), 0.16)
    eye, ball = here("eye"), head.ball * k
    far = p.distance(eye, (0.50 * ball, BIG, 0.50 * ball))
    p.tint((0.60, 0.26, 0.20), p.step(p.distance(eye, (0.97 * ball, BIG, 0.97 * ball)), 0.72, 1.1), 0.5)
    iris = p.remap(far, 1, 0, src=(0.94, 1.04))
    p.tint(spec.iris, iris)
    p.tint(tuple(min(1.0, c * 2.3) for c in spec.iris), p.both(iris, p.both(p.band(far, 0.46, 0.80, 0.10), p.step(p.radial((eye[0], 0, eye[2]), "y", 9.0, mirror=True), 0.35, 0.65))), 0.8)
    p.shade(0.30, p.band(far, 0.86, 1.02, 0.06))
    p.tint((0.006, 0.006, 0.008), p.remap(far, 1, 0, src=(0.42, 0.50)))
    p.shade(0.52, p.remap(p.axis("z"), 0, 1, src=(eye[2] + 0.10 * ball, eye[2] + max(0.30 * ball, head.open_up * k))))      # the lid's shadow
    p.tint((0.95, 0.96, 1.0), p.remap(p.distance((eye[0] - 0.17 * ball, 0, eye[2] + 0.15 * ball), (0.125 * ball, BIG, 0.125 * ball)), 1, 0, src=(0.8, 1.1)))
    p.finish()

    return mats


# --- Weights ------------------------------------------------------------------------------------


def _weights(form: Form, suit: Tailor, detail: int, head: Head, top: int) -> None:
    suit.weigh()
    for tag in (".R", ".L"):
        _boot_weights(form, tag)
        _hand_weights(form, tag)
    head.weigh(form, detail, top)                      # what is worn on it brought its own (modelgen.parts)
    tidy(form)


def _boot_weights(form: Form, tag: str) -> None:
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
    from modelgen.animations.keeper_clips import CLIPS, FACES

    return AssetSpec(name, "character", clips=tuple(f"{name}_{clip}" for clip in (*CLIPS, *FACES)), sockets={"grip": tuple(fist())})


def build_keeper(out: str | Path, spec: KeeperSpec | None = None, name: str = "Keeper", *, size: int = 1024, samples: int = 48,
                 levels: int = 2):
    """Lay out, paint, bake, rig, animate, export and check; returns a :class:`modelgen.ship.Shipped`."""
    from modelgen.animations.keeper_clips import CLIPS, FACES
    from modelgen.feeling import BONES
    from modelgen.ship import ship_character

    spec = spec or KeeperSpec()
    skeleton = keeper_skeleton(spec)
    forms = [keeper_form(spec, d, name) for d in range(levels)]
    twins = [p for p in forms[0].grids if p.endswith(".L")] + [f.part for f in forms[0].faces if ".L" in f.part]
    # The clips are this figure's own: hips and feet are placed for these legs.
    clips = {f"{name}_{key}": (partial(pose, skeleton), seconds) for key, (pose, seconds) in CLIPS.items()}
    clips |= {f"{name}_{key}": (partial(pose, skeleton), seconds, BONES) for key, (pose, seconds) in FACES.items()}         # a layer may only touch the face
    return ship_character(keeper_spec(name), forms, keeper_materials(spec), skeleton, clips, out, size=size, samples=samples,
                          aside=twins, lit={"lids": 0.80, "eye": 0.45, "teeth": 0.75})
