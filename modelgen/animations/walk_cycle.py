"""Walk cycle — a relaxed humanoid walk, in place or travelling.

One cycle is two steps: the right foot strikes at phase 0, the left at 0.5. The
poses an animator blocks — contact, down, passing, up — fall out of a few
functions of phase, so the whole cycle is ``pose_at(phase)`` and
:func:`~modelgen.animation.key_sampled_loop` blocks it on ``samples`` frames:

* the stance thigh sweeps linearly (the body passes over the foot at constant
  speed) and the swing thigh comes through on a half-cosine; the knee folds
  while swinging and gives a little on weight acceptance, never locking;
* the stance foot is kept flat on the floor (its world pitch cancels thigh + shin),
  the swinging foot droops mid-air and lifts its toes before the strike;
* the hips drop by exactly what the stance leg, at its current thigh and knee
  angles, loses in height, so the planted foot never pierces the floor;
* the pelvis yaws with the leading leg and rolls onto the stance hip; the chest
  counter-rotates and the head cancels the rest, so the gaze stays forward;
* arms hang and swing opposite their own leg, elbows softer on the forward swing.

**Root motion** is optional. With ``root_motion=True`` the ``root`` bone travels
``stride_length`` along its +Y (forward) every cycle, keyed linearly and looped with
a *repeat-with-offset* Cycles modifier so it keeps going; in place, the root stays
at zero and the body walks on the spot. Exported glTF carries one cycle; an engine
loops it and accumulates the root translation itself.

Like the other clips this one depends on bone *names* only via :class:`WalkBones`
(defaults match ``modelgen.rigging.HUMANOID_BONES``); missing roles are skipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from modelgen.animation import (
    key_sampled_loop,
    make_cyclic,
    name_action,
    rotate_bone,
    set_playback,
    translate_bone,
    use_euler_rotation,
)

Limb = tuple[str | None, str | None, str | None]  # upper/forearm/hand or thigh/shin/foot


@dataclass(frozen=True)
class WalkBones:
    """Which bone plays which role. ``None`` skips the role."""

    root: str | None = "root"
    hips: str | None = "hips"
    spine: str | None = "spine"
    chest: str | None = "chest"
    neck: str | None = "neck"
    head: str | None = "head"
    right_arm: Limb = ("upper_arm.R", "forearm.R", "hand.R")
    left_arm: Limb = ("upper_arm.L", "forearm.L", "hand.L")
    right_leg: Limb = ("thigh.R", "shin.R", "foot.R")
    left_leg: Limb = ("thigh.L", "shin.L", "foot.L")

    def present(self, arm) -> "WalkBones":
        """Drop any role whose bone is not on ``arm``."""
        names = {b.name for b in arm.data.bones}

        def keep(n):
            return n if n in names else None

        def limb(t):
            return tuple(keep(n) for n in t)

        return WalkBones(
            root=keep(self.root), hips=keep(self.hips), spine=keep(self.spine),
            chest=keep(self.chest), neck=keep(self.neck), head=keep(self.head),
            right_arm=limb(self.right_arm), left_arm=limb(self.left_arm),
            right_leg=limb(self.right_leg), left_leg=limb(self.left_leg),
        )

    def all(self) -> list[str]:
        single = [n for n in (self.root, self.hips, self.spine, self.chest, self.neck, self.head) if n]
        limbs = [n for t in (self.right_arm, self.left_arm, self.right_leg, self.left_leg) for n in t if n]
        return single + limbs


# Gait amplitudes at intensity 1 (degrees unless noted).
THIGH_FWD = 25.0  # hip flexion: thigh ahead of vertical at contact
THIGH_BACK = 12.0  # hip extension: thigh behind vertical at toe-off (much less)
KNEE_SWING = 50.0  # peak knee bend mid-swing
KNEE_STANCE = 6.0  # weight-acceptance flex while standing
KNEE_MIN = 8.0  # the knee never locks straight
KNEE_TOEOFF = 20.0  # already folding as the trailing foot leaves the floor
FOOT_DROOP = 18.0  # toes down mid-swing
TOE_UP = 12.0  # toes up just before the strike
ARM_SWING = 14.0  # upper arm fore/aft
ELBOW = 12.0  # resting elbow bend; a further ELBOW_SWING on the forward swing
ELBOW_SWING = 10.0
HIP_YAW = 4.0
HIP_ROLL = 2.5
CHEST_YAW = 7.0
CHEST_ROLL = 2.0
LEAN = 3.0  # forward lean in the spine


def build_walk_cycle(
    arm,
    bones: WalkBones = WalkBones(),
    *,
    frames: int = 32,
    fps: int = 24,
    samples: int = 8,
    stride_length: float | None = None,
    root_motion: bool = False,
    intensity: float = 1.0,
    lead_side: str = "R",
    name: str = "WalkCycle",
    set_scene_range: bool = True,
):
    """Key a looping walk on ``arm`` and return the action.

    ``frames`` is one full cycle (two steps; 32 @ 24 fps ≈ 1.3 s, a relaxed pace),
    ``samples`` how many poses are blocked across it (8 = contact/down/passing/up
    per step), ``intensity`` scales every swing (0 stands still), ``lead_side`` which
    foot strikes at frame 1. ``stride_length`` (metres per cycle) defaults to what
    the legs actually cover, ``2 · leg · (sin fwd + sin back)``, so a travelling root
    keeps the planted foot roughly still; it only moves the rig when
    ``root_motion`` is on and is recorded on the action as ``["stride_length"]``.
    """
    if frames < 4:
        raise ValueError("frames must be >= 4")
    if samples < 3:
        raise ValueError("samples must be >= 3")
    if intensity < 0:
        raise ValueError("intensity must be >= 0")
    lead_side = lead_side.upper()
    if lead_side not in ("R", "L"):
        raise ValueError("lead_side must be 'R' or 'L'")
    bones = bones.present(arm)
    if not bones.all():
        raise ValueError(f"{arm.name} has none of the bones the walk cycle uses")
    if root_motion and not bones.root:
        raise ValueError(f"{arm.name} has no root bone to carry root motion")

    thigh_len, shin_len = _leg_lengths(arm, bones)
    leg = thigh_len + shin_len
    if stride_length is None:
        # Each step the body passes over the planted foot from +swing to -swing;
        # a cycle is two steps.
        stride_length = 2.0 * leg * (
            math.sin(math.radians(THIGH_FWD * intensity)) + math.sin(math.radians(THIGH_BACK * intensity))
        )
    if stride_length < 0:
        raise ValueError("stride_length must be >= 0")

    start, end = 1, frames + 1  # frame `end` is the loop point
    use_euler_rotation(arm, bones.all())
    k = intensity
    shift = 0.0 if lead_side == "R" else 0.5

    def pose_at(phase: float) -> None:
        p = (phase + shift) % 1.0
        _pose_stance(arm, bones, k)
        _pose_gait(arm, bones, p, k, thigh_len, shin_len)
        if root_motion:
            travel = stride_length * phase  # unwrapped: frame `end` is one stride on
            translate_bone(arm, bones.root, (0.0, travel, 0.0))

    key_sampled_loop(arm, start, end, samples, pose_at, wrap=not root_motion)
    action = name_action(arm, name)
    make_cyclic(action, offset_bones=(bones.root,) if root_motion else ())
    # Metadata, not animation: a downstream engine can read the stride back.
    action["stride_length"] = stride_length if root_motion else 0.0
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action


# Sign conventions, probed on the symmetrized humanoid rig (T-pose, facing +Y):
#   thigh X+ → kicks forward.      shin X- → bends the knee (heel back), same on .L.
#   foot  X+ → lifts the toes, X- points them.
#   upper_arm X-90 → hangs the arm; then Z+ swings .R forward but .L *back*
#                    (Z is not mirrored). forearm Z+ bends .R's elbow forward, .L's Z-.
#   hips  Y+ → yaw (right hip forward).  Z+ → roll (right hip up).  X+ → lean back.
#   hips  local +Y is up the spine, so translate (0, dy, 0) bobs vertically.
#   chest Y+ → right shoulder forward.  Z+ → right shoulder up.  spine X- leans forward.
#   root  local +Y is world +Y: translate (0, d, 0) walks forward.


def _rot(arm, name, axis, deg):
    if name and abs(deg) > 1e-9:
        rotate_bone(arm, name, axis, deg)


def _leg_lengths(arm, bones: WalkBones) -> tuple[float, float]:
    """(thigh, shin) lengths read off the rest pose; human-ish fallbacks."""
    for thigh, shin, _ in (bones.right_leg, bones.left_leg):
        if thigh and shin:
            return arm.data.bones[thigh].length, arm.data.bones[shin].length
    return 0.45, 0.40


def _stance_height(thigh_len: float, shin_len: float, a_thigh: float, a_shin: float) -> float:
    """Hip height above the ankle for a leg at these (degrees) rotations; the shin's
    world pitch is thigh + shin, so a bent knee shortens the leg."""
    t, s = math.radians(a_thigh), math.radians(a_thigh + a_shin)
    return thigh_len * math.cos(t) + shin_len * math.cos(s)


def _pose_stance(arm, bones: WalkBones, k: float) -> None:
    """The held part: arms down at the sides, a touch of forward lean."""
    _rot(arm, bones.spine, "X", -LEAN * k)
    for up, fore, _ in (bones.right_arm, bones.left_arm):
        _rot(arm, up, "X", -90.0)


def _leg_angles(p_leg: float, k: float) -> tuple[float, float, float]:
    """(thigh, shin, foot) rotations for a leg whose contact is at ``p_leg == 0``.
    Stance is the first half of the cycle, swing the second."""
    if p_leg < 0.5:
        # Stance: the body passes over the planted foot at constant speed, so the
        # thigh sweeps *linearly* from +swing to -swing (a cosine would make the
        # foot skate). Knee never locks; a little give after contact; sole flat.
        v = p_leg / 0.5
        thigh = (THIGH_FWD - (THIGH_FWD + THIGH_BACK) * v) * k
        shin = -(KNEE_MIN + KNEE_STANCE * math.sin(math.pi * v) + (KNEE_TOEOFF - KNEE_MIN) * v * v) * k
        pitch = 0.0
    else:
        # Swing: thigh comes through on a half-cosine, the knee folds (peaking late
        # so the leg is still short when it reaches forward), toes droop mid-air
        # then lift ahead of the strike.
        u = (p_leg - 0.5) / 0.5
        thigh = (-THIGH_BACK + (THIGH_FWD + THIGH_BACK) * (1.0 - math.cos(math.pi * u)) / 2.0) * k
        base = KNEE_TOEOFF - (KNEE_TOEOFF - KNEE_MIN) * u  # eases from toe-off to contact
        shin = -(base + (KNEE_SWING - base) * math.sin(math.pi * u**1.3)) * k
        pitch = math.sin(math.pi * u) * k * (-FOOT_DROOP * (1.0 - u) + TOE_UP * u)
    foot = pitch - (thigh + shin)  # world pitch of the sole = thigh + shin + foot
    return thigh, shin, foot


def _pose_gait(arm, bones: WalkBones, p: float, k: float, thigh_len: float, shin_len: float) -> None:
    """Everything that moves, as functions of phase ``p`` (right contact at 0)."""
    c, s = math.cos(math.tau * p), math.sin(math.tau * p)

    for limb, p_leg in ((bones.right_leg, p), (bones.left_leg, (p + 0.5) % 1.0)):
        thigh, shin, foot = limb
        a_thigh, a_shin, a_foot = _leg_angles(p_leg, k)
        _rot(arm, thigh, "X", a_thigh)
        _rot(arm, shin, "X", a_shin)
        _rot(arm, foot, "X", a_foot)

    if bones.hips:
        # Drop by exactly what the stance leg, at its current angles, loses in
        # height: the planted foot stays on the floor. Lowest at contact, highest
        # over the passing position.
        a_thigh, a_shin, _ = _leg_angles(p % 0.5, k)
        drop = (thigh_len + shin_len) - _stance_height(thigh_len, shin_len, a_thigh, a_shin)
        translate_bone(arm, bones.hips, (0.0, -drop, 0.0))
        _rot(arm, bones.hips, "Y", HIP_YAW * k * c)  # pelvis follows the leading leg
        _rot(arm, bones.hips, "Z", HIP_ROLL * k * s)  # and rides up on the stance hip
    _rot(arm, bones.chest, "Y", -CHEST_YAW * k * c)  # shoulders counter the pelvis
    _rot(arm, bones.chest, "Z", -CHEST_ROLL * k * s)
    # Neck + head cancel what is left so the gaze stays forward and level.
    _rot(arm, bones.neck, "Y", (CHEST_YAW - HIP_YAW) * k * c * 0.5)
    _rot(arm, bones.head, "Y", (CHEST_YAW - HIP_YAW) * k * c * 0.5)
    _rot(arm, bones.neck, "Z", (CHEST_ROLL - HIP_ROLL) * k * s)

    # Arms swing opposite their own leg: right leg forward at p=0 → right arm back.
    # Hanging .R swings forward on Z+, hanging .L on Z-; both want -c here.
    for (up, fore, hand), sign, fwd in ((bones.right_arm, 1.0, (1.0 - c) / 2.0),
                                        (bones.left_arm, -1.0, (1.0 + c) / 2.0)):
        _rot(arm, up, "Z", -ARM_SWING * k * c)
        _rot(arm, fore, "Z", sign * (ELBOW + ELBOW_SWING * k * fwd))
