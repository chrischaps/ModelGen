"""Flying loop — the Superman hover.

The figure lies prone along +Y, right fist punched out past the head, left arm swept
back along the hip, legs together and toes pointed. On top of that still pose sits a
layer of small, slow motion: a hover bob, a roll sway, a ripple running up the spine,
the head scanning the horizon, a faster buffet on the trailing arm and an
out-of-phase scissor in the legs. Every part moves at its own period and phase, so no
two things peak together — that is what sells "alive" rather than "metronome".

Built as an animator would block a cycle: scrub to each of ``samples`` evenly spaced
frames, pose the whole body (base pose + drift for that phase), press ``I``; then loop
the clip with a Cycles modifier. **No root motion**: the armature object never moves
and every hips offset is a whole-cycle sine, so the loop nets to zero.

Like the breathing idle, the clip depends on bone *names* only via
:class:`FlyingBones` (defaults match ``modelgen.rigging.HUMANOID_BONES``). Missing
roles are skipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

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
class FlyingBones:
    """Which bone plays which role. ``None`` skips the role."""

    hips: str | None = "hips"
    spine: str | None = "spine"
    chest: str | None = "chest"
    neck: str | None = "neck"
    head: str | None = "head"
    shoulders: tuple[str, ...] = ("shoulder.R", "shoulder.L")
    right_arm: Limb = ("upper_arm.R", "forearm.R", "hand.R")
    left_arm: Limb = ("upper_arm.L", "forearm.L", "hand.L")
    right_leg: Limb = ("thigh.R", "shin.R", "foot.R")
    left_leg: Limb = ("thigh.L", "shin.L", "foot.L")

    def present(self, arm) -> "FlyingBones":
        """Drop any role whose bone is not on ``arm``."""
        names = {b.name for b in arm.data.bones}

        def keep(n):
            return n if n in names else None

        def limb(t):
            return tuple(keep(n) for n in t)

        return FlyingBones(
            hips=keep(self.hips), spine=keep(self.spine), chest=keep(self.chest),
            neck=keep(self.neck), head=keep(self.head),
            shoulders=tuple(s for s in self.shoulders if s in names),
            right_arm=limb(self.right_arm), left_arm=limb(self.left_arm),
            right_leg=limb(self.right_leg), left_leg=limb(self.left_leg),
        )

    def all(self) -> list[str]:
        single = [n for n in (self.hips, self.spine, self.chest, self.neck, self.head) if n]
        limbs = [n for t in (self.right_arm, self.left_arm, self.right_leg, self.left_leg) for n in t if n]
        return single + list(self.shoulders) + limbs


def build_flying_loop(
    arm,
    bones: FlyingBones = FlyingBones(),
    *,
    frames: int = 72,
    fps: int = 24,
    samples: int = 8,
    intensity: float = 1.0,
    lead_side: str = "R",
    name: str = "FlyingLoop",
    set_scene_range: bool = True,
    adjust: Callable[[object], None] | None = None,
):
    """Key a looping Superman hover on ``arm`` and return the action.

    ``frames`` is one cycle (72 @ 24 fps = 3 s), ``samples`` how many poses are
    blocked across it, ``intensity`` scales the drift layer only (the pose itself is
    fixed; 0 gives a perfectly still statue), ``lead_side`` picks which fist leads.

    ``adjust`` is an optional per-character hook called with ``arm`` after the held
    pose and before the drift layer, for geometry the generic pose cannot know
    about (an oversized head the lead arm must clear, a tail, ...). Use
    :func:`modelgen.animation.rotate_bone`; rotations are additive.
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
        raise ValueError(f"{arm.name} has none of the bones the flying loop uses")

    start, end = 1, frames + 1  # frame `end` repeats frame `start`: a seamless loop
    use_euler_rotation(arm, bones.all())

    def pose_at(phase: float) -> None:
        _pose_flight(arm, bones, lead_side)
        if adjust is not None:
            adjust(arm)
        _pose_drift(arm, bones, lead_side, phase, intensity)

    key_sampled_loop(arm, start, end, samples, pose_at)
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action


# Sign conventions, probed on the symmetrized humanoid rig (T-pose, facing +Y):
#   hips  X-90  → head tips to +Y, belly faces down (prone). Afterwards the body's
#                 "up" (world +Z) is the hips bone's local +Z, its forward is local +Y.
#   hips  Y+    → rolls about the spine (right hand dips when prone). Z+ → lateral lean.
#   spine chain X+ → leans back; prone, that arches the back / lifts the gaze.
#   shoulder X+ → lifts the tip on both sides.  upper_arm / forearm / hand X+ → raises
#                 the tip on both sides (X-90 hangs the arm at the side).
#   thigh X+ → kicks forward; thigh Z+ adducts .R but abducts .L (Z is not mirrored).
#   foot  X- → points the toes.                 head Z+ → yaw (tip to -X).


def _rot(arm, name, axis, deg):
    if name and deg:
        rotate_bone(arm, name, axis, deg)


def _arms(bones: FlyingBones, lead_side: str):
    """(lead, trail) arms."""
    return (bones.right_arm, bones.left_arm) if lead_side == "R" else (bones.left_arm, bones.right_arm)


def _pose_flight(arm, bones: FlyingBones, lead_side: str) -> None:
    """The held pose: prone, arched, one fist forward, one arm back, toes pointed."""
    lead, trail = _arms(bones, lead_side)
    bank = 4.0 if lead_side == "R" else -4.0

    _rot(arm, bones.hips, "X", -90.0)  # lie down, head forward
    _rot(arm, bones.hips, "Y", bank)  # bank into the reaching shoulder
    _rot(arm, bones.spine, "X", 4.0)  # the proud, arched flying line
    _rot(arm, bones.chest, "X", 6.0)
    _rot(arm, bones.neck, "X", 10.0)  # look along the flight path, not at the ground
    _rot(arm, bones.head, "X", 14.0)

    for s in bones.shoulders:
        _rot(arm, s, "X", 6.0)  # shoulders drawn up toward the ears

    up, fore, hand = lead
    _rot(arm, up, "X", 84.0)  # punched out past the head, nearly in line with the body
    _rot(arm, fore, "X", 4.0)
    _rot(arm, hand, "X", 8.0)  # fist
    up, fore, hand = trail
    _rot(arm, up, "X", -82.0)  # swept back along the hip
    _rot(arm, fore, "X", 10.0)  # elbow soft
    _rot(arm, hand, "X", 12.0)

    for leg, adduct in ((bones.right_leg, 3.0), (bones.left_leg, -3.0)):
        thigh, shin, foot = leg
        _rot(arm, thigh, "X", -8.0)  # legs trail, slightly hyperextended
        _rot(arm, thigh, "Z", adduct)  # legs together
        _rot(arm, shin, "X", 2.0)
        _rot(arm, foot, "X", -25.0)  # toes pointed: a long line


def _wave(phase: float, cycles: float = 1.0, offset: float = 0.0) -> float:
    return math.sin(math.tau * (cycles * phase + offset))


def _pose_drift(arm, bones: FlyingBones, lead_side: str, phase: float, k: float) -> None:
    """The life layer: each part at its own period and phase, all whole cycles so
    the loop closes. Amplitudes are small on purpose — an idle in the air."""
    if k == 0.0:
        return
    lead, trail = _arms(bones, lead_side)
    w = _wave

    if bones.hips:
        # Hover bob along the body's up (bone-local +Z once prone) and a slow roll
        # sway; both are whole-cycle sines, so the hips return to zero every loop.
        translate_bone(arm, bones.hips, (0.0, 0.0, 0.025 * k * w(phase)))
        _rot(arm, bones.hips, "Y", 1.5 * k * w(phase, 1, 0.25))

    # A ripple travelling up the spine: each segment lags the one below it.
    chain = ((bones.spine, 1.2), (bones.chest, 1.0), (bones.neck, 1.5), (bones.head, 2.0))
    for i, (bone, amp) in enumerate(chain):
        _rot(arm, bone, "X", amp * k * w(phase, 1, -0.2 * i))
    _rot(arm, bones.head, "Z", 3.0 * k * w(phase, 1, 0.5))  # scanning the horizon

    for s in bones.shoulders:
        _rot(arm, s, "X", 1.0 * k * w(phase, 1, 0.5))
    _rot(arm, lead[2], "X", 2.0 * k * w(phase, 1, 0.5))  # the fist breathes
    _rot(arm, trail[0], "X", 2.0 * k * w(phase, 2))  # wind buffets the trailing arm
    _rot(arm, trail[1], "X", 3.0 * k * w(phase, 2, 0.15))

    for leg, offset in ((bones.right_leg, 0.0), (bones.left_leg, 0.5)):
        thigh, shin, foot = leg  # out of phase R vs L: a lazy scissor
        _rot(arm, thigh, "X", 2.5 * k * w(phase, 1, offset))
        _rot(arm, shin, "X", 2.0 * k * w(phase, 1, offset + 0.1))
        _rot(arm, foot, "X", 3.0 * k * w(phase, 1, offset + 0.2))
