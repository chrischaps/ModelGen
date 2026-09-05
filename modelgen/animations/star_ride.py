"""Star ride — the star hangs on to the front rim of the bowl.

The star leans forward, bracing, and both arms reach over the lip of
starthing's head and grip it, the way a child on someone's shoulders grabs
their forehead. Two clips:

* :func:`build_star_ride` — the **loop**: the star's *body* does the moving —
  it rocks deeper into the lean on each footfall (two per loop, one per step
  of a walk/run cycle) and sways side to side once per loop with the stride —
  while the hands stay planted on one spot of the rim. Each arm is re-aimed at
  its grip point every sample, so the jostle lives in the elbows, never in the
  fingertips. Give ``frames`` the body clip's length so the bumps land on the
  steps.
* :func:`build_star_ride_in` — the **transition**: a one-shot from rest to the
  loop's first frame (or back, with ``reverse=True``), so an engine can chain
  idle → ride-in → ride loop → ride-out.

Both key only the star bones, so they layer over any body clip.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Vector

from modelgen.animation import (
    key_sampled_loop,
    make_cyclic,
    name_action,
    rest_pose,
    rotate_bone,
    select_bones,
    set_playback,
)
from modelgen.animations.star_bones import StarBones
from modelgen.animations.star_wave import _check, _prepare, _wave

# Z is not mirrored: +Z swings .R forward, .L needs -Z. X+ lifts both tips.
_SIDES = (("right", 1.0, 0.0), ("left", -1.0, 0.5))  # (role, forward sign, sway phase offset)

# How far the star leans forward to brace (degrees). On the ``star`` body bone
# (base → top, parent ``head``) +X tips the top *backward*, so the lean is -X.
LEAN = 25.0

# Where the hands grip, as fractions of the arm's reach (upper + fore length)
# from the star's rest centre: out to the side, forward, and down. Probed on
# starthing: reach ≈ 12 cm, centre at z≈0.86, the bowl's front lip at y≈0.14,
# z≈0.80 — a point the arms only reach once the body leans into it.
GRIP = (0.25, 1.2, -0.5)


def _ride_body(phase: float, k: float) -> tuple[float, float]:
    """(X lean, Z sway) of the star body in degrees at ``phase`` of the loop.
    ``k`` scales the jostle only; the bracing lean is always there."""
    bump = _wave(phase, 2, -0.25)  # two footfalls per loop; peaks on the landing
    sway = _wave(phase, 1, 0.0)  # the stride rocks the star side to side
    return (-(LEAN + 4.0 * k * bump), 3.0 * k * sway)


def _apply_body(arm, bones: StarBones, lean: float, sway: float, scale: float = 1.0) -> None:
    if bones.body:
        rotate_bone(arm, bones.body, "X", lean * scale)
        rotate_bone(arm, bones.body, "Z", sway * scale)


def _reach(arm, bones: StarBones, side: str) -> float:
    upper, fore = bones.arm(side), bones.fore(side)
    return arm.pose.bones[upper].length + (arm.pose.bones[fore].length if fore else 0.0)


def _grip_targets(arm, bones: StarBones) -> dict[str, Vector]:
    """World-space grip point per side, from the rest pose."""
    out = {}
    for side in ("R", "L"):
        upper = bones.arm(side)
        if not upper:
            continue
        centre = arm.matrix_world @ arm.pose.bones[upper].head
        reach = _reach(arm, bones, side)
        sign = 1.0 if side == "R" else -1.0
        out[side] = centre + Vector((sign * GRIP[0] * reach, GRIP[1] * reach, GRIP[2] * reach))
    return out


def _arm_seeds() -> dict[str, tuple[float, float, float]]:
    """Starting angles (upper Z, upper X, fore Z) per side for the grip — roughly
    the straight-on reach, which the solver then refines onto the rim."""
    return {"R": (72.0, -40.0, 15.0), "L": (-72.0, -40.0, -15.0)}


def _pose_arm(arm, bones: StarBones, side: str, angles) -> None:
    upper, fore = bones.arm(side), bones.fore(side)
    uz, ux, fz = angles
    rotate_bone(arm, upper, "Z", uz)
    rotate_bone(arm, upper, "X", ux)
    if fore:
        rotate_bone(arm, fore, "Z", fz)


def _tip(arm, bones: StarBones, side: str) -> Vector:
    bpy.context.view_layer.update()
    name = bones.fore(side) or bones.arm(side)
    return arm.matrix_world @ arm.pose.bones[name].tail


def _clear_arm(arm, bones: StarBones, side: str) -> None:
    """Alt+R on just this arm, leaving the body's lean in place."""
    select_bones(arm, [n for n in (bones.arm(side), bones.fore(side)) if n])
    bpy.ops.pose.rot_clear()


def _plant(arm, bones: StarBones, side: str, target: Vector, seed, iterations: int = 16) -> tuple:
    """Aim one arm so its point lands on ``target`` (world space) and return the
    angles that do it. A hand-rolled IK: the same thing the IK constraint does
    (nudge each joint, see where the tip goes, correct), driven through
    ``rotate_bone`` so the final pose is a plain FK pose an engine can play."""
    import numpy as np

    n = 3 if bones.fore(side) else 2
    angles = list(seed)

    def tip_for(a):
        _clear_arm(arm, bones, side)
        _pose_arm(arm, bones, side, a)
        return np.array(_tip(arm, bones, side))

    for _ in range(iterations):
        err = np.array(target) - tip_for(angles)
        if np.linalg.norm(err) < 1e-6:  # tight, so the loop's two ends agree exactly
            break
        jac = np.zeros((3, n))
        for i in range(n):
            nudged = list(angles)
            nudged[i] += 1.0
            jac[:, i] = tip_for(nudged) - (np.array(target) - err)
        step, *_ = np.linalg.lstsq(jac, err, rcond=None)
        step = np.clip(step, -25.0, 25.0)  # degrees; keep each correction tame
        for i in range(n):
            angles[i] += float(step[i])
    _clear_arm(arm, bones, side)
    _pose_arm(arm, bones, side, angles)
    return tuple(angles)


def _jointed(bones: StarBones) -> bool:
    return bool(bones.right_fore or bones.left_fore)


def _ride_pose(arm, bones: StarBones, phase: float, k: float, targets) -> dict:
    """Pose the whole star at ``phase`` and return every angle used, so a
    transition can replay the first frame scaled. Every sample solves from the
    same seed so equal phases give identical poses (the loop must close)."""
    lean, sway = _ride_body(phase, k)
    _apply_body(arm, bones, lean, sway)
    out = {"body": (lean, sway)}
    for side, target in targets.items():
        out[side] = _plant(arm, bones, side, target, _arm_seeds()[side])
    return out


def _replay(arm, bones: StarBones, pose: dict, scale: float) -> None:
    lean, sway = pose["body"]
    _apply_body(arm, bones, lean, sway, scale)
    for side in ("R", "L"):
        if side in pose:
            _pose_arm(arm, bones, side, [a * scale for a in pose[side]])


def build_star_ride(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 48,
    fps: int = 24,
    samples: int = 12,
    intensity: float = 1.0,
    name: str = "StarRide",
    set_scene_range: bool = False,
):
    """Key the looping rim-grip and return the action.

    ``intensity`` scales how much the gait jostles the star's body (0 = a still
    brace); the hands stay on the rim whatever it is. When layering over a walk
    or run, pass the body clip's ``frames`` so the two bumps per loop coincide
    with its two footfalls."""
    _check(frames, samples, intensity)
    bones = _prepare(arm, bones)
    start, end = 1, frames + 1
    rest_pose(arm)  # the grip points are measured from the rest pose
    targets = _grip_targets(arm, bones)

    def pose_at(phase: float) -> None:
        _ride_pose(arm, bones, phase, intensity, targets)

    key_sampled_loop(arm, start, end, samples, pose_at, bones=bones.all())
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action


def build_star_ride_in(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 14,
    fps: int = 24,
    samples: int = 6,
    intensity: float = 1.0,
    reverse: bool = False,
    name: str | None = None,
    set_scene_range: bool = False,
):
    """Key a one-shot from rest to the braced rim-grip (the star leaning in as
    its arms reach out and settle onto the lip, ease-in-out) and return the
    action. Its last frame equals frame 1 of :func:`build_star_ride` built with
    the same ``intensity``, so the loop can follow without a pop. ``reverse=True``
    keys the release (``StarRideOut``). Not cyclic."""
    _check(frames, samples, intensity)
    bones = _prepare(arm, bones)
    start, end = 1, frames + 1
    # The loop's first frame: pose it once (solving the arms), remember the angles.
    rest_pose(arm)
    target = _ride_pose(arm, bones, 0.0, intensity, _grip_targets(arm, bones))

    def ease(t: float) -> float:  # a deliberate reach, settling onto the rim
        return 0.5 - 0.5 * math.cos(math.pi * t)

    def pose_at(t: float) -> None:
        amount = ease(1.0 - t) if reverse else ease(t)
        _replay(arm, bones, target, amount)

    key_sampled_loop(arm, start, end, samples, pose_at, wrap=False, bones=bones.all())
    action = name_action(arm, name or ("StarRideOut" if reverse else "StarRideIn"))
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action
