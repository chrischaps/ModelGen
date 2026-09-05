"""Starthing — two characters in one.

A humanoid body wearing a bowl for a head, with an anthropomorphic star living
inside the bowl. The body takes the generic humanoid rig and clips unchanged;
the star gets its own bones (a ``star`` body plus ``star_arm.R`` / ``.L``, under ``head``) so
it can gesture on its own layer — see ``modelgen.animations.star_*``.
"""

from __future__ import annotations

import math

import bpy

from modelgen.animation import rotate_bone, select_bones
from modelgen.generators.starthing import Joints, select_star_shell, starthing_joints, starthing_star_joints
from modelgen.rigging import HUMANOID_BONES, rig_humanoid
from modelgen.scene import ensure_object_mode, select_only

# The humanoid table plus a two-bone star arm per side: upper (centre → elbow)
# and fore (elbow → point). The upper arm hangs off ``head`` unconnected (its head
# sits mid-bone on the head bone); the forearm is connected to it.
STARTHING_BONES = HUMANOID_BONES + (
    ("star", "star_base", "star_top", "head"),
    ("star_arm.R", "star_arm.R", "star_elbow.R", "star"),
    ("star_fore.R", "star_elbow.R", "star_arm_tip.R", "star_arm.R"),
)

# Sign conventions, probed on the real rig (star arm along +X, parent ``head``):
# see modelgen/animations/star_bones.py.

# How far the lead fist swings outboard in the flying loop (about world Z, so it
# clears the bowl rim rather than passing through it). Negative = outward for .R.
LEAD_ARM_SWING_DEG = -55.0


def starthing_profile(obj) -> tuple[Joints, tuple]:
    """Measure ``obj`` and return ``(joints, bones)`` ready for
    :func:`modelgen.rigging.rig_humanoid`."""
    body = starthing_joints(obj)
    joints = {**body, **starthing_star_joints(obj, body)}
    return joints, STARTHING_BONES


def starthing_split_weights(obj) -> None:
    """Automatic weights bleed across the gap between the star and the bowl it
    sits in (the ``star`` bone runs through the bowl's interior), so the bowl
    would lean with the star. Tidy it the way an artist does after Ctrl+P: select
    the star shell, remove it from every *body* group; invert, remove the bowl and
    body from every *star* group; then normalise."""
    star_groups = {g.name for g in obj.vertex_groups if g.name.startswith("star")}
    body_groups = {g.name for g in obj.vertex_groups} - star_groups

    def remove_selected_from(groups):
        for name in sorted(groups):
            bpy.ops.object.vertex_group_set_active(group=name)
            bpy.ops.object.vertex_group_remove_from()

    select_star_shell(obj)  # edit mode, star verts selected
    remove_selected_from(body_groups)
    bpy.ops.mesh.select_all(action="INVERT")
    remove_selected_from(star_groups)
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    select_only(obj)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)


def rig_starthing(obj, name: str | None = None):
    """Measure, rig (humanoid + star bones) and tidy the weights. Returns the armature."""
    joints, bones = starthing_profile(obj)
    arm = rig_humanoid(obj, joints, name=name, bones=bones)
    starthing_split_weights(obj)
    return arm


def starthing_fly_adjust(arm) -> None:
    """Starthing's bowl head is wider than its shoulders, so the generic lead fist
    punches straight through it. Swing the lead arm outboard about the body's up
    axis (world Z once prone) so the fist passes the rim, ease it back a touch, and
    lift the head so the bowl is not pitched into the arm."""
    rotate_bone(arm, "upper_arm.R", "X", -12.0)
    select_bones(arm, ["upper_arm.R"])
    pivot = arm.matrix_world @ arm.pose.bones["upper_arm.R"].head
    bpy.ops.transform.rotate(
        value=math.radians(LEAD_ARM_SWING_DEG),
        orient_axis="Z",
        orient_type="GLOBAL",
        constraint_axis=(False, False, True),
        center_override=pivot,
    )
    rotate_bone(arm, "head", "X", -10.0)
