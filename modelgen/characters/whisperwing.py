"""Whisperwing — a moth-sprite on the humanoid rig.

The body (head, torso, stick arms, legs) takes the generic humanoid rig and clips
unchanged; the petal wings and the leaf tail get their own bones off ``chest`` so
they can flap and sway on their own — and so automatic weights can be tidied to
keep them from dragging the head around.
"""

from __future__ import annotations

import bpy

from modelgen.generators.whisperwing import Shells, whisperwing_joints, whisperwing_shells
from modelgen.rigging import HUMANOID_BONES, rig_humanoid
from modelgen.scene import ensure_object_mode, select_only

# The humanoid table plus a two-bone wing per side (root → mid → tip, so the wing
# can curl) and one tail bone. All hang off ``chest`` unconnected; Symmetrize
# makes wing .L from .R and leaves the centred tail alone.
WHISPERWING_BONES = HUMANOID_BONES + (
    ("wing.R", "wing_root.R", "wing_mid.R", "chest"),
    ("wing_tip.R", "wing_mid.R", "wing_end.R", "wing.R"),
    ("tail", "tail", "tail_tip", "chest"),
)

# Which vertex groups each non-body shell is allowed to keep after automatic
# weights. Eyes ride the head; each wing its own two bones; the tail its bone.
_KEEP = {
    "wing.R": {"wing.R", "wing_tip.R"},
    "wing.L": {"wing.L", "wing_tip.L"},
    "tail": {"tail"},
    "eye": {"head"},
}


def whisperwing_profile(obj) -> tuple[dict, tuple]:
    """Measure ``obj`` and return ``(joints, bones)`` for
    :func:`modelgen.rigging.rig_humanoid`."""
    return whisperwing_joints(obj), WHISPERWING_BONES


def whisperwing_split_weights(obj, shells: Shells) -> None:
    """Automatic weights bleed between the shells (the wing bones run close to the
    head, the tail bone through the torso's shadow), so the head would drag the
    wings and the spine the tail. Tidy it the way an artist does after Ctrl+P:
    select each shell, remove it from every group that isn't its own; then remove
    the wing/tail groups from the body; finally normalise."""
    all_groups = {g.name for g in obj.vertex_groups}
    special_groups = set().union(*_KEEP.values()) - {"head"}

    def remove_selected_from(groups):
        for name in sorted(groups & all_groups):
            bpy.ops.object.vertex_group_set_active(group=name)
            bpy.ops.object.vertex_group_remove_from()

    def select_shell(indices):
        import bmesh

        bpy.ops.mesh.select_all(action="DESELECT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        for i in indices:
            bm.verts[i].select = True
        bm.select_flush(True)
        bmesh.update_edit_mesh(obj.data)

    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    for part, indices in shells.items():
        if part == "body":
            continue
        keep = _KEEP["eye"] if part.startswith("eye") else _KEEP[part]
        select_shell(indices)
        remove_selected_from(all_groups - keep)
    select_shell(shells["body"])
    remove_selected_from(special_groups)
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    select_only(obj)
    _rescue_weightless(obj, shells)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)


def _rescue_weightless(obj, shells: Shells) -> None:
    """Bone heat misses the odd vertex entirely (the right eye gets only wing
    weights, which the split just removed), and a weightless vertex stays frozen
    at rest — a floating eye in the flying pose. Pin each one to its nearest
    *allowed* deform bone: a special shell may only use its keep set (an eye must
    not grab the nearby wing back). No operator assigns per-vertex weights, so
    this is a direct ``vertex_groups[...].add`` (allowed: no op does the job)."""
    arm = obj.find_armature()
    bones = {b.name: b for b in arm.data.bones if b.use_deform}
    groups = {g.name: g for g in obj.vertex_groups}
    allowed = {}
    for part, indices in shells.items():
        keep = bones.keys() if part == "body" else (_KEEP["eye"] if part.startswith("eye") else _KEEP[part])
        for i in indices:
            allowed[i] = keep
    rescued = 0
    for v in obj.data.vertices:
        if sum(g.weight for g in v.groups) > 1e-4:
            continue
        p = obj.matrix_world @ v.co
        name = min(
            (n for n in allowed[v.index] if n in bones),
            key=lambda n: (arm.matrix_world @ bones[n].head_local.lerp(bones[n].tail_local, 0.5) - p).length_squared,
        )
        if name not in groups:
            groups[name] = obj.vertex_groups.new(name=name)
        groups[name].add([v.index], 1.0, "REPLACE")
        rescued += 1
    if rescued:
        print(f"[modelgen] rescued {rescued} weightless verts")


def rig_whisperwing(obj, name: str | None = None):
    """Measure, rig (humanoid + wings + tail) and tidy the weights. Returns the
    armature."""
    shells = whisperwing_shells(obj)
    joints = whisperwing_joints(obj, shells)
    arm = rig_humanoid(obj, joints, name=name, bones=WHISPERWING_BONES)
    whisperwing_split_weights(obj, shells)
    return arm
