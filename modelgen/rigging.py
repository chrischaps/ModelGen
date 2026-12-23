"""Rigging — an optional, composable step after modelling.

Built the way an artist rigs: add an armature, extrude bones joint to joint on one
side, *Symmetrize*, then parent the mesh with *Automatic Weights* (Ctrl+P).
Bones carry ``.R`` / ``.L`` suffixes so a Mirror modifier mirrors the vertex
groups and both halves of a half-modelled mesh deform correctly.

Project policy: prefer ``bpy.ops`` (see CLAUDE.md).
"""

from __future__ import annotations

import bpy

from modelgen.scene import ensure_edit_mode, ensure_object_mode, select_only

# (bone, head joint, tail joint, parent) — right side only; Symmetrize makes the left.
# ``root`` is the motion bone: it sits on the floor at the origin and points forward
# (+Y), never deforms the mesh, and is where travelling clips key root motion. Every
# other bone hangs off it through ``hips``.
HUMANOID_BONES: tuple[tuple[str, str, str, str | None], ...] = (
    ("root", "root", "root_tip", None),
    ("hips", "hips", "spine", "root"),
    ("spine", "spine", "chest", "hips"),
    ("chest", "chest", "neck", "spine"),
    ("neck", "neck", "head", "chest"),
    ("head", "head", "head_top", "neck"),
    ("shoulder.R", "shoulder.R", "upper_arm.R", "chest"),
    ("upper_arm.R", "upper_arm.R", "forearm.R", "shoulder.R"),
    ("forearm.R", "forearm.R", "hand.R", "upper_arm.R"),
    ("hand.R", "hand.R", "hand_tip.R", "forearm.R"),
    ("thigh.R", "thigh.R", "shin.R", "hips"),
    ("shin.R", "shin.R", "foot.R", "thigh.R"),
    ("foot.R", "foot.R", "toe.R", "shin.R"),
)


# Hands and feet, for a figure that has them. Each finger is three bones from the
# knuckle out (``index.01.R`` ... ``index.03.R``), the first parented to the hand
# but not connected to it; ``toes.R`` carries the front of the foot. The names
# above are untouched, so every clip written for HUMANOID_BONES plays as it is.
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HUMANOID_HAND_BONES: tuple[tuple[str, str, str, str | None], ...] = tuple(
    (f"{finger}.0{k}.R", f"{finger}.0{k}.R", f"{finger}.0{k + 1}.R" if k < 3 else f"{finger}.tip.R",
     "hand.R" if k == 1 else f"{finger}.0{k - 1}.R")
    for finger in FINGERS for k in (1, 2, 3)
)
HUMANOID_TOE_BONES: tuple[tuple[str, str, str, str | None], ...] = (
    ("toes.R", "toe.R", "toe_tip.R", "foot.R"),
)
HUMANOID_FULL_BONES = HUMANOID_BONES + HUMANOID_HAND_BONES + HUMANOID_TOE_BONES

# What a game engine's skinning shader usually reads per vertex (glTF JOINTS_0 /
# WEIGHTS_0 is one set of four).
MAX_INFLUENCES = 4


def build_humanoid_armature(
    joints: dict[str, tuple[float, float, float]],
    name: str = "Rig",
    bones: tuple[tuple[str, str, str, str | None], ...] = HUMANOID_BONES,
):
    """Create a humanoid armature whose bones run between the named ``joints``.

    Only the right side is placed by hand; ``bpy.ops.armature.symmetrize`` mirrors it
    across X, naming the copies ``.L``. Returns the armature object.
    """
    missing = {j for _, h, t, _ in bones for j in (h, t)} - set(joints)
    if missing:
        raise ValueError(f"joints missing: {sorted(missing)}")

    ensure_object_mode()
    bpy.ops.object.armature_add(enter_editmode=True, location=(0.0, 0.0, 0.0))
    arm = bpy.context.active_object
    arm.name = name
    arm.data.name = name
    edit_bones = arm.data.edit_bones
    # armature_add ships one default bone; reuse it as the root.
    root = edit_bones[0]
    root.name = bones[0][0]
    for bone_name, head, tail, parent in bones:
        if bone_name != root.name:
            bpy.ops.armature.bone_primitive_add(name=bone_name)
        eb = edit_bones[bone_name]
        eb.head = joints[head]
        eb.tail = joints[tail]
        if parent is not None:
            eb.parent = edit_bones[parent]
            eb.use_connect = tuple(eb.head) == tuple(edit_bones[parent].tail)

    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.symmetrize(direction="POSITIVE_X")  # +X (.R) -> -X (.L)
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.show_in_front = True
    # The top-level motion bone must not take automatic weights (Bone Properties >
    # Deform, unticked). No operator toggles it, so it's a direct property write.
    if "root" in arm.data.bones:
        arm.data.bones["root"].use_deform = False
    return arm


def attach_armature(mesh_obj, armature_obj):
    """Parent ``mesh_obj`` to ``armature_obj`` with automatic weights (Ctrl+P >
    With Automatic Weights). Returns the Armature modifier that was added."""
    ensure_object_mode()
    select_only(mesh_obj)
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    for mod in mesh_obj.modifiers:
        if mod.type == "MIRROR":
            mod.use_mirror_vertex_groups = True
    select_only(mesh_obj)
    # Auto weights can land a hair over 1.0 on dense meshes, which the glTF
    # exporter flags as invalid; Weights > Normalize All tidies that up.
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)
    return next(m for m in mesh_obj.modifiers if m.type == "ARMATURE")


def rig_humanoid(
    mesh_obj,
    joints,
    name: str | None = None,
    bones: tuple[tuple[str, str, str, str | None], ...] = HUMANOID_BONES,
):
    """Convenience: build the armature for ``joints`` and attach ``mesh_obj`` to it.
    ``bones`` lets a character extend the humanoid table (extra limbs)."""
    arm = build_humanoid_armature(joints, name=name or f"{mesh_obj.name}Rig", bones=bones)
    attach_armature(mesh_obj, arm)
    return arm


# --- Cleaning weights up for a game --------------------------------------------


def bind_rigidly(mesh_obj, bone: str) -> int:
    """Weight Edit mode's selected vertices wholly to ``bone``: Vertex Groups >
    Remove from All, then Assign at 1.0. For the parts that must not smear
    between bones (eyes, teeth, a helmet). Returns how many verts were bound."""
    ensure_edit_mode(mesh_obj)
    count = sum(v.select for v in _edit_verts(mesh_obj))
    if not count:
        return 0
    if bone not in mesh_obj.vertex_groups:
        bpy.ops.object.vertex_group_add()
        mesh_obj.vertex_groups.active.name = bone
    bpy.ops.object.vertex_group_remove_from(use_all_groups=True)
    bpy.ops.object.vertex_group_set_active(group=bone)
    bpy.context.scene.tool_settings.vertex_group_weight = 1.0
    bpy.ops.object.vertex_group_assign()
    return count


def _edit_verts(mesh_obj):
    import bmesh

    return bmesh.from_edit_mesh(mesh_obj.data).verts


def limit_influences(mesh_obj, limit: int = MAX_INFLUENCES) -> None:
    """Weights > Limit Total, then Normalize All: no vertex follows more than
    ``limit`` bones and every vertex's weights sum to one. (An engine that reads
    four influences drops the rest *without* renormalising.)"""
    ensure_object_mode()
    select_only(mesh_obj)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=limit)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)


def unweighted_vertices(mesh_obj) -> list[int]:
    """Indices of vertices no deform group holds: what automatic weights leave
    behind when bone heat cannot reach a part."""
    return [v.index for v in mesh_obj.data.vertices if not any(g.weight > 1e-6 for g in v.groups)]
