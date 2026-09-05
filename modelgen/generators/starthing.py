"""Starthing — an imported character (``output/starthing.glb``) prepared for our rig.

Unlike the other generators this one doesn't model anything: it imports a mesh an
artist (or another tool) already made, tidies it up the way you would before
rigging (face +Y, feet on the floor, transforms applied) and *measures* the body
so :func:`modelgen.rigging.rig_humanoid` knows where the joints are.

Joints are estimated from horizontal slices of the mesh: the lowest slice that is
solid across the centre line is the crotch, the widest slice is the arm line, the
narrowest slice above that is the neck. It assumes a symmetric T-pose, which is
what starthing is.
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy

from modelgen.scene import ensure_object_mode, select_only

Joints = dict[str, tuple[float, float, float]]


def build_starthing(
    glb_path: str | Path,
    name: str = "Starthing",
    faces_negative_y: bool = True,
    weld_threshold: float = 1e-4,
):
    """Import the glb, orient it to our convention (+Y forward, feet at Z=0) and
    return the mesh object."""
    ensure_object_mode()
    bpy.ops.import_scene.gltf(filepath=str(Path(glb_path).resolve()))
    meshes = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise ValueError(f"expected one mesh in {glb_path}, found {len(meshes)}")
    obj = meshes[0]
    obj.name = name
    obj.data.name = name

    # The glTF importer leaves starthing facing -Y; our rig walks along +Y.
    select_only(obj)
    if faces_negative_y:
        bpy.ops.transform.rotate(value=math.pi, orient_axis="Z", center_override=(0, 0, 0))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # The glb arrives as ~180 loose shells (every UV/normal split is a real split).
    # Bone-heat weighting can't solve on that, so weld it first: Edit mode >
    # Select All > Merge by Distance. A tiny threshold is enough to make it watertight.
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=weld_threshold)
    bpy.ops.mesh.dissolve_degenerate(threshold=weld_threshold)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Stand it on the floor.
    lowest = min((obj.matrix_world @ v.co).z for v in obj.data.vertices)
    bpy.ops.transform.translate(value=(0.0, 0.0, -lowest))
    bpy.ops.object.transform_apply(location=True)
    return obj


def _slices(obj, n: int = 50, pts=None):
    """Split the mesh (or the given world-space ``pts``) into ``n`` horizontal bands;
    return (z_centre, sorted xs) per band."""
    if pts is None:
        pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    z0 = min(p.z for p in pts)
    z1 = max(p.z for p in pts)
    step = (z1 - z0) / n
    bands: list[list[float]] = [[] for _ in range(n)]
    for p in pts:
        i = min(int((p.z - z0) / step), n - 1)
        bands[i].append(p.x)
    return [(z0 + (i + 0.5) * step, sorted(xs)) for i, xs in enumerate(bands) if xs]


def _centre_gap(xs: list[float]) -> float:
    """Width of the empty span straddling x=0 (0 if the slice is solid there)."""
    return next((b - a for a, b in zip(xs, xs[1:]) if a < 0.0 < b), 0.0)


def starthing_joints(obj, n_slices: int = 50) -> Joints:
    """Measure ``obj`` and return joint positions for the right (+X) side plus the
    centre line, in the format :func:`build_humanoid_armature` expects."""
    bands = _slices(obj, n_slices)
    z_top = max(z for z, _ in bands)
    widths = [(z, xs[-1]) for z, xs in bands]  # max +x per band
    arm_reach = max(w for _, w in widths)

    # Crotch: lowest band that is solid across the centre line.
    hip_z = next(z for z, xs in bands if _centre_gap(xs) < 0.005)
    # Leg centre: mean |x| of everything below mid-thigh.
    leg_xs = [abs(x) for z, xs in bands if z < hip_z * 0.5 for x in xs]
    leg_x = sum(leg_xs) / len(leg_xs)
    # Arm line: centre of the bands that reach (nearly) full arm span.
    arm_bands = [z for z, w in widths if w > 0.8 * arm_reach]
    shoulder_z = sum(arm_bands) / len(arm_bands)
    # Torso half-width below the arm line gives the shoulder stub length.
    torso_w = max(w for z, w in widths if hip_z < z < shoulder_z - 0.02)
    # Neck: the narrowest band above the arms, stopping where the head flares out
    # (otherwise the star's tip would win).
    above = [(z, w) for z, w in widths if z > shoulder_z + 0.02]
    flare = next((i for i, (_, w) in enumerate(above) if w > 2.0 * torso_w), len(above))
    neck_z = min(above[: max(flare, 1)], key=lambda zw: zw[1])[0]

    chest_z = shoulder_z - (shoulder_z - hip_z) * 0.15
    spine_z = hip_z + (chest_z - hip_z) * 0.45
    head_z = neck_z + (z_top - neck_z) * 0.10
    head_top_z = neck_z + (z_top - neck_z) * 0.85
    foot_len = max(torso_w, 0.04)

    upper_x = torso_w * 1.2
    hand_x = arm_reach * 0.9
    fore_x = upper_x + (hand_x - upper_x) * 0.5
    return {
        "root": (0.0, 0.0, 0.0),
        "root_tip": (0.0, foot_len, 0.0),
        "hips": (0.0, 0.0, hip_z),
        "spine": (0.0, 0.0, spine_z),
        "chest": (0.0, 0.0, chest_z),
        "neck": (0.0, 0.0, neck_z),
        "head": (0.0, 0.0, head_z),
        "head_top": (0.0, 0.0, head_top_z),
        "shoulder.R": (torso_w * 0.4, 0.0, shoulder_z),
        "upper_arm.R": (upper_x, 0.0, shoulder_z),
        "forearm.R": (fore_x, 0.0, shoulder_z),
        "hand.R": (hand_x, 0.0, shoulder_z),
        "hand_tip.R": (arm_reach, 0.0, shoulder_z),
        "thigh.R": (leg_x, 0.0, hip_z),
        "shin.R": (leg_x, 0.0, hip_z * 0.5),
        "foot.R": (leg_x, 0.0, 0.0),
        "toe.R": (leg_x, foot_len, 0.0),
    }


def select_star_shell(obj) -> None:
    """Enter edit mode with the star selected: the loose shell that owns the
    topmost vertex. Click the top vertex, then Select > Select Linked (``L``).
    Leaves ``obj`` in edit mode."""
    import bmesh

    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    bpy.ops.mesh.select_all(action="DESELECT")
    # Clicking one vertex has no headless operator; flag it through the edit-mesh
    # bmesh (the same minimal raw-data step scene.select_faces_by_normal takes).
    bm = bmesh.from_edit_mesh(obj.data)
    top = max(bm.verts, key=lambda v: (obj.matrix_world @ v.co).z)
    top.select = True
    bm.select_flush(True)
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.mesh.select_linked(delimit=set())


def _star_shell_points(obj):
    """World-space vertices of the star (see :func:`select_star_shell`)."""
    import bmesh

    select_star_shell(obj)
    bm = bmesh.from_edit_mesh(obj.data)
    pts = [obj.matrix_world @ v.co for v in bm.verts if v.select]
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    return pts


def starthing_star_joints(
    obj, body: Joints | None = None, n_slices: int = 30, elbow: float = 0.45
) -> Joints:
    """Measure the star inside starthing's head and return joints for one "star
    arm": centre → elbow → right-hand point. The left arm comes from Symmetrize. ``body`` (from :func:`starthing_joints`) is
    used for sanity checks."""
    pts = _star_shell_points(obj)
    z0 = min(p.z for p in pts)
    z1 = max(p.z for p in pts)
    bands = _slices(obj, n_slices, pts)
    # The side points sit in the star's middle band of heights; the top point and
    # the two lower points live outside it.
    mid = [(z, xs[-1]) for z, xs in bands if z0 + 0.3 * (z1 - z0) <= z <= z0 + 0.7 * (z1 - z0)]
    z_tip, x_tip = max(mid, key=lambda zw: zw[1])
    z_centre = 0.5 * (z0 + z1)

    if body is not None:
        if z0 < body["neck"][2]:
            raise ValueError("star shell reaches below the neck: select_linked grabbed the body")
        if x_tip > body["hand_tip.R"][0]:
            raise ValueError("star point wider than the arm span: not the star shell")
    # Two bones per arm: centre → elbow (at the root of the point, where it
    # leaves the star's body) → tip. ``elbow`` is that split as a fraction.
    # A body bone for the star itself, from where it sits in the bowl up to its
    # top point, so it can lean and bob as a whole; the arms hang off it.
    return {
        "star_base": (0.0, 0.0, z0),
        "star_top": (0.0, 0.0, z1),
        "star_arm.R": (0.0, 0.0, z_centre),
        "star_elbow.R": (elbow * 0.95 * x_tip, 0.0, z_centre + elbow * (z_tip - z_centre)),
        "star_arm_tip.R": (0.95 * x_tip, 0.0, z_tip),
    }
