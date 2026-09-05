"""Whisperwing — an imported character (``whisperwing.glb``) prepared for our rig.

A moth-sprite: round head with two dark eyes, a teardrop body on two slender legs,
thin stick arms held in a T, two big petal wings folded behind the head and a leaf
tail hanging behind the body. Like starthing this module models nothing — it
imports, tidies (face +Y, feet on the floor) and *measures* the body so
:func:`modelgen.rigging.rig_humanoid` knows where the joints are.

Anatomy is read from the mesh's loose shells rather than raw slices: after the
weld the glb settles into exactly the parts an artist would name — body (head,
torso, arms, legs in one piece), wing.R / wing.L, tail, and two eyes. Measuring
the body shell alone keeps the wings from fooling the width heuristics, and the
shell vertex sets drive the post-rig weight split (see
``modelgen.characters.whisperwing``).
"""

from __future__ import annotations

import bpy

from modelgen.generators.starthing import Joints, _slices, build_starthing
from modelgen.scene import ensure_object_mode, select_only

Shells = dict[str, list[int]]  # part name -> vertex indices ("eye" parts numbered)


def build_whisperwing(glb_path, name: str = "Whisperwing", **kwargs):
    """Import and tidy the glb. The recipe (face +Y, weld the ~255 UV-split shells,
    feet at Z=0) is exactly starthing's, so this delegates to
    :func:`modelgen.generators.starthing.build_starthing`."""
    return build_starthing(glb_path, name=name, **kwargs)


def whisperwing_shells(obj) -> Shells:
    """Flood-fill the mesh into its loose shells and name them.

    Largest shell is the body; the two large off-centre shells are the wings
    (``wing.R`` on +X); the large central one behind the body is the tail; anything
    small left over (the eyes) becomes ``eye0``, ``eye1``, ...
    """
    import bmesh

    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    seen: set[int] = set()
    comps: list[list] = []
    for v in bm.verts:
        if v.index in seen:
            continue
        stack, comp = [v], []
        seen.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in seen:
                    seen.add(o.index)
                    stack.append(o)
        comps.append(comp)
    comps.sort(key=len, reverse=True)

    mw = obj.matrix_world
    shells: Shells = {}
    eyes = 0
    for i, comp in enumerate(comps):
        idx = [v.index for v in comp]
        pts = [mw @ v.co for v in comp]
        cx = sum(p.x for p in pts) / len(pts)
        cy = sum(p.y for p in pts) / len(pts)
        if i == 0:
            shells["body"] = idx
        elif len(comp) > 100 and cx > 0.02:
            shells["wing.R"] = idx
        elif len(comp) > 100 and cx < -0.02:
            shells["wing.L"] = idx
        elif len(comp) > 100 and cy < 0.0:
            shells["tail"] = idx
        else:
            shells[f"eye{eyes}"] = idx
            eyes += 1
    bpy.ops.object.mode_set(mode="OBJECT")
    missing = {"body", "wing.R", "wing.L", "tail"} - set(shells)
    if missing:
        raise ValueError(f"could not identify shells: {sorted(missing)}")
    return shells


def whisperwing_joints(obj, shells: Shells | None = None, n_slices: int = 40) -> Joints:
    """Measure ``obj`` and return joints for the humanoid table plus the wing and
    tail bones, right (+X) side and centre line only."""
    shells = shells or whisperwing_shells(obj)
    mw = obj.matrix_world
    body = [mw @ obj.data.vertices[i].co for i in shells["body"]]
    z_top = max(p.z for p in body)

    # Arm line: the thin T-pose rod is the only body geometry past |x| = 0.3.
    rod = [p for p in body if abs(p.x) > 0.3]
    shoulder_z = sum(p.z for p in rod) / len(rod)
    arm_reach = max(p.x for p in rod)

    # Slice the body shell alone (the wings would otherwise win every width test).
    bands = _slices(obj, n_slices, body)
    widths = [(z, max(abs(xs[0]), abs(xs[-1]))) for z, xs in bands]
    torso_w = max(w for z, w in widths if 0.1 * shoulder_z < z < shoulder_z - 0.03 and w < 0.3)

    # Hips: the lowest band wide enough to be the teardrop, not the legs.
    hip_z = next(z for z, w in widths if w > 0.55 * torso_w)
    # Legs: below mid-thigh, off the centre line, in front of the little tail spike.
    leg_pts = [p for p in body if p.z < 0.5 * hip_z and abs(p.x) > 0.005 and p.y > -0.08]
    leg_x = sum(abs(p.x) for p in leg_pts) / len(leg_pts)

    # Neck: the narrowest body band above the arm rod (the head flares above it).
    above = [(z, w) for z, w in widths if z > shoulder_z + 0.02]
    neck_z = min(above[: max(1, len(above) // 3)], key=lambda zw: zw[1])[0]

    chest_z = shoulder_z - (shoulder_z - hip_z) * 0.15
    spine_z = hip_z + (chest_z - hip_z) * 0.45
    head_z = neck_z + (z_top - neck_z) * 0.10
    head_top_z = neck_z + (z_top - neck_z) * 0.85
    foot_len = max(torso_w * 0.5, 0.04)

    upper_x = torso_w * 1.2
    hand_x = arm_reach * 0.9
    fore_x = upper_x + (hand_x - upper_x) * 0.5

    joints: Joints = {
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

    # Wing: root at the innermost edge, tip at the outermost point, one joint
    # mid-span so the wing can curl in two segments.
    wing = [mw @ obj.data.vertices[i].co for i in shells["wing.R"]]
    w_root = min(wing, key=lambda p: p.x)
    w_tip = max(wing, key=lambda p: p.x)
    joints["wing_root.R"] = (w_root.x, w_root.y, w_root.z)
    joints["wing_mid.R"] = tuple(w_root.lerp(w_tip, 0.55))
    joints["wing_end.R"] = (w_tip.x, w_tip.y, w_tip.z)

    # Tail: from where the leaf attaches (its highest point) down to its lowest.
    tail = [mw @ obj.data.vertices[i].co for i in shells["tail"]]
    t_top = max(tail, key=lambda p: p.z)
    t_tip = min(tail, key=lambda p: p.z)
    joints["tail"] = (0.0, t_top.y, t_top.z)
    joints["tail_tip"] = (0.0, t_tip.y, t_tip.z)
    return joints
