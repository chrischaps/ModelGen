"""Stick figure generator â€” classic box modelling.

One cube becomes a whole figure: extrude the neck and head out of the top face,
an arm out of the side, a leg out of the bottom. We model only the +X half and let
a Mirror modifier (clipped at x=0) supply the other side, then Subdivision Surface
rounds the boxes into limbs â€” exactly how an artist blocks out a character.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy

from modelgen.scene import (
    add_modifier,
    bevel_edges,
    ensure_edit_mode,
    ensure_object_mode,
    extrude_faces,
    flatten_boundary_to_mirror,
    open_mirror_seam,
    scale_selection,
    select_faces_by_normal,
    subdivide_selection,
    to_sphere,
    shade_smooth,
)


@dataclass(frozen=True)
class StickFigureProportions:
    """Every length the generator uses, derived from a few inputs. Shared with the
    rigging step so bones land exactly on the modelled joints."""

    height: float
    thickness: float
    head: float
    neck: float
    torso: float
    shoulder: float
    thigh: float
    shin: float
    upper_arm: float
    forearm: float
    hand: float
    foot: float

    @property
    def half_width(self) -> float:  # torso half-width: a torso is ~two limbs wide
        return self.thickness

    @property
    def hip_z(self) -> float:
        return self.thigh + self.shin

    @property
    def torso_top(self) -> float:
        return self.hip_z + self.torso

    @property
    def neck_top(self) -> float:
        return self.torso_top + self.neck


def stick_figure_proportions(
    height: float = 1.8, limb_thickness: float = 0.15, head_size: float = 0.34
) -> StickFigureProportions:
    """Human-ish proportions, all derived from height."""
    if height <= 0 or limb_thickness <= 0 or head_size <= 0:
        raise ValueError("height, limb_thickness and head_size must be positive")
    neck = 0.05 * height
    torso = 0.30 * height
    leg = height - torso - neck - head_size  # thigh + shin
    if leg <= 0:
        raise ValueError("head_size too large for this height")
    return StickFigureProportions(
        height=height,
        thickness=limb_thickness,
        head=head_size,
        neck=neck,
        torso=torso,
        shoulder=limb_thickness,  # height of the shoulder band the arms grow from
        thigh=0.55 * leg,
        shin=0.45 * leg,
        upper_arm=0.16 * height,
        forearm=0.14 * height,
        hand=0.05 * height,
        foot=0.10 * height,
    )


def stick_figure_joints(p: StickFigureProportions) -> dict[str, tuple[float, float, float]]:
    """Joint positions for the right (+X) side plus the centre line, matching the mesh.
    Feed to :func:`modelgen.rigging.build_humanoid_armature`."""
    t = p.thickness
    shoulder_z = p.torso_top - p.shoulder / 2.0
    arm_x0 = p.half_width + t * 0.5  # after the shoulder stub
    hip_x = p.half_width * 0.5 * 0.6  # leg centre after the hip taper
    return {
        "root": (0.0, 0.0, 0.0),  # on the floor, between the feet
        "root_tip": (0.0, p.foot, 0.0),  # points forward (+Y), one foot long
        "hips": (0.0, 0.0, p.hip_z),
        "spine": (0.0, 0.0, p.hip_z + p.torso * 0.45),
        "chest": (0.0, 0.0, p.torso_top - p.shoulder),
        "neck": (0.0, 0.0, p.torso_top),
        "head": (0.0, 0.0, p.neck_top),
        "head_top": (0.0, 0.0, p.neck_top + p.head * 1.12),
        "shoulder.R": (p.half_width * 0.5, 0.0, shoulder_z),
        "upper_arm.R": (arm_x0, 0.0, shoulder_z),
        "forearm.R": (arm_x0 + p.upper_arm, 0.0, shoulder_z),
        "hand.R": (arm_x0 + p.upper_arm + p.forearm, 0.0, shoulder_z),
        "hand_tip.R": (arm_x0 + p.upper_arm + p.forearm + p.hand * 1.3, 0.0, shoulder_z),
        "thigh.R": (hip_x, 0.0, p.hip_z),
        "shin.R": (hip_x, 0.0, p.shin),
        "foot.R": (hip_x, 0.0, 0.0),
        "toe.R": (hip_x, p.foot, 0.0),
    }


def build_stick_figure(
    height: float = 1.8,
    limb_thickness: float = 0.15,
    head_size: float = 0.34,
    subdiv_levels: int = 2,
    name: str = "StickFigure",
    location=(0.0, 0.0, 0.0),
):
    """Box-model a symmetric stick figure of roughly ``height`` metres and return it."""
    if subdiv_levels < 0:
        raise ValueError("subdiv_levels must be >= 0")
    p = stick_figure_proportions(height, limb_thickness, head_size)
    neck, head, torso = p.neck, p.head, p.torso
    thigh, shin = p.thigh, p.shin
    upper_arm, forearm, hand, foot = p.upper_arm, p.forearm, p.hand, p.foot
    t = p.thickness
    half = p.half_width

    ensure_object_mode()
    # Faces that touch the mirror plane are scaled about the 3D cursor at the origin
    # so their inner edge stays glued to x = 0.
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)
    # 1. Start from a cube and squash it into the +X half of the torso,
    #    its inner face sitting exactly on the mirror plane.
    torso_z0 = p.hip_z
    shoulder = p.shoulder
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    bpy.ops.transform.resize(value=(half, t, torso - shoulder))
    bpy.ops.transform.translate(value=(half / 2.0, 0.0, torso_z0 + (torso - shoulder) / 2.0))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # 2-6. Edit mode: pull the figure out of the box.
    ensure_edit_mode(obj)
    torso_top = torso_z0 + torso
    # Shoulder band: extrude the top face up so the torso's side is split into a
    # chest face and a shoulder face (the headless stand-in for a loop cut).
    select_faces_by_normal(obj, (0, 0, 1), zmin=torso_top - shoulder - 1e-4)
    extrude_faces((0, 0, shoulder))
    _model_arm(obj, upper_arm, forearm, hand, torso_top=torso_top, shoulder=shoulder,
               thickness=t)
    _model_leg(obj, thigh, shin, foot, torso_bottom=torso_z0, thickness=t)
    # Open the half along the mirror plane so Mirror welds it into one surface
    # (otherwise the bevel rounds the inner walls and leaves a seam).
    open_mirror_seam(obj)
    bevel_edges(offset=t * 0.08, segments=1)  # crisp-but-soft body edges
    flatten_boundary_to_mirror()  # the bevel nudges the seam verts; pin them to x = 0
    # The head comes last, after the bevel: its rings must stay un-creased so
    # Subdivision Surface can round them into a smooth ovoid.
    _model_head(obj, neck, head, torso_top=torso_top, half_width=half, depth=t)
    open_mirror_seam(obj)
    ensure_object_mode()

    # 7. Modifiers: mirror across X, then smooth.
    add_modifier(
        obj, "MIRROR", use_axis=(True, False, False), use_clip=True, use_mirror_merge=True
    )
    if subdiv_levels > 0:
        add_modifier(obj, "SUBSURF", levels=subdiv_levels, render_levels=subdiv_levels)
    shade_smooth(obj)

    obj.location = location
    return obj


def _model_head(obj, neck: float, head: float, *, torso_top: float, half_width: float,
                depth: float) -> None:
    """Neck, then a head box-modelled as a stack of rings following a circular
    profile — Subdivision Surface turns that stack into a smooth ovoid.

    ``head`` is the head's diameter; ``half_width``/``depth`` describe the torso's
    top face the neck grows from.
    """
    select_faces_by_normal(obj, (0, 0, 1), zmin=torso_top - 1e-4)

    # Neck: a slim column. Track the selected face's half-extents so each scale
    # step can target an absolute size (x is scaled about the mirror plane).
    hx, hy = half_width, depth / 2.0
    neck_r = head * 0.18
    extrude_faces((0, 0, neck * 0.3))
    scale_selection((neck_r / hx, neck_r / hy, 1.0), pivot="CURSOR")
    hx = hy = neck_r
    extrude_faces((0, 0, neck * 0.7))

    # Head: give the rings more verts (a 4-vert square can only ever subdivide into
    # a rounded square), extrude them following a circular profile, then To Sphere
    # pushes every vert onto a true sphere. Stretch slightly for an ovoid.
    subdivide_selection(cuts=1)
    radius = head / 2.0
    neck_top = torso_top + neck
    fractions = (0.05, 0.18, 0.36, 0.55, 0.73, 0.88, 1.0)
    z_prev = 0.0
    for f in fractions:
        t = 2.0 * f - 1.0
        r = max(radius * math.sqrt(max(0.0, 1.0 - t * t)), radius * 0.45)
        extrude_faces((0, 0, (f - z_prev) * head))
        scale_selection((r / hx, r / hy, 1.0), pivot="CURSOR")
        hx = hy = r
        z_prev = f
    center = (0.0, 0.0, neck_top + radius)
    select_faces_by_normal(obj, None, zmin=neck_top + head * 0.02)
    to_sphere(center)
    scale_selection((1.0, 1.0, 1.12), pivot=center)  # ovoid


def _model_arm(
    obj, upper: float, fore: float, hand: float, *, torso_top: float, shoulder: float,
    thickness: float
) -> None:
    """Shoulder, upper arm, forearm and a stubby hand out of the shoulder band's side."""
    select_faces_by_normal(obj, (1, 0, 0), zmin=torso_top - shoulder - 1e-4,
                           zmax=torso_top + 1e-4, xmax=thickness * 1.5)
    extrude_faces((thickness * 0.5, 0, 0))  # shoulder stub
    scale_selection((1.0, 0.75, 0.75))  # thin it to arm girth
    extrude_faces((upper, 0, 0))  # upper arm
    extrude_faces((fore, 0, 0))  # forearm
    extrude_faces((hand, 0, 0))  # hand
    scale_selection((1.0, 1.3, 1.3))
    extrude_faces((hand * 0.3, 0, 0))
    scale_selection((1.0, 0.3, 0.3))


def _model_leg(
    obj, thigh: float, shin: float, foot: float, *, torso_bottom: float, thickness: float
) -> None:
    """Thigh, shin and a foot out of the torso's underside (mirror supplies the other leg)."""
    select_faces_by_normal(obj, (0, 0, -1), zmin=torso_bottom - 1e-4, zmax=torso_bottom + 1e-4)
    # A short hip block, then shrink the sole about its own centre: the leg that
    # grows from it pulls away from the mirror plane, so the two legs separate.
    extrude_faces((0, 0, -thickness * 0.5))
    scale_selection((0.6, 0.7, 1.0))
    extrude_faces((0, 0, -thigh + thickness * 0.5))
    scale_selection((0.85, 0.85, 1.0))
    extrude_faces((0, 0, -shin))
    # Foot: a short ankle block, then step the front face forward (+Y).
    extrude_faces((0, 0, -thickness * 0.3))
    select_faces_by_normal(obj, (0, 1, 0), zmax=thickness * 0.4)
    extrude_faces((0, foot, 0))
    scale_selection((1.0, 1.0, 0.6))
