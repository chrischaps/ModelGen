"""Opsroom chair — the seven-seat heart of the Cybersyn operations room.

Gui Bonsiepe's 1972 fiberglass swivel chair: an angular one-piece shell whose
wide planar armrests sweep forward and taper to points, a trapezoidal backrest
leaning back ~15°, burnt-orange cushions, a button panel inset in the right arm
and a metal tray in the left, all on a flared tulip pedestal.

Modelled as an artist would: the +X half of the shell grows out of one cube
(backrest out of the rear rim, armrest out of the side), a Mirror modifier
supplies the other half and is then applied so the two armrests can differ.
The faceted look is deliberate — flat shading with one light bevel, no subsurf.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy

from modelgen.materials import assign, assign_to_selection
from modelgen.scene import (
    add_modifier,
    apply_modifier,
    bevel_edges,
    ensure_edit_mode,
    ensure_object_mode,
    extrude_faces,
    flatten_boundary_to_mirror,
    inset_faces,
    open_mirror_seam,
    scale_selection,
    select_faces_by_normal,
    select_only,
    shade_smooth,
    translate_selection,
)

EPS = 1e-4


@dataclass(frozen=True)
class ChairProportions:
    """Every length the chair generator uses, in metres. Calibrated against the
    surviving color photo and the community STL recreation."""

    shell_width: float      # outside width across both armrests
    seat_height: float      # top of the seat pan
    seat_depth: float
    shell_thickness: float  # fiberglass pan slab
    back_height: float      # backrest rise above the seat pan
    back_tilt_deg: float
    back_taper: float       # top width as a fraction of the base width
    arm_width: float        # one armrest slab
    arm_rise: float         # armrest top above the seat pan
    arm_reach: float        # how far the armrest sweeps past the seat front
    cushion: float          # cushion thickness
    column_radius: float
    base_radius: float
    flare_height: float     # the tulip foot's height

    @property
    def inner_half(self) -> float:  # seat pan half-width between the armrests
        return self.shell_width / 2.0 - self.arm_width

    @property
    def pan_top(self) -> float:
        return self.seat_height

    @property
    def pan_bottom(self) -> float:
        return self.seat_height - self.shell_thickness

    @property
    def rear_y(self) -> float:
        return -self.seat_depth / 2.0

    @property
    def front_y(self) -> float:
        return self.seat_depth / 2.0

    @property
    def arm_top(self) -> float:
        return self.seat_height + self.arm_rise

    @property
    def back_tilt(self) -> float:
        return math.radians(self.back_tilt_deg)

    @property
    def back_top_z(self) -> float:
        return self.pan_top + self.back_height * math.cos(self.back_tilt)


def chair_proportions(
    shell_width: float = 0.86,
    seat_height: float = 0.40,
    seat_depth: float = 0.56,
    back_height: float = 0.55,
    back_tilt_deg: float = 15.0,
) -> ChairProportions:
    """The Opsroom chair's proportions, derived from a few headline dimensions."""
    if min(shell_width, seat_height, seat_depth, back_height) <= 0:
        raise ValueError("shell_width, seat_height, seat_depth and back_height must be positive")
    if not 0 <= back_tilt_deg < 45:
        raise ValueError("back_tilt_deg must be in [0, 45)")
    arm_width = 0.20 * shell_width
    if shell_width / 2.0 <= arm_width:
        raise ValueError("shell too narrow for its armrests")
    return ChairProportions(
        shell_width=shell_width,
        seat_height=seat_height,
        seat_depth=seat_depth,
        shell_thickness=0.05,
        back_height=back_height,
        back_tilt_deg=back_tilt_deg,
        back_taper=0.78,
        arm_width=arm_width,
        arm_rise=0.55 * seat_height,
        arm_reach=0.40 * seat_depth,
        cushion=0.06,
        column_radius=0.06,
        base_radius=0.28 * shell_width / 0.82 + 0.05,
        flare_height=0.12,
    )


def chair_anchors(p: ChairProportions) -> dict[str, tuple[float, float, float]]:
    """Named points on the finished chair (chair space: origin on the floor under
    the pedestal, facing +Y). Used by tests and the room assembly."""
    arm_mid_x = p.inner_half + p.arm_width / 2.0
    return {
        "pedestal_base": (0.0, 0.0, 0.0),
        "seat_center": (0.0, 0.0, p.pan_top + p.cushion),
        "back_top": (0.0, p.rear_y - math.sin(p.back_tilt) * p.back_height, p.back_top_z),
        "right_panel_center": (arm_mid_x, 0.0, p.arm_top),
        "left_tray_center": (-arm_mid_x, 0.0, p.arm_top),
    }


def build_opsroom_chair(
    shell_width: float = 0.82,
    seat_height: float = 0.40,
    seat_depth: float = 0.52,
    back_height: float = 0.55,
    back_tilt_deg: float = 15.0,
    name: str = "OpsroomChair",
    location=(0.0, 0.0, 0.0),
):
    """Model the Cybersyn Opsroom chair and return it as a single mesh object."""
    p = chair_proportions(shell_width, seat_height, seat_depth, back_height, back_tilt_deg)

    ensure_object_mode()
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)

    # 1. The +X half of the seat pan: a slab whose inner face sits on the mirror
    #    plane, between the armrests.
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    bpy.ops.transform.resize(value=(p.inner_half, p.seat_depth, p.shell_thickness))
    bpy.ops.transform.translate(
        value=(p.inner_half / 2.0, 0.0, p.pan_bottom + p.shell_thickness / 2.0)
    )
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    assign(obj, "cream")  # slot 0: every face is fiberglass until told otherwise

    # 2-4. Edit mode: grow the backrest and the armrest out of the pan.
    ensure_edit_mode(obj)
    _model_backrest(obj, p)
    _model_armrest(obj, p)
    # Open the half along the mirror plane so Mirror welds it into one surface.
    open_mirror_seam(obj)
    bevel_edges(offset=0.008, segments=1)  # soften the fiberglass edges, keep the facets
    flatten_boundary_to_mirror()
    ensure_object_mode()

    # 5. Mirror across X — and apply it, because the armrest details differ.
    add_modifier(
        obj, "MIRROR", use_axis=(True, False, False), use_clip=True, use_mirror_merge=True
    )
    apply_modifier(obj, "Mirror")

    # 6. Asymmetric armrest details: the button panel (right) and the tray (left).
    _inset_armrest_panel(obj, p, side=+1, depth=0.008, key="burnt_orange")
    _inset_armrest_panel(obj, p, side=-1, depth=0.014, key="brushed_metal")
    ensure_object_mode()

    # 7. Cushions and pedestal are their own little models, joined at the end.
    parts = [
        _model_seat_cushion(p),
        _model_back_cushion(p),
        _model_pedestal(p),
    ]
    select_only(obj)
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()

    obj.location = location
    return obj


def _model_backrest(obj, p: ChairProportions) -> None:
    """A rear rim extruded down the back of the pan, then the backrest rising out
    of it, leaning back and narrowing to a trapezoid."""
    rim = 0.06
    select_faces_by_normal(obj, (0, -1, 0), ymax=p.rear_y + EPS)
    extrude_faces((0.0, -rim, 0.0))
    # The backrest leans back: each extrusion step climbs +Z and drifts -Y.
    lean_y = -math.sin(p.back_tilt) * p.back_height
    rise_z = math.cos(p.back_tilt) * p.back_height
    select_faces_by_normal(obj, (0, 0, 1), ymax=p.rear_y - EPS)
    extrude_faces((0.0, lean_y * 0.55, rise_z * 0.55))
    extrude_faces((0.0, lean_y * 0.45, rise_z * 0.45))
    # Trapezoid: the top edge is narrower than the base (scaled about the mirror
    # plane so the inner edge stays glued to x = 0).
    scale_selection((p.back_taper, 1.0, 1.0), pivot="CURSOR")


def _model_armrest(obj, p: ChairProportions) -> None:
    """The armrest grows sideways off the pan, up into a block, then sweeps
    forward in two tapering steps that drop toward the tip."""
    # Sideways: the outboard slab under the armrest (pan-level faces only — the
    # zmax filter keeps the backrest's flank out of the selection).
    select_faces_by_normal(obj, (1, 0, 0), xmin=p.inner_half - EPS, zmax=p.pan_top + EPS)
    extrude_faces((p.arm_width, 0.0, 0.0))
    # Up: the armrest block (the xmin filter means only the outboard slab's top).
    select_faces_by_normal(obj, (0, 0, 1), xmin=p.inner_half + EPS)
    extrude_faces((0.0, 0.0, p.arm_rise))
    # Forward: the armrest sweeps ahead of the seat as a level pad (z scales about
    # the arm-top plane so the top stays flat and the underside rises), narrows a
    # touch, then hooks down into the squared nose seen in the photo and the STL.
    select_faces_by_normal(obj, (0, 1, 0), zmin=p.pan_top + EPS, xmin=p.inner_half + EPS)
    extrude_faces((0.0, p.arm_reach * 0.55, 0.0))
    scale_selection((1.0, 1.0, 0.55), pivot=(0.0, 0.0, p.arm_top))
    extrude_faces((0.0, p.arm_reach * 0.30, 0.0))
    scale_selection((0.80, 1.0, 1.0))
    extrude_faces((0.0, p.arm_reach * 0.15, -p.arm_rise * 0.30))
    # The shell's front lip drops into a short apron under the seat edge.
    select_faces_by_normal(obj, (0, 1, 0), zmax=p.pan_top + EPS, xmax=p.inner_half - EPS)
    extrude_faces((0.0, 0.02, -0.05))


def _inset_armrest_panel(obj, p: ChairProportions, *, side: int, depth: float,
                         key: str) -> None:
    """Inset a recessed rectangle into one armrest's flat top: the button panel
    on the right (+1), the tray on the left (-1)."""
    lo = p.inner_half + EPS if side > 0 else None
    hi = -p.inner_half - EPS if side < 0 else None
    n = select_faces_by_normal(
        obj, (0, 0, 1), xmin=lo, xmax=hi,
        zmin=p.arm_top - EPS, ymax=p.front_y - p.seat_depth * 0.15,
    )
    if n == 0:
        raise RuntimeError("armrest top not found for inset")
    inset_faces(thickness=0.025)
    translate_selection((0.0, 0.0, -depth))
    assign_to_selection(obj, key)


def _model_seat_cushion(p: ChairProportions):
    """The burnt-orange seat pad: a softened slab dropped onto the pan."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    cushion = bpy.context.active_object
    cushion.name = "SeatCushion"
    bpy.ops.transform.resize(
        value=(p.inner_half * 2 * 0.94, p.seat_depth * 0.88, p.cushion)
    )
    bpy.ops.transform.translate(value=(0.0, 0.015, p.pan_top + p.cushion / 2.0))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    assign(cushion, "burnt_orange")
    ensure_edit_mode(cushion)
    bevel_edges(offset=p.cushion * 0.35, segments=2)
    ensure_object_mode()
    shade_smooth(cushion)
    return cushion


def _model_back_cushion(p: ChairProportions):
    """The small back pad, resting against the tilted backrest."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pad = bpy.context.active_object
    pad.name = "BackCushion"
    h = p.back_height * 0.62
    bpy.ops.transform.resize(value=(p.inner_half * 2 * 0.80, p.cushion * 0.8, h))
    bpy.ops.object.transform_apply(scale=True)
    # Lean it with the backrest, then park it just proud of the shell's front face.
    pad.rotation_euler.x = p.back_tilt
    mid = h * 0.62
    pad.location = (
        0.0,
        p.rear_y - math.sin(p.back_tilt) * mid + p.cushion * 0.5,
        p.pan_top + math.cos(p.back_tilt) * mid,
    )
    bpy.ops.object.transform_apply(location=True, rotation=True)
    assign(pad, "burnt_orange")
    ensure_edit_mode(pad)
    bevel_edges(offset=p.cushion * 0.28, segments=2)
    ensure_object_mode()
    shade_smooth(pad)
    return pad


def _model_pedestal(p: ChairProportions):
    """The tulip base: a column whose bottom face flares out in steps to the foot
    — smooth-shaded so the steps read as one curved trumpet."""
    top = p.pan_bottom
    column_h = top - p.flare_height
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32, radius=p.column_radius, depth=column_h,
        location=(0.0, 0.0, p.flare_height + column_h / 2.0),
    )
    ped = bpy.context.active_object
    ped.name = "Pedestal"
    assign(ped, "cream")
    ensure_edit_mode(ped)
    select_faces_by_normal(ped, (0, 0, -1), zmax=p.flare_height + EPS)
    extrude_faces((0.0, 0.0, -p.flare_height * 0.55))
    scale_selection(2.2)
    extrude_faces((0.0, 0.0, -p.flare_height * 0.35))
    scale_selection(p.base_radius / (p.column_radius * 2.2))
    extrude_faces((0.0, 0.0, -p.flare_height * 0.10))
    ensure_object_mode()
    shade_smooth(ped)
    return ped
