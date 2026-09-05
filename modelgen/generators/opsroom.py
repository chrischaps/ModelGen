"""Opsroom assembly — the whole Cybersyn operations room, composed.

Builds the shell once, the chair once, each panel type once, then places seven
chairs on a ring (linked duplicates: one shared mesh datablock, so the glTF
export carries a single chair mesh referenced by seven nodes — exactly what a
game engine wants to instance) and hangs the panels on the walls the way the
surviving photo shows them.

Linked duplicates are placed with OBJECT-level transforms only. Never
``transform_apply`` on one: it either fails on the shared mesh or bakes one
chair's transform into all seven.

Everything is parented to one ``Opsroom`` Empty, which is returned;
``modelgen.preview`` frames an Empty's children automatically.
"""

from __future__ import annotations

import math

import bpy

from modelgen.generators.opsroom_chair import build_opsroom_chair
from modelgen.generators.opsroom_panels import PANEL_BUILDERS
from modelgen.generators.opsroom_shell import WALL_THICKNESS, build_opsroom_shell
from modelgen.scene import ensure_object_mode, select_only

CHAIR_RING_RADIUS = 2.8

# (panel key, wall index, offset along the wall, mount height). Wall 0 is the
# front (+Y) wall, indices increase counter-clockwise; the rear wall (3) keeps
# only the door. Layout reads left-to-right as in the photo: the projection
# screens on the front-left wall, VSM / Datafeed / status boards on the front
# wall, the big screen and CRT console on the front-right wall.
PANEL_LAYOUT = (
    ("projection_screen", 1, -1.30, 0.95),
    ("projection_screen", 1, +1.30, 0.95),
    ("vsm_panel", 0, -1.90, 0.0),
    ("datafeed_board", 0, -0.15, 1.15),
    ("status_board", 0, +1.45, 1.20),
    ("big_screen", 5, -1.10, 1.00),
    ("crt_cluster", 5, +1.15, 0.80),
)


def opsroom_layout(chairs: int = 7) -> dict:
    """Named placements — the assembly's single source of truth. Chairs are
    ``(location, z_rotation)`` on a ring, every one facing the room's centre."""
    layout = {}
    for i in range(chairs):
        theta = math.radians(90.0) + 2.0 * math.pi * i / chairs
        x, y = CHAIR_RING_RADIUS * math.cos(theta), CHAIR_RING_RADIUS * math.sin(theta)
        # The chair is authored facing +Y; after Rz(a) it faces (-sin a, cos a),
        # so a = atan2(x, -y) turns it toward the origin.
        layout[f"chair_{i}"] = ((x, y, 0.0), math.atan2(x, -y))
    layout["panels"] = PANEL_LAYOUT
    return layout


def _wall_frame(wall_index: int, across_flats: float):
    """A wall's inner mounting plane: centre angle, inward rotation, apothem."""
    phi = math.radians(90.0 + 60.0 * wall_index)
    inner_apothem = across_flats / 2.0 - WALL_THICKNESS
    # The panel faces +Y when built; Rz(a) must point it inward: a = 90deg + phi.
    return phi, math.radians(90.0) + phi, inner_apothem


def _place_on_wall(obj, wall_index: int, along: float, mount_z: float,
                   across_flats: float) -> None:
    phi, angle, apothem = _wall_frame(wall_index, across_flats)
    standoff = 0.01
    cx, cy = (apothem - standoff) * math.cos(phi), (apothem - standoff) * math.sin(phi)
    # Along-wall tangent, oriented so positive ``along`` reads to the RIGHT for
    # someone standing in the room facing the wall (matches the photo layout).
    tx, ty = math.sin(phi), -math.cos(phi)
    obj.rotation_euler = (0.0, 0.0, angle)
    obj.location = (cx + along * tx, cy + along * ty, mount_z)


def _linked_duplicate(obj):
    select_only(obj)
    bpy.ops.object.duplicate(linked=True)
    return bpy.context.active_object


def build_opsroom(
    *,
    chairs: int = 7,
    across_flats: float = 10.0,
    include_ceiling: bool = True,
    name: str = "Opsroom",
):
    """Assemble the full Opsroom and return its root Empty."""
    if chairs < 1:
        raise ValueError("chairs must be >= 1")
    layout = opsroom_layout(chairs)

    build_opsroom_shell(across_flats=across_flats, include_ceiling=include_ceiling)

    # Seven chairs, one mesh: build the first, link-duplicate the rest.
    chair = build_opsroom_chair()
    for i in range(chairs):
        placed = chair if i == 0 else _linked_duplicate(chair)
        placed.name = f"OpsroomChair_{i}"
        (loc, angle) = layout[f"chair_{i}"]
        placed.rotation_euler = (0.0, 0.0, angle)
        placed.location = loc

    # Panels: build each type once, linked-duplicate repeats (the screen pair).
    built: dict[str, bpy.types.Object] = {}
    for key, wall, along, mount_z in layout["panels"]:
        if key in built:
            panel = _linked_duplicate(built[key])
        else:
            panel = built[key] = PANEL_BUILDERS[key]()
        _place_on_wall(panel, wall, along, mount_z, across_flats)

    # One root Empty over everything.
    ensure_object_mode()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.object.empty_add(location=(0.0, 0.0, 0.0))
    root = bpy.context.active_object
    root.name = name
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = root
    root.select_set(True)
    bpy.ops.object.parent_set(type="OBJECT", keep_transform=True)
    return root
