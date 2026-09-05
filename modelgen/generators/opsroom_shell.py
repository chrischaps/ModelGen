"""Opsroom shell — the hexagonal room itself.

A six-sided cylinder gives the walls exactly the way an artist would block them
(Blender's hex cylinder already puts flat walls on ±Y, so the screen wall faces
the room's +Y and the door wall its -Y). Walnut paneling, black baseboard,
dark carpet, and a cream ceiling with a ring of warm downlights; the ceiling
and the door are plausible fills — the one surviving photo shows neither.

The door is a flush slab proud of the rear wall rather than a boolean cut — it
reads correctly at room scale and keeps the wall manifold.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math

import bpy

from modelgen.materials import assign
from modelgen.scene import (
    add_modifier,
    apply_modifier,
    delete_selected_faces,
    ensure_edit_mode,
    ensure_object_mode,
    select_faces_by_normal,
    select_only,
)

WALL_THICKNESS = 0.12


def downlight_positions(across_flats: float = 10.0, height: float = 3.2):
    """Centres of the recessed downlights: a ring of twelve plus three over the
    chair circle's centre, hanging just below the ceiling plane. Shared with the
    film pipeline, which parks a real spot lamp under each disc."""
    ring_r, n = across_flats * 0.32, 12
    spots = [(ring_r * math.cos(2 * math.pi * i / n),
              ring_r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    spots += [(0.0, 0.0), (0.9, 0.0), (-0.9, 0.0)]
    return [(x, y, height - 0.014) for x, y in spots]


def _flats_to_y(obj) -> None:
    """Blender's hex cylinder puts flat sides on +/-X; the room wants its screen
    and door walls flat on +/-Y, so every hex part turns 30 degrees."""
    select_only(obj)
    bpy.ops.transform.rotate(
        value=math.pi / 6.0, orient_axis="Z", center_override=(0.0, 0.0, 0.0)
    )
    bpy.ops.object.transform_apply(rotation=True)


def _hex_ring(name: str, radius: float, height: float, z0: float, thickness: float,
              key: str):
    """A six-sided wall band: hex cylinder, caps removed, solidified inward."""
    ensure_object_mode()
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=6, radius=radius, depth=height, location=(0.0, 0.0, z0 + height / 2.0)
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    _flats_to_y(obj)
    ensure_edit_mode(obj)
    select_faces_by_normal(obj, (0, 0, 1))
    delete_selected_faces()
    select_faces_by_normal(obj, (0, 0, -1))
    delete_selected_faces()
    ensure_object_mode()
    add_modifier(obj, "SOLIDIFY", thickness=thickness, offset=-1.0)
    apply_modifier(obj, "Solidify")
    assign(obj, key)
    return obj


def _hex_disc(name: str, radius: float, z: float, key: str, *, face_down: bool = False):
    """A filled hexagon (carpet or ceiling)."""
    ensure_object_mode()
    bpy.ops.mesh.primitive_circle_add(
        vertices=6, radius=radius, fill_type="NGON", location=(0.0, 0.0, z)
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    _flats_to_y(obj)
    if face_down:
        ensure_edit_mode(obj)
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.flip_normals()
        ensure_object_mode()
    assign(obj, key)
    return obj


def _box(name: str, size, location, key: str):
    ensure_object_mode()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    bpy.ops.transform.resize(value=tuple(size))
    bpy.ops.transform.translate(value=tuple(location))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    assign(obj, key)
    return obj


def build_opsroom_shell(
    *,
    across_flats: float = 10.0,
    height: float = 3.2,
    include_ceiling: bool = True,
    name: str = "OpsroomShell",
):
    """Build the hexagonal room and return it as a single mesh object."""
    if across_flats <= 0 or height <= 0:
        raise ValueError("across_flats and height must be positive")
    circumradius = across_flats / (2.0 * math.cos(math.radians(30.0)))
    apothem = across_flats / 2.0
    inner_apothem = apothem - WALL_THICKNESS

    parts = []
    walls = _hex_ring(name, circumradius, height, 0.0, WALL_THICKNESS, "walnut")
    parts.append(
        _hex_ring("Baseboard", circumradius - WALL_THICKNESS * 0.85, 0.12, 0.0,
                  0.03, "panel_black")
    )
    parts.append(_hex_disc("Carpet", circumradius - WALL_THICKNESS - 0.01, 0.005, "carpet"))

    # Door, flush in the rear (-Y) wall: black trim slab, walnut leaf proud of it.
    door_y = -(inner_apothem - 0.008)
    parts.append(_box("DoorTrim", (0.98, 0.012, 2.10), (0.0, door_y, 1.05), "panel_black"))
    parts.append(_box("DoorLeaf", (0.90, 0.016, 2.04), (0.0, door_y, 1.02), "walnut"))

    if include_ceiling:
        parts.append(_hex_disc("Ceiling", circumradius, height, "cream", face_down=True))
        for i, (x, y, z) in enumerate(downlight_positions(across_flats, height)):
            ensure_object_mode()
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=16, radius=0.09, depth=0.03, location=(x, y, z)
            )
            light = bpy.context.active_object
            light.name = f"Downlight{i}"
            assign(light, "downlight_warm")
            parts.append(light)

    select_only(walls)
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    return walls
