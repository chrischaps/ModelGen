"""Cube generator — built the way an artist would: Add > Mesh > Cube.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import bpy

from modelgen.scene import ensure_object_mode


def build_cube(size: float = 2.0, name: str = "Cube", location=(0.0, 0.0, 0.0)):
    """Add a cube via the primitive operator and return the new object."""
    if size <= 0:
        raise ValueError("size must be positive")
    ensure_object_mode()
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    return obj
