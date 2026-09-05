"""Opsroom wall panels — the six display and board types on the hexagon's walls.

One module rather than one file per panel (bending the usual convention on
purpose): the six builders share the ``_slab``/``_housing`` vocabulary and the
screen-texture plumbing, and each is still independently generatable through
:data:`PANEL_BUILDERS` and ``scripts/generate_opsroom_panels.py --panel <key>``.

Shared convention: every builder returns ONE joined mesh, centred on X, base at
z=0, back plane at y=0, face toward +Y — so wall placement is a Z-rotation plus
a translation. Screen faces carry ``Screen_<key>`` image materials (see
modelgen/materials.py); their graphic content lives in modelgen/textures.py so
the game engine can swap any static PNG for a live render target.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy

from modelgen.materials import assign, assign_to_selection
from modelgen.scene import (
    bevel_edges,
    ensure_edit_mode,
    ensure_object_mode,
    inset_faces,
    select_faces_by_normal,
    select_only,
    translate_selection,
)
from modelgen.textures import TEXTURE_BUILDERS

EPS = 1e-4
_TEXTURE_DIR = Path(__file__).resolve().parent.parent.parent / "output" / "textures"


def _texture(key: str) -> Path:
    """The PNG for screen ``key``, generating it on first use."""
    path = _TEXTURE_DIR / f"{key}.png"
    if not path.exists():
        TEXTURE_BUILDERS[key](path)
    return path


def _slab(name: str, w: float, h: float, d: float, key: str):
    """A material-assigned box: centred on X, base at z=0, back at y=0."""
    ensure_object_mode()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    bpy.ops.transform.resize(value=(w, d, h))
    bpy.ops.transform.translate(value=(0.0, d / 2.0, h / 2.0))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    assign(obj, key)
    return obj


def _screen_face(obj, screen_key: str, *, frame: float, recess: float = 0.02) -> None:
    """Turn ``obj``'s front (+Y) face into a recessed screen: inset the frame,
    sink the inner face, unwrap it and give it the ``Screen_<key>`` material."""
    ensure_edit_mode(obj)
    n = select_faces_by_normal(obj, (0, 1, 0))
    if n == 0:
        raise RuntimeError(f"{obj.name} has no front face to screen")
    inset_faces(thickness=frame)
    translate_selection((0.0, -recess, 0.0))
    idx = assign_to_selection(obj, screen_key, image_path=_texture(screen_key))
    ensure_object_mode()
    _map_screen_uvs(obj, idx)


def _map_screen_uvs(obj, material_index: int) -> None:
    """Stretch each screen face edge-to-edge across the 0..1 UV square.

    Raw data access on purpose (see CLAUDE.md): ``uv.unwrap`` keeps island
    aspect and packing margins, but a render-target screen must sample its
    texture corner-to-corner exactly. Panels face +Y, so a face's (x, z)
    extents are its screen axes. A viewer looking at the front face sees +X on
    their left, so U runs from +X down to -X to keep the image unmirrored.
    """
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    uv = obj.data.uv_layers.active.data
    for f in obj.data.polygons:
        if f.material_index != material_index:
            continue
        xs = [obj.data.vertices[v].co.x for v in f.vertices]
        zs = [obj.data.vertices[v].co.z for v in f.vertices]
        x0, x1 = min(xs), max(xs)
        z0, z1 = min(zs), max(zs)
        for li in f.loop_indices:
            co = obj.data.vertices[obj.data.loops[li].vertex_index].co
            uv[li].uv = ((x1 - co.x) / (x1 - x0), (co.z - z0) / (z1 - z0))


def _housing(name: str, w: float, h: float, d: float, screen_key: str, *,
             frame: float = 0.07, body: str = "cream", rounded: float = 0.0):
    """The workhorse: a housing slab with a recessed screen in its front face."""
    obj = _slab(name, w, h, d, body)
    if rounded > 0:
        ensure_edit_mode(obj)
        bevel_edges(offset=rounded, segments=2)
        ensure_object_mode()
    _screen_face(obj, screen_key, frame=frame)
    return obj


def _join(base, *parts):
    ensure_object_mode()
    select_only(base)
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    return base


# --- The six panels -----------------------------------------------------------


def build_projection_screen(name: str = "ProjectionScreen"):
    """A large rear-projection screen in a cream frame, tilted forward at the
    top the way the pair on the Opsroom's main wall lean into the room."""
    obj = _housing(name, 2.3, 1.7, 0.16, "projection", frame=0.08)
    obj.rotation_euler.x = math.radians(-8.0)  # top swings out from the wall
    bpy.ops.object.transform_apply(rotation=True)
    # The tilt dips the bottom front edge below the floor line; lift it back.
    lift = min(v.co.z for v in obj.data.vertices)
    bpy.ops.transform.translate(value=(0.0, 0.0, -lift))
    bpy.ops.object.transform_apply(location=True)
    return obj


def build_vsm_panel(name: str = "VsmPanel"):
    """The tall black panel with the illuminated Viable System Model flow
    diagram in its upper part, a walnut ledge at desk height below it."""
    base_h = 0.62
    obj = _slab(name, 1.15, base_h, 0.10, "panel_black")
    upper = _housing("VsmUpper", 1.15, 2.35 - base_h, 0.10, "vsm",
                     frame=0.06, body="panel_black")
    upper.location.z = base_h
    bpy.ops.object.transform_apply(location=True)
    ledge = _slab("VsmLedge", 1.25, 0.08, 0.22, "walnut")
    ledge.location.z = base_h - 0.08
    bpy.ops.object.transform_apply(location=True)
    return _join(obj, ledge, upper)


def build_datafeed_board(name: str = "DatafeedBoard"):
    """The white Datafeed index board: its rows and selector buttons are the
    backlit graphic (texture), in a shallow cream surround."""
    return _housing(name, 1.55, 1.15, 0.08, "datafeed", frame=0.05)


def build_status_board(name: str = "StatusBoard"):
    """The status/futures board of red-framed rows and yellow bars."""
    return _housing(name, 1.60, 1.05, 0.08, "status", frame=0.05)


def build_big_screen(name: str = "BigScreen"):
    """The large dark display in a rounded cream housing on the right wall."""
    return _housing(name, 1.65, 1.25, 0.24, "big", frame=0.10, rounded=0.02)


def build_crt_cluster(name: str = "CrtCluster"):
    """Three cream CRT monitors on a walnut console shelf, each with its own
    Cyberstride chart."""
    shelf = _slab(name, 1.70, 0.10, 0.55, "walnut")
    crts = []
    crt_w, gap = 0.50, 0.06
    for i, key in enumerate(("crt_0", "crt_1", "crt_2")):
        crt = _housing(f"Crt{i}", crt_w, 0.42, 0.45, key, frame=0.05, rounded=0.015)
        crt.location.x = (i - 1) * (crt_w + gap)
        crt.location.z = 0.10  # sitting on the shelf
        crt.location.y = 0.02
        bpy.ops.object.transform_apply(location=True)
        crts.append(crt)
    return _join(shelf, *crts)


PANEL_BUILDERS = {
    "projection_screen": build_projection_screen,
    "vsm_panel": build_vsm_panel,
    "datafeed_board": build_datafeed_board,
    "status_board": build_status_board,
    "big_screen": build_big_screen,
    "crt_cluster": build_crt_cluster,
}
