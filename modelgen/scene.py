"""Scene and context helpers. Operators need the right mode/selection; this
module owns that bookkeeping so generators can read like an artist's steps."""

from __future__ import annotations

import bpy


def reset_scene() -> None:
    """Start from a completely empty scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def ensure_object_mode() -> None:
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def select_only(obj) -> None:
    """Make ``obj`` the sole selected + active object."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


# --- Edit-mode vocabulary -------------------------------------------------
# These read like an artist's steps: select some faces, extrude, scale, bevel.


def ensure_edit_mode(obj) -> None:
    """Make ``obj`` active and put it in Edit mode (face select)."""
    if bpy.context.view_layer.objects.active is not obj or obj.mode != "EDIT":
        if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        select_only(obj)
        bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")


def deselect_all_mesh() -> None:
    bpy.ops.mesh.select_all(action="DESELECT")


def select_faces_by_normal(
    obj,
    axis,
    *,
    min_dot: float = 0.9,
    zmin: float | None = None,
    zmax: float | None = None,
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
) -> int:
    """Select faces whose normal points along ``axis`` (object space; ``None`` for any
    direction), optionally restricted by the face centre's x / y / z range. Returns
    the number selected.

    There is no ``bpy.ops`` "click this face" for headless use, so we touch the
    selection flags directly through the edit-mesh bmesh — the minimal raw-data
    access needed to play the role of the artist's mouse click.
    """
    import bmesh
    from mathutils import Vector

    ensure_edit_mode(obj)
    deselect_all_mesh()
    axis = Vector(axis).normalized() if axis is not None else None
    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    count = 0
    for f in bm.faces:
        c = f.calc_center_median()
        if axis is not None and f.normal.dot(axis) < min_dot:
            continue
        if zmin is not None and c.z < zmin:
            continue
        if zmax is not None and c.z > zmax:
            continue
        if xmin is not None and c.x < xmin:
            continue
        if xmax is not None and c.x > xmax:
            continue
        if ymin is not None and c.y < ymin:
            continue
        if ymax is not None and c.y > ymax:
            continue
        f.select = True
        count += 1
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return count


def extrude_faces(offset) -> None:
    """Extrude the selected faces and move the new region by ``offset``."""
    bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": tuple(offset)})


def scale_selection(factor, *, pivot="MEDIAN_POINT") -> None:
    """Scale the current selection about its median point, the 3D cursor
    (``pivot="CURSOR"``) or an explicit ``(x, y, z)`` point. (Headless
    ``transform.resize`` ignores the tool-settings pivot, so anything other than the
    median is passed explicitly via ``center_override``.)"""
    if isinstance(factor, (int, float)):
        factor = (factor, factor, factor)
    kwargs = {}
    if pivot == "CURSOR":
        kwargs["center_override"] = tuple(bpy.context.scene.cursor.location)
    elif pivot != "MEDIAN_POINT":
        kwargs["center_override"] = tuple(pivot)
    bpy.ops.transform.resize(value=tuple(factor), **kwargs)


def delete_selected_faces() -> None:
    bpy.ops.mesh.delete(type="FACE")


def open_mirror_seam(obj, axis=(-1, 0, 0), tol: float = 1e-4) -> int:
    """Delete the faces lying on the mirror plane (normal along ``axis``, centre at 0)
    so the Mirror modifier welds the halves into one open surface instead of leaving
    two inner walls. Returns the number of faces removed."""
    limits = {"xmin": -tol, "xmax": tol}
    n = select_faces_by_normal(obj, axis, **limits)
    if n:
        delete_selected_faces()
    return n


def subdivide_selection(cuts: int = 1) -> None:
    """Subdivide the selected faces (more verts to shape later)."""
    bpy.ops.mesh.subdivide(number_cuts=cuts)


def to_sphere(center, value: float = 1.0) -> None:
    """Push the selected verts onto a sphere about ``center`` (Mesh > Transform > To Sphere)."""
    bpy.ops.transform.tosphere(value=value, center_override=tuple(center))


def flatten_boundary_to_mirror(axis_index: int = 0) -> None:
    """Select the open boundary and scale it flat onto the mirror plane
    (``axis_index`` 0 = x), exactly like Select > Non-Manifold then S X 0."""
    bpy.ops.mesh.select_mode(type="VERT")
    deselect_all_mesh()
    bpy.ops.mesh.select_non_manifold(
        extend=False, use_wire=False, use_boundary=True, use_multi_face=False,
        use_non_contiguous=False, use_verts=False,
    )
    value = [1.0, 1.0, 1.0]
    value[axis_index] = 0.0
    bpy.ops.transform.resize(value=tuple(value), center_override=(0.0, 0.0, 0.0))
    deselect_all_mesh()
    bpy.ops.mesh.select_mode(type="FACE")


def bevel_edges(offset: float, segments: int = 1) -> None:
    """Bevel every edge of the mesh being edited."""
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.bevel(offset=offset, segments=segments, affect="EDGES")
    deselect_all_mesh()


def inset_faces(thickness: float, depth: float = 0.0) -> None:
    """Inset the selected faces (I in the viewport) — the border stays selected
    around a new inner region, which remains selected for the next step."""
    bpy.ops.mesh.inset(thickness=thickness, depth=depth)


def translate_selection(offset) -> None:
    """Move the current edit-mode selection by ``offset``."""
    bpy.ops.transform.translate(value=tuple(offset))


def rotate_selection(angle: float, axis: str, pivot) -> None:
    """Rotate the current selection ``angle`` radians about world ``axis``
    ("X"/"Y"/"Z") around the explicit ``pivot`` point. (Headless transforms ignore
    the tool-settings pivot, so it is always passed via ``center_override``.)"""
    bpy.ops.transform.rotate(
        value=angle,
        orient_axis=axis,
        orient_type="GLOBAL",
        center_override=tuple(pivot),
    )


def apply_modifier(obj, name: str) -> None:
    """Apply the modifier called ``name`` on ``obj`` (Ctrl+A on the stack entry)."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.modifier_apply(modifier=name)


def add_modifier(obj, kind: str, **props):
    """Add a modifier of type ``kind`` (e.g. "MIRROR") and set ``props`` on it."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.modifier_add(type=kind)
    mod = obj.modifiers[-1]
    for key, value in props.items():
        setattr(mod, key, value)
    return mod


def parent_to(child, parent) -> None:
    """Parent ``child`` to ``parent`` *without* a parent-inverse matrix (Object >
    Parent > Make Parent without Inverse), so ``child.location`` reads in the
    parent's space and exports as the glTF node's local translation. ``child``
    keeps its world placement; its ``location`` becomes parent-relative."""
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    child.select_set(True)
    parent.select_set(True)
    bpy.context.view_layer.objects.active = parent
    bpy.ops.object.parent_no_inverse_set(keep_transform=True)
    bpy.ops.object.select_all(action="DESELECT")


def set_origin(obj, point) -> None:
    """Object > Set Origin > Origin to 3D Cursor: put ``obj``'s origin at world
    ``point`` without moving its mesh, so an engine rotating the node turns it
    about that pivot."""
    ensure_object_mode()
    select_only(obj)
    bpy.context.scene.cursor.location = point
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)


def apply_transforms(obj, *, location=False, rotation=True, scale=True) -> None:
    """Ctrl+A: bake ``obj``'s rotation/scale (and optionally location) into its
    mesh so the object rests at identity — what an engine driving the node from
    script expects."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.transform_apply(location=location, rotation=rotation, scale=scale)


def shade_smooth(obj) -> None:
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.shade_smooth()


def lowest_world_z(obj) -> float:
    """World Z of ``obj``'s lowest vertex (``bound_box`` is the local box, whose
    corners drop below a rotated part's real extent)."""
    return min((obj.matrix_world @ v.co).z for v in obj.data.vertices)


def select_edges_where(obj, predicate) -> int:
    """Select the edges for which ``predicate(edge)`` is true (edge select mode) —
    the artist's Alt+click on an edge loop, which has no headless operator, so as
    in :func:`select_faces_by_normal` we set the selection flags through the
    edit-mesh bmesh. ``edge`` is a ``BMEdge``. Returns the number selected."""
    import bmesh

    ensure_edit_mode(obj)
    bpy.ops.mesh.select_mode(type="EDGE")
    deselect_all_mesh()
    bm = bmesh.from_edit_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    count = 0
    for e in bm.edges:
        if predicate(e):
            e.select = True
            count += 1
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return count


def select_faces_where(obj, predicate) -> int:
    """Select the faces for which ``predicate(face)`` is true (face select mode)
    — the artist's shift-clicking around a ring, which has no headless operator,
    so like :func:`select_faces_by_normal` the flags are set through the
    edit-mesh bmesh. ``face`` is a ``BMFace``. Returns the number selected."""
    import bmesh

    ensure_edit_mode(obj)
    bpy.ops.mesh.select_mode(type="FACE")
    deselect_all_mesh()
    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.normal_update()  # faces a previous operator just made may carry stale normals
    count = 0
    for f in bm.faces:
        if predicate(f):
            f.select = True
            count += 1
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return count


def poke_selected_faces() -> None:
    """Alt+P Poke: fan each selected n-gon from a new centre vertex (a cap that
    a polar unwrap can hang on, like a tri-fan primitive cap)."""
    bpy.ops.mesh.poke()
