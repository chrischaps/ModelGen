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
    n = select_faces_by_normal(obj, axis, **limits)  # axis=None: any wall on the plane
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


def inset_faces(thickness: float, depth: float = 0.0, *, boundary: bool = True) -> None:
    """Inset the selected faces (I in the viewport) — the border stays selected
    around a new inner region, which remains selected for the next step.
    ``boundary=False`` leaves edges on an open border alone (the Boundary
    option, unticked), so a face on the mirror seam stays on it."""
    bpy.ops.mesh.inset(thickness=thickness, depth=depth, use_boundary=boundary)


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


# --- Lofting vocabulary -----------------------------------------------------
# A limb is box-modelled as a stack of rings: extrude the cap, then scale and
# move the new ring until it matches the reference. These verbs say that in one
# breath, and measure the selection the way an artist reads the N-panel.


def selection_bounds(obj):
    """``(lo, hi)`` corners of the box around the selected verts of the mesh
    being edited (a read of the edit mesh; nothing is changed)."""
    import bmesh
    from mathutils import Vector

    bm = bmesh.from_edit_mesh(obj.data)
    cos = [v.co for v in bm.verts if v.select]
    if not cos:
        raise RuntimeError("nothing is selected")
    lo = Vector((min(c.x for c in cos), min(c.y for c in cos), min(c.z for c in cos)))
    hi = Vector((max(c.x for c in cos), max(c.y for c in cos), max(c.z for c in cos)))
    return lo, hi


def selected_verts(obj) -> dict:
    """``{index: position}`` of the selected verts of the mesh being edited (a
    read; positions are copies)."""
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    return {v.index: v.co.copy() for v in bm.verts if v.select}


def selected_faces(obj) -> set[int]:
    """Indices of the selected faces of the mesh being edited (a read)."""
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    return {f.index for f in bm.faces if f.select}


def selection_walls(obj) -> set[int]:
    """Indices of the unselected faces sharing an edge with the selection: the
    walls an extrusion has just raised around its cap (a read)."""
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    walls: set[int] = set()
    for f in bm.faces:
        if f.select:
            continue
        if any(e.select for e in f.edges):
            walls.add(f.index)
    return walls


def selection_walls_by_material(obj) -> dict[int, set[int]]:
    """Like :func:`selection_walls`, grouped by the material index of the
    selected face each wall leans on: ``{material_index: {wall face indices}}``."""
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    groups: dict[int, set[int]] = {}
    for f in bm.faces:
        if f.select:
            continue
        for e in f.edges:
            owner = next((g for g in e.link_faces if g.select), None)
            if owner is not None:
                groups.setdefault(owner.material_index, set()).add(f.index)
                break
    return groups


def fit_selection(obj, *, x=None, y=None, z=None) -> None:
    """Scale and move the selection until its bounding box matches the targets
    — S then G against a reference, with the numbers read off instead of eyed.
    Per axis: ``None`` leaves it alone, a number moves the centre there, and a
    ``(lo, hi)`` pair scales the extent to that interval (``lo == hi`` flattens,
    the artist's ``S Z 0``)."""
    lo, hi = selection_bounds(obj)
    centre = (lo + hi) / 2.0
    factor = [1.0, 1.0, 1.0]
    target = list(centre)
    for i, want in enumerate((x, y, z)):
        if want is None:
            continue
        if isinstance(want, (int, float)):
            target[i] = float(want)
            continue
        a, b = float(want[0]), float(want[1])
        target[i] = (a + b) / 2.0
        extent = hi[i] - lo[i]
        if extent > 1e-9:
            factor[i] = (b - a) / extent
    if any(abs(f - 1.0) > 1e-9 for f in factor):
        bpy.ops.transform.resize(value=tuple(factor), center_override=tuple(centre))
    offset = tuple(t - c for t, c in zip(target, centre))
    if any(abs(o) > 1e-9 for o in offset):
        bpy.ops.transform.translate(value=offset)


def extrude_to(obj, *, x=None, y=None, z=None) -> None:
    """Extrude the selected faces and fit the new cap to the targets (see
    :func:`fit_selection`): one more ring of a limb."""
    bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": (0.0, 0.0, 0.0)})
    fit_selection(obj, x=x, y=y, z=z)


def round_selection(obj, value: float = 1.0, *, center=None) -> None:
    """Round the rim of the selected face region: Select Boundary Loop, To
    Sphere about the region's centre (or ``center``), then back to the faces.
    Only the rim moves, so the cap's inner verts keep the grid tidy."""
    import bmesh
    from mathutils import Vector

    lo, hi = selection_bounds(obj)
    pivot = Vector(center) if center is not None else (lo + hi) / 2.0
    bm = bmesh.from_edit_mesh(obj.data)
    faces = {f.index for f in bm.faces if f.select}
    bpy.ops.mesh.region_to_loop()
    # A rim vert sitting on the pivot (the middle of a half-ring's mirror line)
    # has no direction to be pushed in: leave it out of the To Sphere.
    bm = bmesh.from_edit_mesh(obj.data)
    rim = [v for v in bm.verts if v.select]
    mean = sum((v.co - pivot).length for v in rim) / len(rim)
    keep = {v.index for v in rim if (v.co - pivot).length > 0.25 * mean}
    select_verts_where(obj, lambda v: v.index in keep)
    bpy.ops.transform.tosphere(value=value, center_override=tuple(pivot))
    select_faces_where(obj, lambda f: f.index in faces)


def extrude_along_normals(thickness: float) -> None:
    """Alt+E > Extrude Faces Along Normals: lift the selected region off the
    surface by ``thickness``, leaving a rim around it (a cuff, a hem, a sole)."""
    bpy.ops.mesh.extrude_region_shrink_fatten(TRANSFORM_OT_shrink_fatten={"value": thickness})


def shrink_fatten(thickness: float) -> None:
    """Alt+S: push the selection along its normals without adding geometry."""
    bpy.ops.transform.shrink_fatten(value=thickness)


def select_verts_where(obj, predicate) -> int:
    """Select the verts for which ``predicate(vert)`` is true (vertex select
    mode); the headless stand-in for clicking them, like its face and edge
    siblings. Returns the number selected."""
    import bmesh

    ensure_edit_mode(obj)
    bpy.ops.mesh.select_mode(type="VERT")
    deselect_all_mesh()
    bm = bmesh.from_edit_mesh(obj.data)
    count = 0
    for v in bm.verts:
        if predicate(v):
            v.select = True
            count += 1
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return count


def rank_faces(obj, key, count: int, where=None) -> set[int]:
    """Indices of the ``count`` faces with the largest ``key(face)`` among those
    passing ``where`` (a read of the edit mesh: looking before clicking)."""
    import bmesh

    ensure_edit_mode(obj)
    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    pool = [f for f in bm.faces if where is None or where(f)]
    return {f.index for f in sorted(pool, key=key, reverse=True)[:count]}


def select_faces_ranked(obj, key, count: int, where=None) -> int:
    """Select the ``count`` faces with the largest ``key(face)`` among those
    passing ``where`` — "the two faces furthest out to the side in this band",
    picked the way the eye picks them. Returns the number selected."""
    chosen = rank_faces(obj, key, count, where)
    return select_faces_where(obj, lambda f: f.index in chosen)


def bridge_selected_loops() -> None:
    """Ctrl+E > Bridge Edge Loops between the two selected loops (or open
    strips). Unequal vert counts are stitched with triangles."""
    bpy.ops.mesh.bridge_edge_loops()
    bpy.ops.mesh.select_mode(type="FACE")


def grab(obj, at, offset, radius: float, *, falloff: str = "SMOOTH", connected: bool = True) -> None:
    """Click the vert nearest ``at`` and drag it by ``offset`` with proportional
    editing on (O, then G): the neighbours within ``radius`` follow with a soft
    falloff. This is how a landmark is pulled out of a lofted form — a calf, a
    brow, a chin — without adding a single vert."""
    import bmesh
    from mathutils import Vector

    ensure_edit_mode(obj)
    at = Vector(at)
    bm = bmesh.from_edit_mesh(obj.data)
    nearest = min(bm.verts, key=lambda v: (v.co - at).length_squared).index
    select_verts_where(obj, lambda v: v.index == nearest)
    bpy.ops.transform.translate(
        value=tuple(offset), use_proportional_edit=True, proportional_edit_falloff=falloff,
        proportional_size=radius, use_proportional_connected=connected,
    )
    bpy.ops.mesh.select_mode(type="FACE")


def save_selection(obj, name: str) -> None:
    """Store the current edit-mode selection in the vertex group ``name``
    (adding to it if it exists) — an artist's saved selection, recalled later
    with :func:`select_saved`. Call :func:`forget_selections` before skinning."""
    group = obj.vertex_groups.get(name)
    if group is None:
        bpy.ops.object.vertex_group_add()
        group = obj.vertex_groups.active
        group.name = name
    obj.vertex_groups.active_index = group.index
    bpy.ops.object.vertex_group_assign()


def select_saved(obj, name: str, *, extend: bool = False, mode: str = "VERT") -> None:
    """Select the verts stored under ``name`` by :func:`save_selection`."""
    if bpy.context.view_layer.objects.active is not obj or obj.mode != "EDIT":
        ensure_edit_mode(obj)
    # (not via ensure_edit_mode when extending: its switch to face mode would
    # drop a selected loop that bounds no face)
    bpy.ops.mesh.select_mode(type=mode)
    if not extend:
        deselect_all_mesh()
    obj.vertex_groups.active_index = obj.vertex_groups[name].index
    bpy.ops.object.vertex_group_select()


def forget_selections(obj, prefix: str = "sel.") -> int:
    """Remove every saved-selection vertex group (``prefix``) so only bone
    groups reach the skin. Returns how many were removed."""
    ensure_object_mode()
    select_only(obj)
    names = [g.name for g in obj.vertex_groups if g.name.startswith(prefix)]
    for name in names:
        obj.vertex_groups.active_index = obj.vertex_groups[name].index
        bpy.ops.object.vertex_group_remove()
    return len(names)


def mark_seam(clear: bool = False) -> None:
    """Ctrl+E > Mark Seam on the selected edges."""
    bpy.ops.mesh.mark_seam(clear=clear)


def crease_selection(value: float = 1.0) -> None:
    """Shift+E: crease the selected edges so Subdivision Surface keeps them crisp."""
    bpy.ops.transform.edge_crease(value=value)


def subdivide_edges(obj, predicate, cuts: int = 1) -> int:
    """Select the edges matching ``predicate`` and Subdivide them. Faces with
    two opposite edges cut are split in two; neighbours with one cut edge become
    n-gons (Subdivision Surface turns those back into quads)."""
    n = select_edges_where(obj, predicate)
    if n:
        bpy.ops.mesh.subdivide(number_cuts=cuts)
    bpy.ops.mesh.select_mode(type="FACE")
    return n


def join_objects(objs, name: str | None = None):
    """Ctrl+J: join ``objs`` into the first one and return it."""
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    if name:
        obj.name = name
        obj.data.name = name
    return obj


def duplicate_object(obj, name: str | None = None):
    """Shift+D: a full copy of ``obj`` (its own mesh data, the same modifiers,
    parent and vertex groups). Returns the copy."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.duplicate(linked=False)
    copy = bpy.context.active_object
    if name:
        copy.name = name
        copy.data.name = name
    return copy


def remove_modifier(obj, name: str) -> None:
    """Delete the modifier called ``name`` from ``obj``'s stack (the X on it)."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.modifier_remove(modifier=name)


def modifier_of(obj, kind: str):
    """The first modifier of type ``kind`` on ``obj``, or ``None``."""
    return next((m for m in obj.modifiers if m.type == kind), None)


def triangle_count(obj) -> int:
    """Triangles in ``obj``'s mesh as it stands (modifiers not counted)."""
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)
