"""UV helpers for lathed parts — tyres, rims, anything with an axle.

A *profile unwrap* is the artist's "Cylinder Projection, align to object" with V
straightened along the part's cross-section: U is the angle around the axle (so
a texture tiles around, seam at the bottom), V is arc length along the profile
polyline from its start on one side, mirrored about V = 0.5 for the other side.
The painters in :mod:`modelgen.textures` walk the same polyline with
:func:`sample_profile`, so a texture and the mesh it dresses agree by
construction — bands of the image land on the faces they were painted for.

Written per loop through the mesh data rather than via ``bpy.ops.uv.*``: the
cylinder-projection operator needs a 3D-view region to project through, and
``unwrap`` gives no control over orientation or scale; headless there is no
view to hand it.
"""

from __future__ import annotations

import math

import numpy as np

Point = tuple[float, float]  # (distance along the axle |x|, radius from the axle)


def profile_lengths(points: list[Point], weights=None) -> np.ndarray:
    """Cumulative arc length at each vertex of the profile polyline (``[0]`` first).
    ``weights`` (one per segment) scale each segment's share of the texture — give
    a hidden stretch like a rim barrel 0.2 and the visible parts get its rows."""
    pts = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if weights is not None:
        seg = seg * np.asarray(weights, dtype=np.float64)
    return np.concatenate([[0.0], np.cumsum(seg)])


def project_profile(points: list[Point], ax: float, r: float, weights=None) -> float:
    """(Weighted) arc length along the polyline of the point on it nearest to ``(ax, r)``."""
    pts = np.asarray(points, dtype=np.float64)
    cum = profile_lengths(points, weights)
    q = np.array([ax, r])
    best, best_d = 0.0, float("inf")
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        ab2 = float(ab @ ab)
        t = 0.0 if ab2 < 1e-18 else float(np.clip((q - a) @ ab / ab2, 0.0, 1.0))
        d = float(np.linalg.norm(a + t * ab - q))
        if d < best_d - 1e-12:
            best_d, best = d, float(cum[i] + t * (cum[i + 1] - cum[i]))
    return best


def sample_profile(points: list[Point], p: np.ndarray, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """``(ax, r)`` on the polyline at (weighted) arc length ``p`` (vectorised; clamps at the ends)."""
    pts = np.asarray(points, dtype=np.float64)
    cum = profile_lengths(points, weights)
    return np.interp(p, cum, pts[:, 0]), np.interp(p, cum, pts[:, 1])


def unwrap_profile(obj, points: list[Point], *, weights=None, axis: int = 0) -> None:
    """Profile-unwrap ``obj`` (axle along object axis ``axis``, 0 = X) onto its
    ``UVMap`` layer: U = angle around the axle measured from straight down (the
    ground contact / bottom is the seam), V = 0.5 ± arc length along ``points``
    normalised by the polyline's total length, the sign being the side of the
    axle midplane the vertex lies on. ``points`` starts *on the midplane* (the
    tread or barrel centre, ``ax = 0``) and runs out over the profile to a cap
    centre, so a face that spans the midplane — a tread or barrel quad — maps
    across the middle of the image and the two cap centres land at V = 0 and 1.
    ``weights`` (per segment) trade texture rows between parts of the profile;
    see :func:`profile_lengths`.

    Primitives already carry a default "UVMap" (planar caps, a strip for the
    side): that layer is overwritten in place rather than a second one added,
    because renderers and the glTF exporter read the *active render* layer.
    """
    mesh = obj.data
    uv = mesh.uv_layers[0] if mesh.uv_layers else mesh.uv_layers.new(name="UVMap")
    uv.name = "UVMap"
    uv.active = True
    uv.active_render = True
    p_max = float(profile_lengths(points, weights)[-1])
    two_pi = 2.0 * math.pi
    j, k = [(1, 2), (2, 0), (0, 1)][axis]  # the two cross-axle coordinates, angle from -k
    for poly in mesh.polygons:
        angles = []
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            r = math.hypot(co[j], co[k])
            angles.append(math.atan2(co[j], -co[k]) % two_pi if r > 1e-6 else None)
        known = [a for a in angles if a is not None]
        # A face straddling the seam: unwrap it onto the far side of U = 1.
        if known and max(known) - min(known) > math.pi:
            known = [a + two_pi if a < math.pi else a for a in known]
            angles = [None if a is None else (a + two_pi if a < math.pi else a) for a in angles]
        mean = sum(known) / len(known) if known else 0.0
        for li, a in zip(poly.loop_indices, angles):
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            r = math.hypot(co[j], co[k])
            p = project_profile(points, abs(co[axis]), r, weights)
            side = 1.0 if co[axis] >= 0.0 else -1.0
            u = (a if a is not None else mean) / two_pi
            uv.data[li].uv = (u, 0.5 + side * p / (2.0 * p_max))


# --- Unwrapping along seams ---------------------------------------------------


def uv_islands(bm) -> list[list]:
    """The faces of ``bm`` grouped into UV islands: faces that share an edge
    *and* that edge's UVs."""
    uv = bm.loops.layers.uv.active
    seen: set[int] = set()
    islands: list[list] = []
    for start in bm.faces:
        if start.index in seen:
            continue
        seen.add(start.index)
        stack, island = [start], []
        while stack:
            face = stack.pop()
            island.append(face)
            for loop in face.loops:
                a0, a1 = loop[uv].uv, loop.link_loop_next[uv].uv
                for other in loop.link_loops:
                    if other.face.index in seen:
                        continue
                    b0, b1 = other.link_loop_next[uv].uv, other[uv].uv
                    if (a0 - b0).length < 1e-6 and (a1 - b1).length < 1e-6:
                        seen.add(other.face.index)
                        stack.append(other.face)
        islands.append(island)
    return islands


def scale_islands(obj, density) -> None:
    """Texel density by hand: grow or shrink each UV island by
    ``density(faces)`` (1.0 leaves it), so a face gets more of the texture than
    a trouser leg. Call in Edit mode before packing. The UV editor's Scale
    needs an Image Editor region, which a headless Blender has none of, so the
    loops are written directly; scaling a whole island about the origin moves
    it but keeps it whole, and Pack Islands lays everything out afterwards."""
    import bmesh

    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    uv = bm.loops.layers.uv.active
    for island in uv_islands(bm):
        factor = float(density(island))
        if abs(factor - 1.0) < 1e-9:
            continue
        for face in island:
            for loop in face.loops:
                loop[uv].uv *= factor
    bmesh.update_edit_mesh(obj.data)


def unwrap_seams(obj, *, margin: float = 0.008, method: str = "MINIMUM_STRETCH", rotate: bool = True,
                 density=None) -> None:
    """The artist's unwrap of an organic model whose seams are already marked:
    select everything, ``U`` > Unwrap, UV > Average Islands Scale (one texel
    density everywhere), UV > Pack Islands. With a Subdivision Surface modifier
    on the stack the unwrap follows the *subdivided* surface, so the cage and
    its subdivided copy can share one texture. ``density`` (see
    :func:`scale_islands`) weights islands before they are packed."""
    import bpy

    from modelgen.scene import ensure_edit_mode, ensure_object_mode

    ensure_edit_mode(obj)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method=method, margin=margin, use_subsurf_data=True, correct_aspect=True)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    if density is not None:
        scale_islands(obj, density)
    bpy.ops.uv.pack_islands(margin=margin, rotate=rotate)
    ensure_object_mode()
    # Renderers and glTF read the layer flagged active_render; there is one.
    obj.data.uv_layers[0].active_render = True
