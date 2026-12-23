"""Game-ready — from a modelling file to something an engine loads.

A finished model in Blender is a half cage under a Mirror and a Subdivision
Surface, a material per region, bound to a rig. A game needs it *resolved*:

1. **Apply the Mirror**, keeping the subdivision live.
2. **Unwrap** along the seams the generator marked. The unwrap follows the
   subdivided surface, so one UV layout serves every level of detail.
3. **Levels of detail** by duplication: the subdivided mesh is ``LOD0``, the
   cage itself ``LOD1`` (an honest quarter of the triangles: it is the model
   the artist actually drew), and Decimate takes it down from there.
4. **Bake** the regions into one atlas (:mod:`modelgen.bake`) and put the one
   material on every level.
5. **Clean the weights**: at most four bones per vertex, summing to one.
6. Tell the engine which level is which: each mesh carries a ``flint_lod``
   custom property that glTF exports as ``extras`` (Flint's ``LodBand``).

Project policy: prefer ``bpy.ops`` (see CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy

from modelgen.bake import Atlas, add_surface_detail, bake_atlas, make_atlas_material, wear_only
from modelgen.rigging import limit_influences
from modelgen.scene import (
    add_modifier,
    apply_modifier,
    duplicate_object,
    ensure_object_mode,
    modifier_of,
    remove_modifier,
    shade_smooth,
    triangle_count,
)
from modelgen.uv import unwrap_seams

# Flint's own rule for a chain with no authored distances (flint-import's
# lod_chain.rs): the first switch at eight radii of the model's box, each later
# one further out by the square root of the triangle ratio, at least 1.5x.
FIRST_SWITCH_RADII = 8.0
MIN_SWITCH_STEP = 1.5


@dataclass
class GameCharacter:
    """What :func:`make_game_ready` hands back."""

    name: str
    armature: object | None
    lods: list = field(default_factory=list)          # mesh objects, LOD 0 first
    atlas: Atlas | None = None
    triangles: list[int] = field(default_factory=list)
    switches: list[float] = field(default_factory=list)  # metres: where LOD i hands over to i + 1

    @property
    def mesh(self):
        return self.lods[0]


def _bounds(objs):
    from mathutils import Vector

    points = [o.matrix_world @ Vector(corner) for o in objs for corner in o.bound_box]
    lo = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    hi = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return lo, hi


def lod_switches(radius: float, triangles: list[int]) -> list[float]:
    """Distances at which each level hands over to the next, by Flint's rule."""
    switches: list[float] = []
    for i in range(len(triangles) - 1):
        if i == 0:
            switches.append(FIRST_SWITCH_RADII * radius)
        else:
            step = max(MIN_SWITCH_STEP, math.sqrt(triangles[i - 1] / max(triangles[i], 1)))
            switches.append(switches[-1] * step)
    return switches


def tag_lods(lods: list) -> tuple[list[int], list[float]]:
    """Write each level's distance band on its mesh as the custom property
    ``flint_lod`` (near / far / the shared reference box). Custom properties
    are not converted by the glTF exporter, so the box is written in glTF's
    axes: Blender (x, y, z) is glTF (x, z, -y). Returns (triangles, switches)."""
    triangles = [triangle_count(o) for o in lods]
    lo, hi = _bounds(lods)
    switches = lod_switches((hi - lo).length / 2.0, triangles)
    band_lods(lods, switches)
    return triangles, switches


def band_lods(lods: list, switches: list[float]) -> None:
    """Give each level its ``flint_lod`` band from the distances they hand over at."""
    lo, hi = _bounds(lods)
    for i, obj in enumerate(lods):
        band = {"ref_min": [lo.x, lo.z, -hi.y], "ref_max": [hi.x, hi.z, -lo.y]}
        if i > 0:
            band["near"] = switches[i - 1]
        if i < len(switches):
            band["far"] = switches[i]
        obj.data["flint_lod"] = band


def make_game_ready(
    obj,
    armature=None,
    *,
    name: str | None = None,
    textures_dir: str | Path | None = None,
    texture_size: int = 1024,
    lods: int = 3,
    decimate: float = 0.5,
    surfaces: dict[str, str] | None = None,
    density=None,
    occlusion: float = 0.65,
    samples: int = 24,
) -> GameCharacter:
    """Resolve ``obj`` (a seamed half cage under Mirror + Subdivision Surface,
    optionally bound to ``armature``) into a :class:`GameCharacter`.

    ``lods`` is how many levels to keep (1-3). ``textures_dir`` is where the
    atlas is written; ``None`` skips the bake and leaves the region materials
    on. ``surfaces`` maps a material *slot suffix* (``"Top"``) to a kind of
    grain from :data:`modelgen.bake.SURFACES`, added before baking.
    ``density`` weights UV islands (see :func:`modelgen.uv.scale_islands`).
    """
    if not 1 <= lods <= 3:
        raise ValueError("lods must be 1, 2 or 3")
    name = name or obj.name
    ensure_object_mode()
    mirror = modifier_of(obj, "MIRROR")
    if mirror is not None:
        apply_modifier(obj, mirror.name)
    unwrap_seams(obj, density=density)

    levels = [obj]
    subsurf = modifier_of(obj, "SUBSURF")
    if subsurf is not None and lods >= 2:
        cage = duplicate_object(obj, f"{name}_LOD1")
        remove_modifier(cage, modifier_of(cage, "SUBSURF").name)
        levels.append(cage)
        if lods >= 3:
            low = duplicate_object(cage, f"{name}_LOD2")
            # Decimate > Collapse, dragged above the Armature so it is the rest
            # shape that is simplified. Weights and UVs ride along.
            dec = add_modifier(low, "DECIMATE", ratio=decimate, use_symmetry=True, symmetry_axis="X")
            bpy.ops.object.modifier_move_to_index(modifier=dec.name, index=0)
            apply_modifier(low, dec.name)
            levels.append(low)
    if subsurf is not None:
        apply_modifier(obj, subsurf.name)
    obj.name = f"{name}_LOD0" if len(levels) > 1 else name
    obj.data.name = obj.name

    atlas = None
    if textures_dir is not None:
        for mat in obj.data.materials:
            kind = (surfaces or {}).get(mat.name.split(".")[-1])
            if kind:
                add_surface_detail(mat, kind)
        # The other levels stand exactly where this one does; out of the
        # render they go, or they shadow it in the occlusion pass.
        for level in levels[1:]:
            level.hide_render = True
        atlas = bake_atlas(obj, textures_dir, name, size=texture_size, occlusion=occlusion, samples=samples)
        for level in levels[1:]:
            level.hide_render = False
        skin = make_atlas_material(name, atlas)
        for level in levels:
            wear_only(level, skin)

    for level in levels:
        shade_smooth(level)
        if armature is not None and level.vertex_groups:
            limit_influences(level)
    triangles, switches = tag_lods(levels) if len(levels) > 1 else ([triangle_count(obj)], [])
    return GameCharacter(name=name, armature=armature, lods=levels, atlas=atlas,
                         triangles=triangles, switches=switches)