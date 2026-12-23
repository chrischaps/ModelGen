"""Ship - from named forms to a file an engine loads, held to a budget.

    prop = ship_still(spec, [lantern(0), lantern(1), lantern(2)], paint_lantern(), out, size=512)
    print(prop.report.summary())

One texture layout is packed from the nearest level and every lighter level is
built onto it. The painted regions bake into one atlas; the ``loose`` ones (glass)
keep a material of their own. Each level takes over at the distance where the
difference is under a pixel, which is measured, not guessed. The file is written,
read back and checked, and a Flint prefab with the collider and lights is put
beside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np

from modelgen.asset import AssetSpec
from modelgen.bake import Atlas, bake_atlas, make_atlas_material
from modelgen.export import export_gltf, save_blend
from modelgen.form import Form, FormError
from modelgen.gamecheck import GameReport, check_asset
from modelgen.gameready import band_lods
from modelgen.scene import ensure_object_mode, select_only

SCREEN_HEIGHT = 1080
FIELD_OF_VIEW = 50.0      # degrees, vertical
PIXELS = 1.0              # how far a lighter level may stray before it may take over


@dataclass
class Shipped:
    spec: AssetSpec
    glb: Path
    report: GameReport
    levels: list = field(default_factory=list)
    atlas: Atlas | None = None
    switches: list[float] = field(default_factory=list)
    prefab: Path | None = None


def stray(near, far, share: float = 0.9) -> float:
    """How far ``far`` strays from ``near`` in metres: the distance that ``share`` of
    the nearer level's vertices are within of the lighter level's surface."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    bm = bmesh.new()
    bm.from_mesh(far.data)
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return float(np.quantile([tree.find_nearest(v.co)[3] for v in near.data.vertices], share))


def switch_distance(error: float) -> float:
    """Where ``error`` metres shrinks to :data:`PIXELS` on a 1080-line screen."""
    return error * SCREEN_HEIGHT / (2.0 * math.tan(math.radians(FIELD_OF_VIEW / 2.0)) * PIXELS)


def ship_still(spec: AssetSpec, forms: list[Form], materials: dict, out: str | Path, *, size: int = 512,
               loose=(), samples: int = 48, occlusion: float = 0.6, prefab: str | None = None,
               blend: bool = True) -> Shipped:
    """Build, bake, export and check a still asset from its levels, nearest first.
    ``materials`` maps region -> painted material; ``prefab`` is the text of a Flint
    prefab to write beside the file."""
    out = Path(out)
    stem = spec.name.lower()
    ensure_object_mode()
    layout = forms[0].pack(size, loose=loose)
    for i, form in enumerate(forms[1:], 1):
        strange = sorted({f.chart for f in form.faces} - set(layout.rects))
        if strange:
            raise FormError(f"level {i} has charts the nearest level does not: {', '.join(strange)}")
    solid = [r for r in forms[0].regions if r not in loose]
    sitter = forms[0].only(solid).build(materials, layout, name=f"{spec.name}_bake")
    atlas = bake_atlas(sitter, out / f"{stem}_textures", spec.name, size=size, samples=samples, occlusion=occlusion)
    select_only(sitter)
    bpy.ops.object.delete()
    dressed = {**materials, **dict.fromkeys(solid, make_atlas_material(spec.name, atlas))}
    levels = [form.build(dressed, layout, name=f"{spec.name}_LOD{i}" if len(forms) > 1 else spec.name)
              for i, form in enumerate(forms)]
    switches: list[float] = []
    for level in levels[1:]:
        switches.append(max(switch_distance(stray(levels[0], level)), (switches[-1] if switches else 0.0) * 1.5))
    if len(levels) > 1:
        band_lods(levels, switches)
    if blend:
        save_blend(out / f"{stem}.blend")
    glb = export_gltf(out / f"{stem}.glb", glb=True, extras=True)
    written = None
    if prefab is not None:
        written = out / f"{stem}.prefab.toml"
        written.write_text(prefab, encoding="utf-8")
    return Shipped(spec, glb, check_asset(glb, spec), levels, atlas, switches, written)
