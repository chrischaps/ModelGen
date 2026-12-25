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
from dataclasses import dataclass, field, replace
from pathlib import Path

import bpy
import numpy as np

from modelgen.asset import AssetSpec
from modelgen.bake import Atlas, bake_atlas, make_atlas_material
from modelgen.export import export_gltf, export_levels, save_blend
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
    files: list[Path] = field(default_factory=list)          # every level's file, nearest first
    reports: list[GameReport] = field(default_factory=list)
    armature: object | None = None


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


def _paint(spec: AssetSpec, forms: list[Form], materials: dict, out: Path, *, size, loose, samples, occlusion, aside=(), lit=None):
    """One layout, one bake, and what every level then wears."""
    ensure_object_mode()
    layout = forms[0].pack(size, loose=loose)
    for i, form in enumerate(forms[1:], 1):
        strange = sorted({f.chart for f in form.faces} - set(layout.rects))
        if strange:
            raise FormError(f"level {i} has charts the nearest level does not: {', '.join(strange)}")
    solid = [r for r in forms[0].regions if r not in loose]
    # The bake reads the surface as it is; how it is told to shade is for the finished mesh alone.
    sitter = replace(forms[0].only(solid), looks=[]).build(materials, layout, name=f"{spec.name}_bake", aside=aside)
    atlas = bake_atlas(sitter, out / f"{spec.name.lower()}_textures", spec.name, size=size, samples=samples, occlusion=occlusion,
                       lit=[(layout.rects[chart][:4], least) for chart, least in (lit or {}).items()])
    select_only(sitter)
    bpy.ops.object.delete()
    return layout, atlas, {**materials, **dict.fromkeys(solid, make_atlas_material(spec.name, atlas))}


def ship_character(spec: AssetSpec, forms: list[Form], materials: dict, skeleton, clips: dict, out: str | Path, *,
                   size: int = 1024, samples: int = 48, occlusion: float = 0.6, aside=(), lit=None, blend: bool = True) -> Shipped:
    """Build, bake, rig, animate, export and check a skinned asset from its levels.
    ``clips`` maps a name to ``(pose_at(phase), seconds)``, and the bones it keys if that isn't all of them. Parts ``aside`` share their
    twin's paint. ``lit`` maps a chart that moves (a lid) to the least baked light it keeps. Each level is a file of its own (the engine draws every skinned level
    it finds in one) and carries the clips itself."""
    from modelgen.animation import push_down
    from modelgen.skeleton import build_armature, key_clip, show_pose

    out = Path(out)
    stem = spec.name.lower()
    layout, atlas, dressed = _paint(spec, forms, materials, out, size=size, loose=(), samples=samples, occlusion=occlusion, aside=aside, lit=lit)
    levels = [form.build(dressed, layout, name=f"{spec.name}_LOD{i}" if len(forms) > 1 else spec.name) for i, form in enumerate(forms)]
    arm = build_armature(skeleton, f"{spec.name}Rig")
    for level in levels:
        level.parent = arm
        level.modifiers.new("Armature", "ARMATURE").object = arm
    for name, (pose_at, seconds, *only) in clips.items():
        push_down(arm, key_clip(arm, skeleton, name, pose_at, seconds=seconds, bones=only[0] if only else None))
    show_pose(arm, skeleton, {})
    if blend:
        save_blend(out / f"{stem}.blend")
    files = export_levels(out / f"{stem}.glb", levels, animation_mode="ACTIONS", sampled=False)
    reports = [check_asset(f, spec) for f in files]
    switches = [switch_distance(stray(levels[0], level)) for level in levels[1:]]
    return Shipped(spec, files[0], reports[0], levels, atlas, switches, None, files, reports, arm)


def ship_still(spec: AssetSpec, forms: list[Form], materials: dict, out: str | Path, *, size: int = 512,
               loose=(), samples: int = 48, occlusion: float = 0.6, prefab: str | None = None,
               blend: bool = True) -> Shipped:
    """Build, bake, export and check a still asset from its levels, nearest first.
    ``materials`` maps region -> painted material; ``prefab`` is the text of a Flint
    prefab to write beside the file."""
    out = Path(out)
    stem = spec.name.lower()
    layout, atlas, dressed = _paint(spec, forms, materials, out, size=size, loose=loose, samples=samples, occlusion=occlusion)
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
