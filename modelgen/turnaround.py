"""Turnaround — a model sheet from a character.

Front / side / back (and a three-quarter) orthographic views on one line so the
feet align, a portrait close-up, and any number of poses pulled from the clips
already keyed on the rig, all composited onto one page. This is the surface a
"show me the character" agent skill would call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import bpy

from modelgen import sheet
from modelgen.preview import (
    character_bounds,
    frame_view,
    remove_object,
    render_view,
    rest_state,
    restore_state,
    set_pose,
    setup_studio,
    show_lod,
)
from modelgen.scene import reset_scene

DEFAULT_VIEWS = ("front", "three_quarter", "left", "back")

# Clips the sheet can key on demand when a freshly built rig has none yet.
KNOWN_CLIPS = {
    "WalkCycle": "modelgen.animations.walk_cycle:build_walk_cycle",
    "BreathingIdle": "modelgen.animations.breathing_idle:build_breathing_idle",
    "FlyingLoop": "modelgen.animations.flying_loop:build_flying_loop",
}


def _humanoid_details(source: str) -> dict:
    from modelgen.generators.humanoid import humanoid_details, humanoid_preset

    return humanoid_details(humanoid_preset(source.partition(":")[2] or "default"))


# Close-ups a generator source offers for its own sheet: name -> (view, Bounds).
SOURCE_DETAILS = {"humanoid": _humanoid_details}


def ensure_clip(arm, clip: str) -> bool:
    """Key ``clip`` on ``arm`` if it is a known builder and not yet present."""
    if clip in bpy.data.actions:
        return True
    if clip not in KNOWN_CLIPS:
        return False
    import importlib

    from modelgen.animation import push_down

    mod, func = KNOWN_CLIPS[clip].split(":")
    action = getattr(importlib.import_module(mod), func)(arm)
    push_down(arm, action)
    return True


@dataclass
class TurnaroundResult:
    sheet_png: Path
    json_path: Path
    panels: dict[str, Path] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


# --- Loading ---------------------------------------------------------------


def load_source(source: str | Path, subject: str | None = None):
    """Bring a character into the scene from a ``.blend``, a ``.glb``/``.gltf``, or
    a generator name (``stick_figure``, ``starthing``). Returns the object to
    frame: ``subject`` by name when given (an empty frames its mesh children,
    e.g. the Trike's ``Pilot``), else the armature when there is one, else the
    (largest) mesh."""
    src = str(source)
    path = Path(src)
    if path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path.resolve()))
    elif path.suffix.lower() in (".glb", ".gltf"):
        reset_scene()
        bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    elif src == "stick_figure":
        from modelgen.generators.stick_figure import (
            build_stick_figure,
            stick_figure_joints,
            stick_figure_proportions,
        )
        from modelgen.rigging import rig_humanoid

        reset_scene()
        obj = build_stick_figure()
        return rig_humanoid(obj, stick_figure_joints(stick_figure_proportions()))
    elif src == "humanoid" or src.startswith("humanoid:"):
        from modelgen.generators.humanoid import build_humanoid, humanoid_preset, rig_humanoid_figure

        reset_scene()
        spec = humanoid_preset(src.partition(":")[2] or "default")
        return rig_humanoid_figure(build_humanoid(spec), spec)
    elif src == "starthing":
        from modelgen.characters.starthing import rig_starthing
        from modelgen.generators.starthing import build_starthing

        reset_scene()
        glb = Path(__file__).resolve().parent.parent / "output" / "starthing.glb"
        return rig_starthing(build_starthing(str(glb)))
    elif src == "opsroom_chair":
        from modelgen.generators.opsroom_chair import build_opsroom_chair

        reset_scene()
        return build_opsroom_chair()
    elif src == "opsroom_shell":
        from modelgen.generators.opsroom_shell import build_opsroom_shell

        reset_scene()
        return build_opsroom_shell(include_ceiling=False)
    elif src == "opsroom":
        from modelgen.generators.opsroom import build_opsroom

        reset_scene()
        return build_opsroom(include_ceiling=False)
    elif src.startswith("opsroom_panel:"):
        from modelgen.generators.opsroom_panels import PANEL_BUILDERS

        key = src.split(":", 1)[1]
        if key not in PANEL_BUILDERS:
            raise ValueError(f"unknown panel {key!r}; choose from {sorted(PANEL_BUILDERS)}")
        reset_scene()
        return PANEL_BUILDERS[key]()
    else:
        raise ValueError(f"unknown source {source!r}: give a .blend/.glb path or a generator name")
    if subject:
        if subject not in bpy.context.scene.objects:
            raise ValueError(f"{source} has no object named {subject!r}")
        return bpy.context.scene.objects[subject]
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if arms:
        return arms[0]
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"{source} contains no mesh")
    return max(meshes, key=lambda o: len(o.data.vertices))


def parse_pose(spec: str) -> tuple[str, int]:
    """``"WalkCycle:8"`` -> ``("WalkCycle", 8)``."""
    clip, _, frame = spec.partition(":")
    return clip, int(frame or 1)


# --- The sheet -------------------------------------------------------------


def build_turnaround(
    source: str | Path,
    *,
    views=DEFAULT_VIEWS,
    portrait: bool = True,
    poses=(),
    engine: str = "WORKBENCH",
    resolution: int = 1024,
    out_dir: str | Path,
    stem: str | None = None,
    cell: int | None = None,
    subject: str | None = None,
    details=None,
    lod: int = 0,
) -> TurnaroundResult:
    """Render ``views`` + portrait + ``poses`` (``[(clip, frame)]``) of ``source``
    and composite them into ``out_dir/<stem>_sheet.png`` (plus the individual
    panel PNGs and a ``_sheet.json`` naming every cell).

    ``details`` adds close-ups: ``{name: (view, Bounds)}``, each rendered from
    ``view`` framed on that box — a hand from above, a foot from the side. For a
    generator that knows its own anatomy, ``details=None`` uses what it offers
    (see :data:`SOURCE_DETAILS`); pass ``{}`` for none. Of a source that
    carries levels of detail (meshes named ``..._LOD<n>``) only ``lod`` is
    rendered."""
    out_dir = Path(out_dir)
    subject = load_source(source, subject)
    show_lod(lod)
    if details is None:
        offer = SOURCE_DETAILS.get(str(source).split(":")[0])
        details = offer(str(source)) if offer else {}
    # ("humanoid:hero" names a preset; on Windows a colon in a file name opens an
    # alternate data stream instead, and the panels vanish into it.)
    stem = stem or (Path(str(source)).stem if Path(str(source)).suffix else str(source).replace(":", "_"))
    arm = subject if subject.type == "ARMATURE" else None
    setup_studio(engine=engine)
    res = (resolution, resolution)
    panels: dict[str, Path] = {}
    images = {}
    ground = {}
    skipped = []

    saved = rest_state(arm) if arm else None
    try:
        # Turnaround row: one shared frame so the figures line up.
        bounds = character_bounds(subject)
        scale = max(bounds.size) * 1.1
        foot_fraction = (bounds.center.z + scale / 2 - bounds.lo.z) / scale
        for view in views:
            cam = frame_view(subject, view, bounds=bounds, ortho_scale=scale)
            panels[view] = render_view(cam, out_dir / f"{stem}_{view}.png", resolution=res)
            remove_object(cam)
            if view != "top":
                ground[view] = foot_fraction
        if portrait:
            cam = frame_view(subject, "portrait", margin=0.25)
            panels["portrait"] = render_view(cam, out_dir / f"{stem}_portrait.png", resolution=res)
            remove_object(cam)
        for name, (view, box) in details.items():
            cam = frame_view(subject, view, bounds=box, margin=0.2, distance=3.0, name=f"Cam_{name}")
            panels[name] = render_view(cam, out_dir / f"{stem}_{name}.png", resolution=res)
            remove_object(cam)
        for clip, frame in poses:
            name = f"{clip}_{frame}"
            if arm is None or not ensure_clip(arm, clip):
                print(f"[modelgen] skipping pose {name}: no such clip on {subject.name}")
                skipped.append(name)
                continue
            set_pose(arm, clip, frame)
            cam = frame_view(subject, "three_quarter", margin=0.15)
            panels[name] = render_view(cam, out_dir / f"{stem}_{name}.png", resolution=res)
            remove_object(cam)
            rest_state(arm)
    finally:
        if arm:
            restore_state(arm, saved)

    for name, path in panels.items():
        images[name] = sheet.load_rgba(path)
    rows = [list(views)]
    second = (["portrait"] if portrait else []) + [n for n in panels if n not in views and n != "portrait"]
    if second:
        rows.append(second)
    layout = sheet.layout_rows(rows, cell=cell or resolution // 2, spans={"portrait": 2} if portrait and len(second) > 1 else None)
    page = sheet.compose(images, layout, ground=ground)
    sheet_png = sheet.save_png(page, out_dir / f"{stem}_sheet.png")
    json_path = out_dir / f"{stem}_sheet.json"
    json_path.write_text(json.dumps({
        "source": str(source), "engine": engine, "width": layout.width, "height": layout.height,
        "cells": [c.as_dict() for c in layout.cells],
        "panels": {k: str(v) for k, v in panels.items()}, "skipped": skipped,
    }, indent=2))
    return TurnaroundResult(sheet_png, json_path, panels, skipped)
