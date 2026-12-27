"""Preview — cameras, a studio light and single-view renders.

An artist checking a model drops an orthographic camera in front of it, frames it,
and hits F12. These helpers do exactly that headlessly: :func:`frame_view` adds a
camera looking at the character from a named direction, :func:`setup_studio` picks
the look, :func:`render_view` writes the PNG. Posing for a render reuses the
clips already keyed on the rig (:func:`set_pose` / :func:`rest_state`).

The figure convention everywhere in ModelGen is *+Z up, facing +Y, right side on
+X*, so the front camera sits at +Y looking back along -Y.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Vector

from modelgen.animation import go_to_frame, rest_pose
from modelgen.scene import ensure_object_mode, select_only

# Camera directions (unit vectors from the character towards the camera). The
# character faces +Y with its right side on +X, so the front camera sits at +Y.
VIEWS: dict[str, tuple[float, float, float]] = {
    "front": (0.0, 1.0, 0.0),
    "back": (0.0, -1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),  # the character's left side (its -X) faces the camera
    "right": (1.0, 0.0, 0.0),
    "three_quarter": (-0.7071, 0.7071, 0.0),
    "three_quarter_right": (0.6, 0.75, 0.28),   # from the modelled (+X) side, a little above
    "top": (0.0, 0.0, 1.0),
    "portrait": (0.0, 1.0, 0.0),
}


@dataclass(frozen=True)
class Bounds:
    lo: Vector
    hi: Vector

    @property
    def center(self) -> Vector:
        return (self.lo + self.hi) / 2

    @property
    def size(self) -> Vector:
        return self.hi - self.lo

    @property
    def height(self) -> float:
        return self.size.z


def mesh_objects(obj) -> list:
    """The meshes that make up a character: ``obj`` itself, or — for an armature —
    every mesh parented to it."""
    if obj.type == "MESH":
        return [obj]
    return [c for c in obj.children_recursive if c.type == "MESH"]


def character_bounds(obj) -> Bounds:
    """World-space bounds of the *evaluated* character (modifiers and the current
    pose included), so a prone flyer frames as wide, not tall."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo = Vector((float("inf"),) * 3)
    hi = -lo
    for mesh_obj in mesh_objects(obj):
        ev = mesh_obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        for v in mesh.vertices:
            p = ev.matrix_world @ v.co
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
        ev.to_mesh_clear()
    if lo.x == float("inf"):
        raise ValueError(f"{obj.name} has no mesh to frame")
    return Bounds(lo, hi)


def union_bounds(*bounds: Bounds) -> Bounds:
    """The smallest box containing every given :class:`Bounds` — for framing two
    subjects side by side (e.g. a build next to its reference)."""
    if not bounds:
        raise ValueError("union_bounds needs at least one Bounds")
    lo = Vector(map(min, *(b.lo for b in bounds))) if len(bounds) > 1 else bounds[0].lo
    hi = Vector(map(max, *(b.hi for b in bounds))) if len(bounds) > 1 else bounds[0].hi
    return Bounds(lo, hi)


def head_bounds(obj, bounds: Bounds | None = None) -> Bounds:
    """A box around the head for the portrait: from the head bone's base up to the
    top of the character when a rig is present, else the top fifth of the figure."""
    bounds = bounds or character_bounds(obj)
    arm = obj if obj.type == "ARMATURE" else obj.find_armature()
    if arm is not None and "head" in arm.pose.bones:
        pb = arm.pose.bones["head"]
        base = arm.matrix_world @ pb.head
        tip = arm.matrix_world @ pb.tail
        length = max((tip - base).length, 1e-3)
        lo = Vector((base.x - length, base.y - length, base.z - 0.15 * length))
        hi = Vector((base.x + length, base.y + length, max(bounds.hi.z, tip.z)))
        return Bounds(lo, hi)
    # No rig: the box around whatever stands in the top seventh of the figure (a
    # T-pose's arms are below it, so this is the head, not the arm span).
    floor = bounds.hi.z - 0.15 * bounds.height
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo = Vector((float("inf"),) * 3)
    hi = -lo
    for mesh_obj in mesh_objects(obj):
        ev = mesh_obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        for v in mesh.vertices:
            p = ev.matrix_world @ v.co
            if p.z >= floor:
                lo = Vector(map(min, lo, p))
                hi = Vector(map(max, hi, p))
        ev.to_mesh_clear()
    return Bounds(lo, hi)


def frame_view(
    obj,
    view: str,
    *,
    margin: float = 0.1,
    bounds: Bounds | None = None,
    ortho_scale: float | None = None,
    distance: float | None = None,
    name: str | None = None,
):
    """Add an orthographic camera looking at ``obj`` from ``view`` (a key of
    :data:`VIEWS`) and framing its bounds. Sharing ``ortho_scale`` (and the same
    bounds centre) between calls keeps the feet on one line across a turnaround.
    Returns the camera object."""
    if view not in VIEWS:
        raise KeyError(f"unknown view {view!r}; choose from {sorted(VIEWS)}")
    if bounds is None:
        bounds = head_bounds(obj) if view == "portrait" else character_bounds(obj)
    direction = Vector(VIEWS[view])
    if ortho_scale is None:
        ortho_scale = max(bounds.size) * (1.0 + margin)
    d = distance if distance is not None else max(bounds.size) * 3.0 + 1.0
    location = bounds.center + direction * d
    rotation = direction.to_track_quat("Z", "Y").to_euler()  # camera looks down its -Z
    ensure_object_mode()
    bpy.ops.object.camera_add(location=location, rotation=rotation)
    cam = bpy.context.active_object
    cam.name = name or f"Cam_{view}"
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = ortho_scale
    cam.data.clip_start = 0.01
    cam.data.clip_end = d * 4
    return cam


def interior_view(location, look_at, *, lens: float = 24.0, name: str = "Cam_interior"):
    """A perspective camera standing inside a scene — for rooms, where the
    orthographic turnaround cameras can only see the outside walls."""
    direction = (Vector(look_at) - Vector(location)).normalized()
    ensure_object_mode()
    bpy.ops.object.camera_add(location=Vector(location))
    cam = bpy.context.active_object
    cam.name = name
    cam.data.type = "PERSP"
    cam.data.lens = lens
    cam.data.clip_start = 0.05
    cam.data.clip_end = 100.0
    cam.rotation_euler = (-direction).to_track_quat("Z", "Y").to_euler()
    return cam


def setup_studio(*, engine: str = "WORKBENCH", transparent: bool = True) -> None:
    """The look: Workbench studio lighting with outlines and cavity (fast, exact,
    no GPU context needed), or EEVEE with a sun + fill for a softer sheet."""
    scene = bpy.context.scene
    engine = engine.upper()
    if engine in ("WORKBENCH", "BLENDER_WORKBENCH"):
        scene.render.engine = "BLENDER_WORKBENCH"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "TEXTURE" if bpy.data.images else "MATERIAL"
        shading.show_object_outline = True
        shading.show_cavity = True
        shading.show_specular_highlight = True
        scene.display.render_aa = "8"
    elif engine in ("EEVEE", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:  # 4.2–4.5 call it EEVEE Next; 5.x is back to plain EEVEE
            scene.render.engine = "BLENDER_EEVEE"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        ensure_object_mode()
        bpy.ops.object.light_add(type="SUN", location=(3, -4, 6), rotation=(0.7, 0.3, 0.6))
        bpy.context.active_object.data.energy = 3.0
        bpy.ops.object.light_add(type="AREA", location=(-3, -3, 3))
        fill = bpy.context.active_object
        fill.data.energy = 200.0
        fill.data.size = 4.0
        fill.rotation_euler = (0.9, 0.0, -0.8)
        world = scene.world or bpy.data.worlds.new("Studio")
        scene.world = world
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.6, 0.6, 0.6, 1.0)
    else:
        raise ValueError(f"unknown engine {engine!r}")
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"


@dataclass(frozen=True)
class Shot:
    """One picture of a sheet: look at ``target`` from ``direction`` with ``span`` metres
    of the scene from top to bottom."""

    target: tuple[float, float, float]
    direction: tuple[float, float, float]
    span: float


def contact_sheet(shots, path: str | Path, *, cell=(520, 640), columns: int = 3, before=None) -> Path:
    """Render every :class:`Shot` into one PNG, left to right and top to bottom.
    ``before(k)`` runs ahead of shot k: set a pose, hide a level."""
    import tempfile

    import numpy as np

    path = Path(path).resolve()
    ensure_object_mode()
    data = bpy.data.cameras.new("Cam_sheet")
    cam = bpy.data.objects.new("Cam_sheet", data)
    bpy.context.scene.collection.objects.link(cam)
    data.type, data.sensor_fit = "ORTHO", "VERTICAL"
    data.clip_start = 0.01
    w, h = cell
    rows = -(-len(shots) // columns)
    sheet = np.zeros((rows * h, columns * w, 4), np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        for k, shot in enumerate(shots):
            if before is not None:
                before(k)
            direction = Vector(shot.direction).normalized()
            data.ortho_scale = shot.span
            stand = max(10.0, shot.span * 2)               # clear of the subject: a ship is thirty metres of it
            data.clip_end = stand * 2 + 40.0
            cam.location = Vector(shot.target) + direction * stand
            cam.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
            image = bpy.data.images.load(str(render_view(cam, Path(tmp) / f"{k}.png", resolution=cell)))
            row, col = divmod(k, columns)
            top = (rows - 1 - row) * h
            sheet[top : top + h, col * w : (col + 1) * w] = np.array(image.pixels[:], np.float32).reshape(h, w, 4)
            bpy.data.images.remove(image)
    out = bpy.data.images.new("sheet", columns * w, rows * h, alpha=True)
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw, out.file_format = str(path), "PNG"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save()
    bpy.data.images.remove(out)
    bpy.data.objects.remove(cam)
    return path


def render_view(camera, path: str | Path, *, resolution=(1024, 1024)) -> Path:
    """F12 through ``camera`` into ``path`` (PNG)."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return path


def show_lod(level: int = 0) -> int:
    """Leave only one level of detail in the render: of the scene's meshes named
    ``..._LOD<n>``, hide all but ``level``. A file that carries its whole LOD
    chain has the levels standing in the same place; rendered together they
    z-fight. Returns how many levels the scene has (0: nothing to choose)."""
    import re

    levels: dict[int, list] = {}
    for obj in bpy.context.scene.objects:
        match = re.search(r"_LOD(\d+)$", obj.name) if obj.type == "MESH" else None
        if match:
            levels.setdefault(int(match.group(1)), []).append(obj)
    if levels and level not in levels:
        raise ValueError(f"no LOD {level}; the scene has {sorted(levels)}")
    for n, objs in levels.items():
        for obj in objs:
            obj.hide_render = n != level
    return len(levels)


def remove_object(obj) -> None:
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.delete()


# --- Posing from existing clips -------------------------------------------


def _track_for(arm, clip: str):
    ad = arm.animation_data
    if not ad:
        return None
    for track in ad.nla_tracks:
        for strip in track.strips:
            if strip.action and strip.action.name == clip:
                return track
    return None


def rest_state(arm) -> dict:
    """Silence every clip so the rig shows its rest pose. Returns what to hand
    back to :func:`restore_state`."""
    ad = arm.animation_data
    saved = {"action": None, "mutes": {}, "frame": bpy.context.scene.frame_current}
    if ad:
        saved["action"] = ad.action
        for track in ad.nla_tracks:
            saved["mutes"][track.name] = track.mute
            track.mute = True
        ad.action = None
    rest_pose(arm)
    ensure_object_mode()
    return saved


def restore_state(arm, saved: dict) -> None:
    ad = arm.animation_data
    if ad:
        for track in ad.nla_tracks:
            if track.name in saved["mutes"]:
                track.mute = saved["mutes"][track.name]
        _assign_action(ad, saved["action"])
    go_to_frame(saved["frame"])


def _assign_action(ad, action) -> None:
    ad.action = action
    slots = getattr(action, "slots", None) if action else None
    if slots and hasattr(ad, "action_slot"):
        ad.action_slot = slots[0]


def set_pose(arm, clip: str, frame: int) -> None:
    """Show ``arm`` at ``frame`` of ``clip``: un-mute that clip's NLA track (or make
    the action active when it was never pushed down) and scrub there. Call
    :func:`rest_state` first and :func:`restore_state` afterwards."""
    if clip not in bpy.data.actions:
        raise KeyError(f"no action {clip!r}; have {sorted(a.name for a in bpy.data.actions)}")
    ad = arm.animation_data_create()
    track = _track_for(arm, clip)
    if track is not None:
        track.mute = False
        _assign_action(ad, None)
    else:
        _assign_action(ad, bpy.data.actions[clip])
    go_to_frame(frame)
    bpy.context.view_layer.update()


def available_clips(arm) -> list[str]:
    """Clip names usable with :func:`set_pose` on ``arm``."""
    names = []
    ad = arm.animation_data
    if ad:
        if ad.action:
            names.append(ad.action.name)
        for track in ad.nla_tracks:
            names += [s.action.name for s in track.strips if s.action]
    return list(dict.fromkeys(names))
