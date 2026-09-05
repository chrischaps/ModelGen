"""Film — the cinematic render pipeline for the Opsroom orbit.

Everything here is a post-pass over an already-built scene: Cycles
configuration, a seamless orbiting camera, a 1970s film grade (AgX + halation +
vignette + lens breathing), material enrichment for photorealism, and a
practical-driven light rig. None of it touches the generators or the glTF
export path — the game gets the clean scene, the film gets the dressed one.

Blender 5.2 notes (probed): the compositor is a node *group* on
``scene.compositing_node_group`` with socket-driven nodes (no Composite node —
output flows through the group interface); Glare's type/threshold/tint are
input sockets; the mix node is ``ShaderNodeMix``.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path

import bpy
from mathutils import Vector

from modelgen.animation import action_fcurves
from modelgen.generators.opsroom_shell import downlight_positions
from modelgen.materials import _principled
from modelgen.scene import ensure_object_mode

FRAME_DIGITS = 4


# --- Cycles -------------------------------------------------------------------


def setup_cycles(*, samples: int = 256, use_gpu: bool = True,
                 motion_blur: bool = True) -> str:
    """Configure Cycles for the interior; returns the device actually used."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    device = "CPU"
    if use_gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        available = {t[0] for t in prefs.get_device_types(bpy.context)}
        for dev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
            if dev_type not in available:
                continue
            prefs.compute_device_type = dev_type
            prefs.refresh_devices()
            gpus = [d for d in prefs.devices if d.type == dev_type]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == dev_type
                scene.cycles.device = "GPU"
                device = dev_type
                break
    if device == "CPU":
        scene.cycles.device = "CPU"

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.01
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_prefilter = "ACCURATE"
    c.denoising_use_gpu = True
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 3.0  # firefly control for the small emissive discs
    c.use_light_tree = True
    scene.render.use_persistent_data = True  # keep BVH/kernels between frames
    scene.render.use_motion_blur = motion_blur
    scene.render.motion_blur_shutter = 0.5  # 180-degree shutter
    return device


# --- The orbit ----------------------------------------------------------------


def orbit_rig(*, center=(0.0, 0.0, 0.0), radius: float = 4.0, height: float = 1.55,
              look_at=(0.0, 0.5, 1.15), lens: float = 32.0, frames: int = 360,
              fstop: float = 2.8, focus_distance: float = 3.2):
    """A camera parented to a pivot Empty that turns one full, constant-speed
    revolution: keys at frame 1 (0) and ``frames``+1 (tau), LINEAR interpolation
    and extrapolation (motion blur samples subframes outside the keyed range).
    Rendering frames 1..``frames`` yields a perfect loop. Returns (camera, pivot).
    """
    ensure_object_mode()
    bpy.ops.object.empty_add(location=center)
    pivot = bpy.context.active_object
    pivot.name = "OrbitPivot"

    location = Vector((0.0, -radius, height))
    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.active_object
    cam.name = "OrbitCamera"
    direction = (Vector(look_at) - location).normalized()
    cam.rotation_euler = (-direction).to_track_quat("Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.clip_start = 0.05
    cam.data.clip_end = 100.0
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = fstop
    cam.data.dof.focus_distance = focus_distance
    cam.parent = pivot  # pivot at identity: world location == parent-local offset

    pivot.rotation_euler = (0.0, 0.0, 0.0)
    pivot.keyframe_insert("rotation_euler", index=2, frame=1)
    pivot.rotation_euler.z = math.tau
    pivot.keyframe_insert("rotation_euler", index=2, frame=frames + 1)
    for fc in action_fcurves(pivot.animation_data.action):
        if fc.data_path == "rotation_euler" and fc.array_index == 2:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.extrapolation = "LINEAR"

    scene = bpy.context.scene
    scene.camera = cam
    scene.frame_start = 1
    scene.frame_end = frames
    return cam, pivot


# --- The grade ----------------------------------------------------------------


def _color_socket(node, name: str, output: bool = False):
    sockets = node.outputs if output else node.inputs
    return next(s for s in sockets if s.name == name and s.bl_idname == "NodeSocketColor")


def film_look(*, look: str = "AgX - Punchy", exposure: float = 0.15,
              vignette: float = 0.35) -> None:
    """AgX color management plus the compositor grade: warm halation on the
    emissives, a whisper of lens distortion/chromatic aberration, a vignette.
    Grain is added at encode time so the rendered frames stay regradeable."""
    scene = bpy.context.scene
    vs = scene.view_settings
    vs.view_transform = "AgX"
    for candidate in (look, "AgX - Base Contrast", "None"):
        try:
            vs.look = candidate
            break
        except TypeError:
            continue
    vs.exposure = exposure

    tree = bpy.data.node_groups.get("FilmGrade")
    if tree is None:
        tree = bpy.data.node_groups.new("FilmGrade", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT",
                                  socket_type="NodeSocketColor")
    else:
        tree.nodes.clear()
    scene.compositing_node_group = tree
    nodes, links = tree.nodes, tree.links

    rl = nodes.new("CompositorNodeRLayers")

    glare = nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Threshold"].default_value = 0.9
    glare.inputs["Strength"].default_value = 0.45
    glare.inputs["Size"].default_value = 0.6
    glare.inputs["Saturation"].default_value = 0.9
    glare.inputs["Tint"].default_value = (1.0, 0.78, 0.58, 1.0)  # halation warmth
    links.new(rl.outputs["Image"], glare.inputs["Image"])

    lens = nodes.new("CompositorNodeLensdist")
    lens.inputs["Distortion"].default_value = 0.012
    lens.inputs["Dispersion"].default_value = 0.010
    lens.inputs["Fit"].default_value = True
    links.new(glare.outputs[0], lens.inputs["Image"])

    mask = nodes.new("CompositorNodeEllipseMask")
    mask.inputs["Position"].default_value = (0.5, 0.5)
    mask.inputs["Size"].default_value = (0.9, 0.82)
    mask.inputs["Value"].default_value = 1.0
    blur = nodes.new("CompositorNodeBlur")
    blur.inputs["Size"].default_value = (350.0, 350.0)
    links.new(mask.outputs[0], blur.inputs["Image"])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = vignette
    links.new(lens.outputs[0], _color_socket(mix, "A"))
    links.new(blur.outputs[0], _color_socket(mix, "B"))

    out = nodes.new("NodeGroupOutput")
    links.new(_color_socket(mix, "Result", output=True), out.inputs[0])


# --- Material enrichment ------------------------------------------------------

_MARKER = "FilmEnrich"


def _enriched(mat) -> bool:
    if mat is None or mat.node_tree.nodes.get(_MARKER):
        return True  # missing or already done — nothing to do either way
    marker = mat.node_tree.nodes.new("NodeFrame")
    marker.name = _MARKER
    marker.label = "film enrichment applied"
    return False


def enrich_for_film() -> None:
    """Idempotent photorealism pass over the shared palette materials: node
    detail the flat game-export colors can't carry. Safe to call once per
    scene build; a marker node keeps repeat calls from stacking nodes."""
    mats = bpy.data.materials

    walnut = mats.get("walnut")
    if not _enriched(walnut):
        nodes, links = walnut.node_tree.nodes, walnut.node_tree.links
        bsdf = _principled(walnut)
        wave = nodes.new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = 6.0     # ~10 cm grain on a 10 m room
        wave.inputs["Distortion"].default_value = 3.0
        wave.inputs["Detail"].default_value = 3.0
        wave.inputs["Detail Scale"].default_value = 1.2
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (0.20, 0.125, 0.068, 1.0)
        ramp.color_ramp.elements[1].position = 0.65
        ramp.color_ramp.elements[1].color = (0.265, 0.165, 0.095, 1.0)
        links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.15
        bump.inputs["Distance"].default_value = 0.005
        links.new(wave.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    carpet = mats.get("carpet")
    if not _enriched(carpet):
        nodes, links = carpet.node_tree.nodes, carpet.node_tree.links
        bsdf = _principled(carpet)
        pile = nodes.new("ShaderNodeTexNoise")
        pile.inputs["Scale"].default_value = 180.0
        pile.inputs["Detail"].default_value = 8.0
        pile.inputs["Roughness"].default_value = 0.7
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.5
        bump.inputs["Distance"].default_value = 0.002
        links.new(pile.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        mottle = nodes.new("ShaderNodeTexNoise")
        mottle.inputs["Scale"].default_value = 6.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (0.065, 0.058, 0.038, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (0.115, 0.105, 0.070, 1.0)
        links.new(mottle.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.95
        bsdf.inputs["Sheen Weight"].default_value = 0.4  # fabric read

    cream = mats.get("cream")
    if not _enriched(cream):
        nodes, links = cream.node_tree.nodes, cream.node_tree.links
        bsdf = _principled(cream)
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 30.0
        rng = nodes.new("ShaderNodeMapRange")
        rng.inputs["To Min"].default_value = 0.35
        rng.inputs["To Max"].default_value = 0.50
        links.new(noise.outputs["Fac"], rng.inputs["Value"])
        links.new(rng.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Coat Weight"].default_value = 0.25  # fiberglass clearcoat
        bsdf.inputs["Coat Roughness"].default_value = 0.15

    metal = mats.get("brushed_metal")
    if not _enriched(metal):
        bsdf = _principled(metal)
        bsdf.inputs["Anisotropic"].default_value = 0.6
        bsdf.inputs["Roughness"].default_value = 0.30

    # Screens: bright enough to glow, dim enough that AgX keeps their color
    # (the big pale projection surfaces clip to paper-white above ~1.0).
    for mat in mats:
        if mat.name.startswith("Screen_") and not _enriched(mat):
            _principled(mat).inputs["Emission Strength"].default_value = 1.0
    pale = mats.get("screen_pale")
    if not _enriched(pale):
        _principled(pale).inputs["Emission Strength"].default_value = 0.5


# --- Light rig ----------------------------------------------------------------


def light_for_film(*, downlight_emission: float = 25.0, spot_energy: float = 28.0,
                   fill_energy: float = 12.0) -> None:
    """Practical-driven interior: the ceiling discs glow hard, a real spot lamp
    under each one carries the actual illumination (Cycles samples lamps far
    better than tiny emitters), two hidden warm fills keep shadows filmic."""
    ensure_object_mode()
    downlight = bpy.data.materials.get("downlight_warm")
    if downlight is not None:
        _principled(downlight).inputs["Emission Strength"].default_value = (
            downlight_emission
        )

    for i, (x, y, z) in enumerate(downlight_positions()):
        bpy.ops.object.light_add(type="SPOT", location=(x, y, z - 0.05))
        spot = bpy.context.active_object
        spot.name = f"FilmSpot{i}"
        spot.data.energy = spot_energy
        spot.data.spot_size = math.radians(50.0)  # tight enough for carpet pools
        spot.data.spot_blend = 0.30
        spot.data.shadow_soft_size = 0.05
        spot.data.color = (1.0, 0.82, 0.58)

    for i, (x, y) in enumerate(((1.6, 0.0), (-1.6, 0.0))):
        bpy.ops.object.light_add(type="AREA", location=(x, y, 2.9))
        fill = bpy.context.active_object
        fill.name = f"FilmFill{i}"
        fill.data.energy = fill_energy
        fill.data.size = 3.5
        fill.data.color = (1.0, 0.9, 0.8)
        fill.visible_camera = False

    scene = bpy.context.scene
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("FilmWorld")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.010, 0.007, 0.005, 1.0)
        bg.inputs[1].default_value = 1.0


# --- Rendering & encode -------------------------------------------------------


def frame_path(out_dir: str | Path, frame: int) -> Path:
    return Path(out_dir) / f"frame_{frame:0{FRAME_DIGITS}d}.png"


def render_frames(out_dir: str | Path, *, start: int, end: int,
                  skip_existing: bool = True) -> dict:
    """Render frames ``start``..``end`` as PNGs, skipping existing non-empty
    files so a crashed run resumes for the cost of one frame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    rendered = skipped = 0
    total_s = 0.0
    for f in range(start, end + 1):
        path = frame_path(out_dir, f)
        if skip_existing and path.exists() and path.stat().st_size > 0:
            skipped += 1
            continue
        t0 = time.perf_counter()
        scene.frame_set(f)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        total_s += dt
        rendered += 1
        print(f"[modelgen] frame {f}/{end} in {dt:.1f}s", flush=True)
    return {
        "rendered": rendered,
        "skipped": skipped,
        "seconds_per_frame": total_s / rendered if rendered else 0.0,
    }


def encode_mp4(frames_dir: str | Path, out_path: str | Path, *, fps: int = 24,
               crf: int = 18, grain: float = 6.0) -> Path:
    """Encode the PNG sequence to H.264 with temporal film grain via ffmpeg."""
    frames_dir, out_path = Path(frames_dir), Path(out_path)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH; install it or encode manually")
    pattern = str(frames_dir / f"frame_%0{FRAME_DIGITS}d.png")
    cmd = [
        ffmpeg, "-y", "-framerate", str(fps), "-i", pattern,
        "-vf", f"noise=alls={grain:g}:allf=t+u",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
        "-pix_fmt", "yuv420p", "-g", "12", "-an", str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path
