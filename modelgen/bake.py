"""Baking — many painted regions down to one texture set.

A model is easiest to *make* with a material per region (skin, shirt, boots):
select the faces, assign, done. A game wants the opposite: one material, one
draw call, the regions living in an atlas. Baking is how an artist gets from
the first to the second, and it is also where procedural surface detail (a
cloth weave, strands of hair) stops costing shader time and becomes pixels.

``bake_atlas`` runs Cycles' *Bake* (Render Properties > Bake) over the model's own
UVs — base colour, ambient occlusion, roughness, metallic, normal, and glow where
there is any — and composes what a glTF engine reads. Colour, roughness and
metallic are baked by wiring that input to an Emission shader: the Diffuse pass
is black on metal, and there is no Metallic pass. The outputs:

* **base colour** with the occlusion multiplied in (an engine without an
  ``occlusionTexture`` slot still gets the creases shaded),
* **normal** (tangent space, +Y),
* **metallic-roughness** in glTF's packing: occlusion R, roughness G, metallic B,
* **emission**, only for a model that glows, at a quarter of the size.

Each image is named for its map with no dot in the name. The glTF exporter cuts a
name at its last dot, and Flint keeps textures by name: ``Hero.bake.normal`` and
``Hero.bake.diffuse`` both arrived as ``Hero.bake``, and the hero wore its normal
map as its skin.

Project policy: prefer ``bpy.ops`` (see CLAUDE.md). The bakes are operators;
the composing is pixel arithmetic on the baked images, which no operator does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import math
import bpy
import numpy as np

from modelgen.materials import MaterialSpec, _principled, make_textured_material
from modelgen.scene import ensure_object_mode, select_only

BAKE_NODE = "BakeTarget"


@dataclass(frozen=True)
class Atlas:
    """The texture set of one model, as PNG files."""

    base_color: Path
    normal: Path
    metallic_roughness: Path
    size: int
    emission: Path | None = None
    emission_strength: float = 1.0

    def paths(self) -> tuple[Path, Path, Path]:
        return (self.base_color, self.normal, self.metallic_roughness)


# --- Surface detail --------------------------------------------------------------
#
# What each kind of surface adds on top of its flat colour: (noise scale along
# x, y, z in object space; bump strength; how far the colour wanders). Object
# space, so the grain runs straight across UV seams.

SURFACES: dict[str, tuple[tuple[float, float, float], float, float]] = {
    "skin": ((14.0, 14.0, 14.0), 0.03, 0.07),
    "cloth": ((420.0, 420.0, 420.0), 0.22, 0.10),
    "denim": ((520.0, 520.0, 90.0), 0.25, 0.14),
    "leather": ((160.0, 160.0, 160.0), 0.18, 0.12),
    "hair": ((230.0, 230.0, 9.0), 0.45, 0.30),
}


def add_surface_detail(mat: bpy.types.Material, kind: str) -> None:
    """Give a flat Principled material the grain of ``kind`` (see
    :data:`SURFACES`): a Noise Texture in object space drives a Bump node and
    nudges the base colour. Node graphs have no operators; this is the Shader
    Editor done by hand."""
    if kind not in SURFACES:
        raise KeyError(f"unknown surface {kind!r}; choose from {sorted(SURFACES)}")
    scale, bump_strength, wander = SURFACES[kind]
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    if nodes.get("SurfaceNoise"):
        return
    bsdf = _principled(mat)
    base = tuple(bsdf.inputs["Base Color"].default_value)
    x, y = bsdf.location.x, bsdf.location.y

    coords = nodes.new("ShaderNodeTexCoord")
    coords.location = (x - 1000, y)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (x - 820, y)
    mapping.inputs["Scale"].default_value = scale
    noise = nodes.new("ShaderNodeTexNoise")
    noise.name = "SurfaceNoise"
    noise.location = (x - 640, y)
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 3.0
    links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    # Colour: the base multiplied by a grey that wanders around 1.
    shade = nodes.new("ShaderNodeMapRange")
    shade.location = (x - 460, y + 160)
    shade.inputs["To Min"].default_value = 1.0 - wander
    shade.inputs["To Max"].default_value = 1.0 + wander * 0.6
    mix = nodes.new("ShaderNodeMix")
    mix.location = (x - 280, y + 160)
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[6].default_value = base
    links.new(noise.outputs[0], shade.inputs["Value"])
    links.new(shade.outputs[0], mix.inputs[7])
    links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    bump = nodes.new("ShaderNodeBump")
    bump.location = (x - 280, y - 260)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.002
    links.new(noise.outputs[0], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


# --- Baking ----------------------------------------------------------------------


def _target(name: str, size: int, *, data: bool) -> bpy.types.Image:
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    return bpy.data.images.new(name, size, size, alpha=False, is_data=data)


def _aim(obj, image: bpy.types.Image) -> None:
    """Point every material of ``obj`` at ``image``: an Image Texture node,
    selected and active, is where Bake writes."""
    for mat in obj.data.materials:
        nodes = mat.node_tree.nodes
        node = nodes.get(BAKE_NODE)
        if node is None:
            node = nodes.new("ShaderNodeTexImage")
            node.name = BAKE_NODE
        node.image = image
        for other in nodes:
            other.select = False
        node.select = True
        nodes.active = node


def _pixels(image: bpy.types.Image) -> np.ndarray:
    size = image.size[0]
    flat = np.empty(size * size * 4, dtype=np.float32)
    image.pixels.foreach_get(flat)
    return flat.reshape(size, size, 4)


def _save(image: bpy.types.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    return path


def _to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_display(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def _glow(mat) -> float:
    """How strongly a material emits: 0 for most."""
    bsdf = _principled(mat)
    color = bsdf.inputs["Emission Color"]
    if not color.is_linked and max(color.default_value[:3]) <= 0.0:
        return 0.0
    return float(bsdf.inputs["Emission Strength"].default_value)


class _shown_as_light:
    """While open, every material of ``obj`` shows one Principled input as plain
    light, so an Emit bake writes that input's value and nothing else."""

    def __init__(self, obj, socket: str, only_glowing: bool = False):
        self.materials = [m for m in obj.data.materials if m is not None]
        self.socket, self.only_glowing = socket, only_glowing
        self.undo = []

    def __enter__(self):
        for mat in dict.fromkeys(self.materials):
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            surface = next(n for n in nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]
            source = _principled(mat).inputs[self.socket]
            was = surface.links[0].from_socket
            light = nodes.new("ShaderNodeEmission")
            if self.only_glowing and _glow(mat) <= 0.0:
                light.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            elif source.is_linked:
                links.new(source.links[0].from_socket, light.inputs["Color"])
            else:
                value = source.default_value
                light.inputs["Color"].default_value = tuple(value) if hasattr(value, "__len__") else (value,) * 3 + (1.0,)
            links.new(light.outputs[0], surface)
            self.undo.append((mat, light, was, surface))

    def __exit__(self, *_exc):
        for mat, light, was, surface in self.undo:
            mat.node_tree.links.new(was, surface)
            mat.node_tree.nodes.remove(light)


def bake_atlas(obj, out_dir: str | Path, name: str | None = None, *, size: int = 1024, samples: int = 24,
               occlusion: float = 0.65, margin: int = 8, lit=()) -> Atlas:
    """Bake ``obj``'s materials into one texture set over its UVs and write the
    PNGs into ``out_dir`` as ``<name>_basecolor/_normal/_orm.png``, plus
    ``_emission.png`` when a material glows.
    ``occlusion`` is how strongly ambient occlusion darkens the base colour
    (0 leaves it out); ``margin`` is the bleed past each island in pixels.
    ``lit`` lifts it where something moves: ``((x, y, w, h), least)`` in 0..1, the least light
    that rectangle may keep. A crease that opens must not bring its shadow with it.
    The materials themselves are left as they were."""
    if not obj.data.uv_layers:
        raise ValueError(f"{obj.name} has no UVs to bake into")
    if size < 16 or size & (size - 1):
        raise ValueError("size must be a power of two")
    out_dir = Path(out_dir).resolve()
    name = name or obj.name
    ensure_object_mode()
    select_only(obj)
    scene = bpy.context.scene
    was = (scene.render.engine, scene.cycles.device, scene.cycles.samples)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"     # headless: no GPU context to count on
    scene.cycles.samples = samples

    def bake(kind: str, label: str, *, data: bool, px: int = size, **options) -> bpy.types.Image:
        image = _target(f"{name}_{label}", px, data=data)
        _aim(obj, image)
        bpy.ops.object.bake(type=kind, margin=max(margin * px // size, 2), use_clear=True, target="IMAGE_TEXTURES",
                            **options)
        return image

    def value(socket: str, label: str, *, data: bool, px: int = size, only_glowing: bool = False) -> bpy.types.Image:
        with _shown_as_light(obj, socket, only_glowing):
            return bake("EMIT", label, data=data, px=px)

    glow = max((_glow(m) for m in obj.data.materials), default=0.0)
    light = None
    try:
        shadow = bake("AO", "occlusion", data=True)
        normal = bake("NORMAL", "normal", data=True, normal_space="TANGENT")
        scene.cycles.samples = min(samples, 8)   # flat values: only the edges need smoothing
        color = value("Base Color", "basecolor", data=False)
        rough = value("Roughness", "orm", data=True)
        metal = value("Metallic", "metallic", data=True)
        if glow > 0.0:
            light = value("Emission Color", "emission", data=False, px=max(size // 4, 16), only_glowing=True)
    finally:
        scene.render.engine, scene.cycles.device, scene.cycles.samples = was
        for mat in obj.data.materials:
            node = mat.node_tree.nodes.get(BAKE_NODE)
            if node is not None:
                mat.node_tree.nodes.remove(node)

    # Compose. A byte image holds display (sRGB) values, so the occlusion is
    # multiplied in linear light and the result encoded again.
    ao = _pixels(shadow)[..., :1]
    for (x, y, w, h), least in lit:
        part = np.s_[int(y * size):math.ceil((y + h) * size), int(x * size):math.ceil((x + w) * size)]
        ao[part] = least + (1.0 - least) * ao[part]
    base = _pixels(color)
    base[..., :3] = _to_display(_to_linear(base[..., :3]) * (1.0 - occlusion + occlusion * ao))
    base[..., 3] = 1.0
    color.pixels.foreach_set(base.ravel())
    orm = np.ones((size, size, 4), dtype=np.float32)
    orm[..., 0] = ao[..., 0]
    orm[..., 1] = _pixels(rough)[..., 0]
    orm[..., 2] = _pixels(metal)[..., 0]
    rough.pixels.foreach_set(orm.ravel())

    atlas = Atlas(
        base_color=_save(color, out_dir / f"{name}_basecolor.png"),
        normal=_save(normal, out_dir / f"{name}_normal.png"),
        metallic_roughness=_save(rough, out_dir / f"{name}_orm.png"),
        size=size,
        emission=_save(light, out_dir / f"{name}_emission.png") if light is not None else None,
        emission_strength=glow or 1.0,
    )
    bpy.data.images.remove(shadow)
    bpy.data.images.remove(metal)
    return atlas


def make_atlas_material(name: str, atlas: Atlas) -> bpy.types.Material:
    """The one material a baked model wears: all three maps, factors at 1."""
    spec = MaterialSpec((0.6, 0.6, 0.6, 1.0), roughness=1.0, metallic=1.0, double_sided=False)
    mat = make_textured_material(name, spec, atlas.base_color, atlas.normal, atlas.metallic_roughness,
                                 emission=atlas.emission, emission_strength=atlas.emission_strength)
    mat.metallic = 0.0   # viewport stand-in only
    return mat


def wear_only(obj, mat: bpy.types.Material) -> None:
    """Replace every material slot of ``obj`` with the single ``mat``."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.material_slot_remove_all()
    bpy.ops.object.material_slot_add()
    obj.material_slots[0].material = mat