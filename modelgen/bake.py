"""Baking — many painted regions down to one texture set.

A model is easiest to *make* with a material per region (skin, shirt, boots):
select the faces, assign, done. A game wants the opposite: one material, one
draw call, the regions living in an atlas. Baking is how an artist gets from
the first to the second, and it is also where procedural surface detail (a
cloth weave, strands of hair) stops costing shader time and becomes pixels.

``bake_atlas`` runs Cycles' *Bake* (Render Properties > Bake) four times over
the model's own UVs — diffuse colour, ambient occlusion, roughness, normal —
and composes what a glTF engine reads:

* **base colour** with the occlusion multiplied in (an engine without an
  ``occlusionTexture`` slot still gets the creases shaded),
* **normal** (tangent space, +Y),
* **metallic-roughness** in glTF's packing: occlusion R, roughness G, metallic B.

Project policy: prefer ``bpy.ops`` (see CLAUDE.md). The bakes are operators;
the composing is pixel arithmetic on the baked images, which no operator does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


def bake_atlas(obj, out_dir: str | Path, name: str | None = None, *, size: int = 1024, samples: int = 24,
               occlusion: float = 0.65, margin: int = 8) -> Atlas:
    """Bake ``obj``'s materials into one texture set over its UVs and write the
    three PNGs into ``out_dir`` as ``<name>_basecolor/_normal/_orm.png``.
    ``occlusion`` is how strongly ambient occlusion darkens the base colour
    (0 leaves it out); ``margin`` is the bleed past each island in pixels.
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

    def bake(kind: str, *, data: bool, **options) -> bpy.types.Image:
        image = _target(f"{name}.bake.{kind.lower()}", size, data=data)
        _aim(obj, image)
        bpy.ops.object.bake(type=kind, margin=margin, use_clear=True, target="IMAGE_TEXTURES", **options)
        return image

    try:
        color = bake("DIFFUSE", data=False, pass_filter={"COLOR"})
        shadow = bake("AO", data=True)
        rough = bake("ROUGHNESS", data=True)
        normal = bake("NORMAL", data=True, normal_space="TANGENT")
    finally:
        scene.render.engine, scene.cycles.device, scene.cycles.samples = was
        for mat in obj.data.materials:
            node = mat.node_tree.nodes.get(BAKE_NODE)
            if node is not None:
                mat.node_tree.nodes.remove(node)

    # Compose. A byte image holds display (sRGB) values, so the occlusion is
    # multiplied in linear light and the result encoded again.
    ao = _pixels(shadow)[..., :1]
    base = _pixels(color)
    base[..., :3] = _to_display(_to_linear(base[..., :3]) * (1.0 - occlusion + occlusion * ao))
    base[..., 3] = 1.0
    color.pixels.foreach_set(base.ravel())
    orm = np.ones((size, size, 4), dtype=np.float32)
    orm[..., 0] = ao[..., 0]
    orm[..., 1] = _pixels(rough)[..., 0]
    orm[..., 2] = 0.0   # Cycles has no metallic pass; these figures are not metal
    rough.pixels.foreach_set(orm.ravel())

    atlas = Atlas(
        base_color=_save(color, out_dir / f"{name}_basecolor.png"),
        normal=_save(normal, out_dir / f"{name}_normal.png"),
        metallic_roughness=_save(rough, out_dir / f"{name}_orm.png"),
        size=size,
    )
    bpy.data.images.remove(shadow)
    return atlas


def make_atlas_material(name: str, atlas: Atlas) -> bpy.types.Material:
    """The one material a baked model wears: all three maps, factors at 1."""
    spec = MaterialSpec((0.6, 0.6, 0.6, 1.0), roughness=1.0, metallic=1.0, double_sided=False)
    mat = make_textured_material(name, spec, atlas.base_color, atlas.normal, atlas.metallic_roughness)
    mat.metallic = 0.0   # viewport stand-in only
    return mat


def wear_only(obj, mat: bpy.types.Material) -> None:
    """Replace every material slot of ``obj`` with the single ``mat``."""
    ensure_object_mode()
    select_only(obj)
    bpy.ops.object.material_slot_remove_all()
    bpy.ops.object.material_slot_add()
    obj.material_slots[0].material = mat
