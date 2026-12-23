"""Materials — the Opsroom palette and the repo's founding material helpers.

Every color in the scene comes from one named palette so the whole room reads as
one object. Materials are idempotent by name: joined meshes and linked duplicates
share a single datablock per key, and the glTF export carries Principled base
color / metallic / roughness / emission natively.

Workbench previews read the viewport-display trio (``diffuse_color`` etc.), not
the node tree, so :func:`make_material` sets both.

Screen materials (``Screen_<key>``) are the swap point for the game engine:
each is an image-texture-driven emissive surface whose static PNG a runtime can
replace with a render target.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import bpy


@dataclass(frozen=True)
class MaterialSpec:
    color: tuple[float, float, float, float]
    roughness: float = 0.6
    metallic: float = 0.0
    emission: float = 0.0  # emission strength; the emission color is ``color``
    alpha: float = 1.0     # < 1 exports as glTF alphaMode BLEND
    double_sided: bool = True  # False turns on backface culling (glTF doubleSided false)


PALETTE: dict[str, MaterialSpec] = {
    # bone-white fiberglass (chair shells, panel housings, ceiling)
    "cream": MaterialSpec((0.87, 0.83, 0.74, 1.0), roughness=0.45),
    # upholstery + button panels
    "burnt_orange": MaterialSpec((0.70, 0.27, 0.07, 1.0), roughness=0.8),
    # wall paneling
    "walnut": MaterialSpec((0.26, 0.16, 0.09, 1.0), roughness=0.65),
    # dark brown-olive floor
    "carpet": MaterialSpec((0.10, 0.09, 0.06, 1.0), roughness=1.0),
    # VSM slab, baseboard, screen bezels
    "panel_black": MaterialSpec((0.02, 0.02, 0.02, 1.0), roughness=0.4),
    # armrest tray
    "brushed_metal": MaterialSpec((0.58, 0.58, 0.60, 1.0), roughness=0.35, metallic=1.0),
    # blank projection surfaces
    "screen_pale": MaterialSpec((0.85, 0.86, 0.82, 1.0), emission=0.6),
    # CRT phosphor
    "crt_glow": MaterialSpec((0.45, 0.70, 0.50, 1.0), emission=2.0),
    # status-board accents
    "status_yellow": MaterialSpec((0.85, 0.65, 0.10, 1.0), emission=0.4),
    "status_red": MaterialSpec((0.65, 0.08, 0.05, 1.0), roughness=0.5),
    # ceiling downlights
    "downlight_warm": MaterialSpec((1.0, 0.85, 0.60, 1.0), emission=5.0),
}


def _principled(mat: bpy.types.Material) -> bpy.types.ShaderNode:
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def make_material(key: str, **overrides) -> bpy.types.Material:
    """Get-or-create the palette material named ``key``.

    ``overrides`` may adjust ``roughness`` / ``metallic`` / ``emission`` for a
    one-off variant — but note the material is shared by name, so an override on
    an existing datablock updates every user of it.
    """
    if key not in PALETTE:
        raise KeyError(f"unknown palette key {key!r}; choose from {sorted(PALETTE)}")
    spec = PALETTE[key]
    roughness = overrides.pop("roughness", spec.roughness)
    metallic = overrides.pop("metallic", spec.metallic)
    emission = overrides.pop("emission", spec.emission)
    if overrides:
        raise TypeError(f"unexpected overrides: {sorted(overrides)}")
    return make_material_from_spec(
        key, MaterialSpec(spec.color, roughness, metallic, emission, spec.alpha, spec.double_sided)
    )


def make_material_from_spec(name: str, spec: MaterialSpec) -> bpy.types.Material:
    """Get-or-create a Principled material called ``name`` from ``spec``. This is
    the palette-free path for assets (like a vehicle) that carry their own named
    materials; :func:`make_material` is the palette front door to it."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = _principled(mat)
    bsdf.inputs["Base Color"].default_value = spec.color
    bsdf.inputs["Roughness"].default_value = spec.roughness
    bsdf.inputs["Metallic"].default_value = spec.metallic
    bsdf.inputs["Emission Color"].default_value = spec.color
    bsdf.inputs["Emission Strength"].default_value = spec.emission
    bsdf.inputs["Alpha"].default_value = spec.alpha
    if spec.alpha < 1.0:
        mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = not spec.double_sided
    # Viewport-display trio: what Workbench previews actually show.
    mat.diffuse_color = spec.color[:3] + (spec.alpha,)
    mat.roughness = spec.roughness
    mat.metallic = spec.metallic
    return mat


def make_textured_material(name: str, spec: MaterialSpec, base_color: str | Path,
                           normal: str | Path | None = None,
                           metallic_roughness: str | Path | None = None,
                           emission: str | Path | None = None,
                           emission_strength: float = 1.0) -> bpy.types.Material:
    """A Principled material called ``name`` whose base colour comes from the
    image at ``base_color`` (and, optionally, whose normals come from the
    tangent-space map at ``normal``). ``spec`` still sets roughness / metallic /
    alpha / sidedness; its colour is only the viewport-display stand-in, since the
    exported base-colour *factor* stays white so the painted texture shows as
    painted. glTF carries both images embedded (``baseColorTexture`` and
    ``normalTexture``), which is what the game engine reads."""
    mat = make_material_from_spec(name, spec)
    bsdf = _principled(mat)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.0

    def image_node(node_name: str, path: str | Path, *, colorspace: str) -> bpy.types.ShaderNode:
        path = Path(path).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        node = nodes.get(node_name)
        if node is None:
            node = nodes.new("ShaderNodeTexImage")
            node.name = node_name
        node.image = bpy.data.images.load(str(path), check_existing=True)
        node.image.colorspace_settings.name = colorspace
        return node

    color = image_node("BaseColorTexture", base_color, colorspace="sRGB")
    color.location = (bsdf.location.x - 400, bsdf.location.y + 100)
    links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    if normal is not None:
        tex = image_node("NormalTexture", normal, colorspace="Non-Color")
        tex.location = (bsdf.location.x - 600, bsdf.location.y - 300)
        nmap = nodes.get("NormalMap")
        if nmap is None:
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.name = "NormalMap"
        nmap.location = (bsdf.location.x - 300, bsdf.location.y - 300)
        links.new(tex.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if metallic_roughness is not None:
        # glTF's packing: roughness in green, metallic in blue. One image
        # through Separate Color is what the exporter recognises as a
        # ``metallicRoughnessTexture``; the factors must then be 1.
        tex = image_node("MetallicRoughnessTexture", metallic_roughness, colorspace="Non-Color")
        tex.location = (bsdf.location.x - 600, bsdf.location.y - 50)
        split = nodes.get("SeparateMetallicRoughness")
        if split is None:
            split = nodes.new("ShaderNodeSeparateColor")
            split.name = "SeparateMetallicRoughness"
        split.location = (bsdf.location.x - 300, bsdf.location.y - 50)
        links.new(tex.outputs["Color"], split.inputs[0])
        links.new(split.outputs[1], bsdf.inputs["Roughness"])
        links.new(split.outputs[2], bsdf.inputs["Metallic"])
    if emission is not None:
        tex = image_node("EmissionTexture", emission, colorspace="sRGB")
        tex.location = (bsdf.location.x - 600, bsdf.location.y - 550)
        links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_screen_material(key: str, image_path: str | Path) -> bpy.types.Material:
    """Emissive image-texture material named ``Screen_<key>`` on UV coordinates.

    The image node is named ``ScreenTexture`` so a later pass (or the engine
    importer) can find and swap the image without touching the rest of the tree.
    """
    image_path = Path(image_path).resolve()
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    name = f"Screen_{key}"
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = _principled(mat)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    tex = nodes.get("ScreenTexture")
    if tex is None:
        tex = nodes.new("ShaderNodeTexImage")
        tex.name = "ScreenTexture"
        tex.location = (bsdf.location.x - 300, bsdf.location.y)
    tex.image = bpy.data.images.load(str(image_path), check_existing=True)
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.3
    mat.diffuse_color = (0.2, 0.25, 0.2, 1.0)
    return mat


def assign(obj, key: str, **overrides) -> int:
    """Ensure ``obj`` has a slot for palette material ``key``; return its index."""
    mat = make_material(key, **overrides)
    for i, slot_mat in enumerate(obj.data.materials):
        if slot_mat is mat:
            return i
    obj.data.materials.append(mat)
    return len(obj.data.materials) - 1


def assign_screen(obj, key: str, image_path: str | Path) -> int:
    """Like :func:`assign` but for a ``Screen_<key>`` image material."""
    mat = make_screen_material(key, image_path)
    for i, slot_mat in enumerate(obj.data.materials):
        if slot_mat is mat:
            return i
    obj.data.materials.append(mat)
    return len(obj.data.materials) - 1


def assign_material_to_selection(obj, mat: bpy.types.Material) -> int:
    """Assign the material datablock ``mat`` to the faces selected in Edit mode
    (adding a slot for it if the object has none); returns the slot index."""
    if obj.mode != "EDIT":
        raise RuntimeError("assign_material_to_selection requires the object in Edit mode")
    index = next((i for i, m in enumerate(obj.data.materials) if m is mat), None)
    if index is None:
        obj.data.materials.append(mat)
        index = len(obj.data.materials) - 1
    obj.active_material_index = index
    bpy.ops.object.material_slot_assign()
    return index


def assign_to_selection(obj, key: str, *, image_path: str | Path | None = None,
                        **overrides) -> int:
    """Assign a material to the faces currently selected in Edit mode — the
    artist's "pick slot, press Assign". ``obj`` must already be in Edit mode with
    the target faces selected. Returns the slot index used."""
    if obj.mode != "EDIT":
        raise RuntimeError("assign_to_selection requires the object in Edit mode")
    if image_path is not None:
        index = assign_screen(obj, key, image_path)
    else:
        index = assign(obj, key, **overrides)
    obj.active_material_index = index
    bpy.ops.object.material_slot_assign()
    return index
