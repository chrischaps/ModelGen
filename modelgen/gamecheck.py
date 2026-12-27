"""Game check — read an exported ``.glb`` back and say whether an engine will
take it.

This looks at the *file*, not the Blender scene: what was exported is what
ships. It needs only numpy, so it runs inside Blender or outside it.

The limits are a real-time engine's (and Flint's importer's in particular): one
UV set, four bone influences per vertex whose weights sum to one (an importer
that drops a fifth does not renormalise), a bounded bone count, textures
embedded, power-of-two and *differently named*, and a budget for triangles,
draw calls and video memory.

:func:`check_asset` holds any file to its :class:`modelgen.asset.AssetSpec`;
:func:`check_character` is the same check with a character's limits spelled out.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modelgen.asset import ENGINE, AssetSpec, texture_mib

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path: str | Path) -> tuple[dict, bytes]:
    """The JSON chunk and the binary chunk of a ``.glb``."""
    data = Path(path).read_bytes()
    magic, _version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"{path} is not a .glb")
    offset, gltf, blob = 12, None, b""
    while offset < len(data):
        size, kind = struct.unpack_from("<I4s", data, offset)
        chunk = data[offset + 8: offset + 8 + size]
        if kind == b"JSON":
            gltf = json.loads(chunk)
        elif kind == b"BIN\x00":
            blob = chunk
        offset += 8 + size
    if gltf is None:
        raise ValueError(f"{path} has no JSON chunk")
    return gltf, blob


def read_accessor(gltf: dict, blob: bytes, index: int) -> np.ndarray:
    """An accessor as a float or int array of shape (count, width); normalised
    integer accessors come back as floats in 0..1."""
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMPONENT[acc["componentType"]])
    width = _WIDTH[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    rows = np.lib.stride_tricks.as_strided(
        np.frombuffer(blob, dtype=np.uint8, offset=start, count=stride * (acc["count"] - 1) + dtype.itemsize * width),
        shape=(acc["count"], dtype.itemsize * width), strides=(stride, 1))
    out = np.ascontiguousarray(rows).view(dtype).reshape(acc["count"], width)
    if acc.get("normalized") and dtype.kind in "ui":
        return out.astype(np.float64) / np.iinfo(dtype).max
    return out


def _png_size(blob: bytes) -> tuple[int, int] | None:
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack_from(">II", blob, 16)


@dataclass
class MeshReport:
    name: str
    triangles: int
    vertices: int
    materials: int
    skinned: bool
    max_influences: int
    lod: dict | None
    texels_per_metre: float = 0.0     # the median over its surface


@dataclass
class GameReport:
    """What :func:`check_asset` found. ``problems`` empty means it ships."""

    path: Path
    meshes: list[MeshReport] = field(default_factory=list)
    bones: int = 0
    animations: list[str] = field(default_factory=list)
    textures: list[tuple[str, int, int]] = field(default_factory=list)   # (name, width, height)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    drawn_triangles: int = 0          # every node's mesh, as often as it is drawn
    draws: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def triangles(self) -> int:
        """Of the most detailed mesh."""
        return max((m.triangles for m in self.meshes), default=0)

    @property
    def texture_mib(self) -> float:
        """Video memory the textures take once uploaded, mips included."""
        return texture_mib((w, h) for _name, w, h in self.textures)

    def summary(self) -> str:
        lines = [f"{self.path.name}: {'OK' if self.ok else 'NOT game-ready'}"]
        for m in self.meshes:
            band = ""
            if m.lod:
                near, far = m.lod.get("near", 0.0), m.lod.get("far")
                band = f", draws {near:.0f}-{far:.0f} m" if far else f", draws beyond {near:.0f} m"
            skin = f", {m.max_influences} influences" if m.skinned else ", unskinned"
            lines.append(f"  mesh {m.name}: {m.triangles} tris, {m.vertices} verts, "
                         f"{m.materials} material{'s' if m.materials != 1 else ''}{skin}"
                         f"{f', {m.texels_per_metre:.0f} px/m' if m.texels_per_metre else ''}{band}")
        if self.draws > 1:
            lines.append(f"  drawn: {self.drawn_triangles} triangles in {self.draws} draws")
        lines.append(f"  bones: {self.bones}   clips: {', '.join(self.animations) or 'none'}")
        for name, w, h in self.textures:
            lines.append(f"  texture {name}: {w}x{h}")
        if self.textures:
            lines.append(f"  video memory: {self.texture_mib:.1f} MiB of textures")
        lines += [f"  note: {n}" for n in self.notes]
        lines += [f"  PROBLEM: {p}" for p in self.problems]
        return "\n".join(lines)


def check_character(path: str | Path, *, max_triangles: int = 15000, max_bones: int = 256,
                    max_influences: int = 4, require_textures: bool = True,
                    require_clips: tuple[str, ...] = (), max_materials: int = 1,
                    max_texture_mib: float | None = None) -> GameReport:
    """Read ``path`` (.glb) and check it against a character's limits."""
    maps = ("base_color", "normal", "metallic_roughness") if require_textures else ()
    return _check(path, max_triangles=max_triangles, max_bones=max_bones, max_influences=max_influences,
                  maps=maps, clips=require_clips, max_materials=max_materials, max_texture_mib=max_texture_mib)


def check_asset(path: str | Path, spec: AssetSpec) -> GameReport:
    """Read ``path`` (.glb) and hold it to ``spec``: its budget and its kind's rules."""
    limits = spec.limits
    report = _check(path, max_triangles=limits.triangles, max_bones=limits.bones, max_influences=ENGINE.max_influences,
                    maps=spec.maps, clips=spec.clips, max_materials=limits.materials,
                    max_texture_mib=limits.texture_mib, tiles=spec.tiling, texels_per_metre=limits.texels_per_metre)
    for limit, found, what in ((limits.whole, report.drawn_triangles, "triangles in all"), (limits.draws, report.draws, "nodes that draw")):
        if limit is not None and found > limit:
            report.problems.append(f"{found} {what}; the budget is {limit}")
    if limits.levels > 1 and not any(m.skinned for m in report.meshes):
        levels = sum(1 for m in report.meshes if m.lod)
        if levels < limits.levels:
            report.problems.append(f"{levels or 1} level(s) of detail; a {spec.kind} needs {limits.levels}")
    if ENGINE.clips_by_name and any(m.skinned for m in report.meshes):
        common = [c for c in report.animations if not c.startswith(f"{spec.name}_")]
        if common:
            report.problems.append(f"clip {', '.join(common)}: the engine keeps clips by name across all models, so another "
                                   f"character's would replace it; call it {spec.name}_{common[0]}")
    return report


def _surface(positions: np.ndarray, normals: np.ndarray | None, uv: np.ndarray | None, tris: np.ndarray,
             texture: tuple[int, int] | None) -> tuple[float, float, int]:
    """(median texels per metre, share of the area facing against its normals, faces of no area)."""
    p = positions[tris].astype(np.float64)
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2.0
    flat = int((area < 1e-12).sum())
    against = 0.0
    if normals is not None and area.sum() > 0:
        facing = np.einsum("ij,ij->i", cross, normals[tris].astype(np.float64).sum(axis=1))
        against = float(area[facing < 0].sum() / area.sum())
    density = 0.0
    if uv is not None and texture is not None:
        t = uv[tris].astype(np.float64) * np.asarray(texture, float)
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        texels = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2.0
        good = area > 1e-12
        if good.any():
            each = np.sqrt(texels[good] / area[good])
            order = np.argsort(each)
            share = np.cumsum(area[good][order])
            density = float(each[order][np.searchsorted(share, share[-1] / 2.0)])
    return density, against, flat


def _image_sizes(gltf: dict, blob: bytes) -> list[tuple[int, int] | None]:
    sizes = []
    for image in gltf.get("images", []):
        if "bufferView" not in image:
            sizes.append(None)
            continue
        start = gltf["bufferViews"][image["bufferView"]].get("byteOffset", 0)
        sizes.append(_png_size(blob[start: start + 32]))
    return sizes


_SLOTS = {"base_color": "baseColorTexture", "metallic_roughness": "metallicRoughnessTexture", "normal": "normalTexture"}


def _check(path: str | Path, *, max_triangles: int, max_bones: int, max_influences: int, maps: tuple[str, ...],
           clips: tuple[str, ...], max_materials: int, max_texture_mib: float | None = None, tiles: bool = False,
           texels_per_metre: tuple[float, float] | None = None) -> GameReport:
    path = Path(path)
    gltf, blob = read_glb(path)
    report = GameReport(path=path)
    bad = report.problems.append

    skinned_meshes = {n["mesh"] for n in gltf.get("nodes", []) if "mesh" in n and "skin" in n}
    for skin in gltf.get("skins", []):
        report.bones = max(report.bones, len(skin["joints"]))
    if report.bones > max_bones:
        bad(f"{report.bones} bones; the limit is {max_bones}")

    sizes = _image_sizes(gltf, blob)

    def base_texture(prim) -> tuple[int, int] | None:
        if "material" not in prim:
            return None
        slot = gltf["materials"][prim["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        return sizes[gltf["textures"][slot["index"]]["source"]] if slot else None

    for index, mesh in enumerate(gltf.get("meshes", [])):
        name = mesh.get("name", f"mesh{index}")
        triangles = vertices = worst = 0
        densities: list[tuple[int, float]] = []
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if prim.get("mode", 4) != 4:
                bad(f"{name}: a primitive is not a triangle list")
                continue
            count = gltf["accessors"][prim["indices"]]["count"] if "indices" in prim else \
                gltf["accessors"][attrs["POSITION"]]["count"]
            triangles += count // 3
            vertices += gltf["accessors"][attrs["POSITION"]]["count"]
            for need in ("NORMAL", "TEXCOORD_0"):
                if need not in attrs:
                    bad(f"{name}: no {need}")
            if "TEXCOORD_1" in attrs:
                report.notes.append(f"{name}: a second UV set is exported and will be ignored")
            if "TEXCOORD_0" in attrs:
                uv = read_accessor(gltf, blob, attrs["TEXCOORD_0"])
                if not tiles and (uv.min() < -1e-3 or uv.max() > 1.0 + 1e-3):
                    bad(f"{name}: UVs leave the 0-1 square ({uv.min():.3f} .. {uv.max():.3f})")
            positions = read_accessor(gltf, blob, attrs["POSITION"])
            corners = read_accessor(gltf, blob, prim["indices"]).ravel().astype(np.int64) if "indices" in prim \
                else np.arange(len(positions))
            density, against, flat = _surface(
                positions, read_accessor(gltf, blob, attrs["NORMAL"]) if "NORMAL" in attrs else None,
                read_accessor(gltf, blob, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None,
                corners.reshape(-1, 3), base_texture(prim))
            if density:
                densities.append((count // 3, density))
            if against > 0.02:
                bad(f"{name}: {against:.0%} of the surface faces against its own normals")
            if flat:
                report.notes.append(f"{name}: {flat} triangles have no area")
            if index in skinned_meshes:
                if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                    bad(f"{name}: skinned but carries no JOINTS_0 / WEIGHTS_0")
                    continue
                if "JOINTS_1" in attrs:
                    bad(f"{name}: more than four influences per vertex (JOINTS_1)")
                weights = read_accessor(gltf, blob, attrs["WEIGHTS_0"]).astype(np.float64)
                sums = weights.sum(axis=1)
                if np.abs(sums - 1.0).max() > 0.02:
                    bad(f"{name}: weights do not sum to 1 (worst {sums[np.abs(sums - 1.0).argmax()]:.3f})")
                if (sums < 1e-6).any():
                    bad(f"{name}: {int((sums < 1e-6).sum())} vertices follow no bone")
                worst = max(worst, int((weights > 1e-6).sum(axis=1).max()))
                joints = read_accessor(gltf, blob, attrs["JOINTS_0"])
                if joints.max() >= max(report.bones, 1):
                    bad(f"{name}: a vertex names joint {int(joints.max())}, past the skeleton")
        if worst > max_influences:
            bad(f"{name}: {worst} influences on a vertex; the limit is {max_influences}")
        if len(mesh["primitives"]) > max_materials:
            bad(f"{name}: {len(mesh['primitives'])} materials (draw calls); expected {max_materials}")
        lod = (mesh.get("extras") or {}).get("flint_lod")
        density = max(densities)[1] if densities else 0.0
        if density and texels_per_metre and not texels_per_metre[0] <= density <= texels_per_metre[1]:
            bad(f"{name}: {density:.0f} texels a metre; expected {texels_per_metre[0]:.0f}-{texels_per_metre[1]:.0f}")
        report.meshes.append(MeshReport(name, triangles, vertices, len(mesh["primitives"]),
                                        index in skinned_meshes, worst, lod, density))

    drawn = [report.meshes[n["mesh"]] for n in gltf.get("nodes", []) if "mesh" in n]
    report.drawn_triangles, report.draws = sum(m.triangles for m in drawn), sum(m.materials for m in drawn)
    if report.triangles > max_triangles:
        bad(f"{report.triangles} triangles in the most detailed mesh; the budget is {max_triangles}")

    skinned_levels = [m for m in report.meshes if m.skinned and m.lod]
    if len(skinned_levels) > 1 and not ENGINE.skinned_lods:
        bad(f"{len(skinned_levels)} skinned levels of detail in one file: the engine draws them all at once; "
            "ship a file per level (modelgen.export.export_levels)")

    # A LOD chain: bands that meet end to end over one shared box.
    chain = sorted((m for m in report.meshes if m.lod), key=lambda m: m.lod.get("near", 0.0))
    if chain and len(chain) != len(report.meshes):
        bad("some meshes carry a flint_lod band and some do not: they would all draw at once")
    for a, b in zip(chain, chain[1:]):
        if abs(a.lod.get("far", float("inf")) - b.lod.get("near", 0.0)) > 1e-4:
            bad(f"LOD bands of {a.name} and {b.name} do not meet")
        if a.lod.get("ref_min") != b.lod.get("ref_min") or a.lod.get("ref_max") != b.lod.get("ref_max"):
            bad(f"{a.name} and {b.name} measure their distance from different boxes")
        if b.triangles >= a.triangles:
            bad(f"{b.name} is not lighter than {a.name}")

    images = gltf.get("images", [])
    names = [t.get("name") or images[t["source"]].get("name", "") for t in gltf.get("textures", [])]
    for name in sorted({n for n in names if names.count(n) > 1}) if ENGINE.textures_by_name else ():
        bad(f"{names.count(name)} textures are all named {name!r}: the engine keeps one and uses it for every map")
    for image, size in zip(images, sizes):
        name = image.get("name", "image")
        if "bufferView" not in image:
            bad(f"texture {name} is not embedded")
            continue
        if size is None:
            report.notes.append(f"texture {name} is not a PNG; size unchecked")
            continue
        report.textures.append((name, *size))
        if any(s & (s - 1) for s in size):
            bad(f"texture {name} is {size[0]}x{size[1]}: not a power of two")
    if max_texture_mib is not None and report.texture_mib > max_texture_mib:
        bad(f"{report.texture_mib:.1f} MiB of textures; the budget is {max_texture_mib:.0f}")
    if maps:
        for material in gltf.get("materials", []):
            pbr = material.get("pbrMetallicRoughness", {})
            if material.get("alphaMode") == "BLEND" and "baseColorTexture" not in pbr:
                continue   # plain glass needs no maps
            missing = [slot for slot in (_SLOTS[m] for m in maps) if slot not in pbr and slot not in material]
            if missing:
                bad(f"material {material.get('name', '?')} has no {', '.join(missing)}")
        if not gltf.get("materials"):
            bad("no materials")

    report.animations = [a.get("name", "") for a in gltf.get("animations", [])]
    for clip in clips:
        if clip not in report.animations:
            bad(f"clip {clip!r} is missing")
    return report