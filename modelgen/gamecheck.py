"""Game check — read an exported ``.glb`` back and say whether an engine will
take it.

This looks at the *file*, not the Blender scene: what was exported is what
ships. It needs only numpy, so it runs inside Blender or outside it.

The limits are a real-time skinning pipeline's (and Flint's importer's in
particular): one UV set, four bone influences per vertex whose weights sum to
one (an importer that drops a fifth does not renormalise), a bounded bone
count, textures embedded and power-of-two, a triangle budget.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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


@dataclass
class GameReport:
    """What :func:`check_character` found. ``problems`` empty means it ships."""

    path: Path
    meshes: list[MeshReport] = field(default_factory=list)
    bones: int = 0
    animations: list[str] = field(default_factory=list)
    textures: list[tuple[str, int, int]] = field(default_factory=list)   # (name, width, height)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def triangles(self) -> int:
        """Of the most detailed mesh."""
        return max((m.triangles for m in self.meshes), default=0)

    def summary(self) -> str:
        lines = [f"{self.path.name}: {'OK' if self.ok else 'NOT game-ready'}"]
        for m in self.meshes:
            band = ""
            if m.lod:
                near, far = m.lod.get("near", 0.0), m.lod.get("far")
                band = f", draws {near:.0f}-{far:.0f} m" if far else f", draws beyond {near:.0f} m"
            skin = f", {m.max_influences} influences" if m.skinned else ", unskinned"
            lines.append(f"  mesh {m.name}: {m.triangles} tris, {m.vertices} verts, "
                         f"{m.materials} material{'s' if m.materials != 1 else ''}{skin}{band}")
        lines.append(f"  bones: {self.bones}   clips: {', '.join(self.animations) or 'none'}")
        for name, w, h in self.textures:
            lines.append(f"  texture {name}: {w}x{h}")
        lines += [f"  note: {n}" for n in self.notes]
        lines += [f"  PROBLEM: {p}" for p in self.problems]
        return "\n".join(lines)


def check_character(path: str | Path, *, max_triangles: int = 15000, max_bones: int = 256,
                    max_influences: int = 4, require_textures: bool = True,
                    require_clips: tuple[str, ...] = (), max_materials: int = 1) -> GameReport:
    """Read ``path`` (.glb) and check it against a game's limits."""
    path = Path(path)
    gltf, blob = read_glb(path)
    report = GameReport(path=path)
    bad = report.problems.append

    skinned_meshes = {n["mesh"] for n in gltf.get("nodes", []) if "mesh" in n and "skin" in n}
    for skin in gltf.get("skins", []):
        report.bones = max(report.bones, len(skin["joints"]))
    if report.bones > max_bones:
        bad(f"{report.bones} bones; the engine reads {max_bones}")

    for index, mesh in enumerate(gltf.get("meshes", [])):
        name = mesh.get("name", f"mesh{index}")
        triangles = vertices = worst = 0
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
                if uv.min() < -1e-3 or uv.max() > 1.0 + 1e-3:
                    bad(f"{name}: UVs leave the 0-1 square ({uv.min():.3f} .. {uv.max():.3f})")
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
        report.meshes.append(MeshReport(name, triangles, vertices, len(mesh["primitives"]),
                                        index in skinned_meshes, worst, lod))

    if report.triangles > max_triangles:
        bad(f"{report.triangles} triangles in the most detailed mesh; the budget is {max_triangles}")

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
    for image in images:
        name = image.get("name", "image")
        if "bufferView" not in image:
            bad(f"texture {name} is not embedded")
            continue
        view = gltf["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        size = _png_size(blob[start: start + 32])
        if size is None:
            report.notes.append(f"texture {name} is not a PNG; size unchecked")
            continue
        report.textures.append((name, *size))
        if any(s & (s - 1) for s in size):
            bad(f"texture {name} is {size[0]}x{size[1]}: not a power of two")
    if require_textures:
        for material in gltf.get("materials", []):
            pbr = material.get("pbrMetallicRoughness", {})
            missing = [slot for slot, present in (
                ("baseColorTexture", "baseColorTexture" in pbr),
                ("metallicRoughnessTexture", "metallicRoughnessTexture" in pbr),
                ("normalTexture", "normalTexture" in material)) if not present]
            if missing:
                bad(f"material {material.get('name', '?')} has no {', '.join(missing)}")
        if not gltf.get("materials"):
            bad("no materials")

    report.animations = [a.get("name", "") for a in gltf.get("animations", [])]
    for clip in require_clips:
        if clip not in report.animations:
            bad(f"clip {clip!r} is missing")
    return report
