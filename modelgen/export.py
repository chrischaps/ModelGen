"""Save / export helpers. Requires ``bpy`` (run inside Blender)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import bpy


def save_blend(path: str | Path) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    return path


def export_gltf(
    path: str | Path,
    glb: bool = False,
    *,
    animation_mode: str | None = None,
    sampled: bool = True,
    extras: bool = False,
    visible_only: bool = False,
) -> Path:
    """Export the whole scene as glTF.

    ``glb=False`` writes ``.gltf`` + ``.bin`` (GLTF_SEPARATE), which is easy to
    inspect; ``glb=True`` writes a single binary ``.glb``.

    ``animation_mode`` is the exporter's *Animation mode*; ``None`` keeps its
    default. For clips layered with :func:`modelgen.animation.push_down`:

    * ``"ACTIONS"`` with ``sampled=False`` writes one glTF animation per action
      containing **only the channels that action keys** — the shape an engine
      needs to play a body clip and an overlay clip together. (Sampling would
      bake every bone into every clip, and the exporter's optimizer cannot tell
      a held pose from a rest pose, so neither is an option here.)
    * ``"NLA_TRACKS"`` bakes: a track of ``REPLACE`` strips becomes its own
      animation; a track holding a ``COMBINE`` strip is merged into the track
      below it.
    """
    path = Path(path).resolve().with_suffix(".glb" if glb else ".gltf")
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if animation_mode is not None:
        kwargs["export_animation_mode"] = animation_mode
    if not sampled:
        kwargs["export_force_sampling"] = False
    if extras:
        # Custom properties ride along as glTF ``extras`` (how a mesh tells the
        # engine which level of detail it is: ``mesh.data["flint_lod"]``).
        kwargs["export_extras"] = True
    if visible_only:
        kwargs["use_visible"] = True
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB" if glb else "GLTF_SEPARATE",
        use_selection=False,
        export_apply=True,
        **kwargs,
    )
    fix_rotation_signs(path)
    return path


def export_levels(path: str | Path, levels: list, **options) -> list[Path]:
    """Export a skinned model's levels of detail, one ``.glb`` each: ``path`` for
    the nearest, ``<stem>_lod1.glb`` and so on after it. Flint reads ``flint_lod``
    distance bands on still meshes only, so skinned levels sharing a file would
    all draw at once; the bands are left out for the same reason."""
    path = Path(path).with_suffix("")
    homes = {obj: list(obj.users_collection) for obj in levels}
    written = []
    for i, level in enumerate(levels):
        band = level.data.get("flint_lod")
        try:
            if band is not None:
                band = band.to_dict()
                del level.data["flint_lod"]
            for other in levels:
                if other is not level:
                    for home in homes[other]:
                        home.objects.unlink(other)
            written.append(export_gltf(path if i == 0 else path.with_name(f"{path.name}_lod{i}"), glb=True,
                                       visible_only=True, **options))   # it follows a rig to children off the scene
        finally:
            for other in levels:
                for home in homes[other]:
                    if other.name not in home.objects:
                        home.objects.link(other)
            if band is not None:
                level.data["flint_lod"] = band
    return written


# --- Quaternion sign consistency -------------------------------------------
#
# Our clips key euler rotations. With ``sampled=False`` the exporter converts
# each euler key to a quaternion *independently*, and the conversion is free to
# land on either hemisphere of the hypersphere (q and -q are the same rotation).
# Blender plays the euler curves and never notices, but a glTF viewer
# interpolates the raw quaternion components, and between q and -q that runs the
# long way round — the walk cycle's thighs visibly snap. The repair is lossless:
# whenever a key's dot product with its predecessor is negative, negate the whole
# key (for CUBICSPLINE the tangents too — negating value and tangents together
# yields -q(t), the identical rotation).


def fix_rotation_signs(path: str | Path) -> int:
    """Make every rotation sampler in a ``.glb`` / ``.gltf`` neighbourhood-
    consistent, in place. Returns how many keys were flipped."""
    path = Path(path)
    if path.suffix.lower() == ".glb":
        data = bytearray(path.read_bytes())
        length = struct.unpack_from("<I", data, 12)[0]
        gltf = json.loads(bytes(data[20 : 20 + length]))
        bin_base = 20 + length + 8  # past the JSON chunk and the BIN chunk header
        flipped = _fix_rotation_signs(gltf, data, bin_base)
        if flipped:
            path.write_bytes(bytes(data))
    else:
        gltf = json.loads(path.read_text())
        buffers = gltf.get("buffers", [])
        if not buffers or "uri" not in buffers[0]:
            return 0
        bin_path = path.parent / buffers[0]["uri"]
        data = bytearray(bin_path.read_bytes())
        flipped = _fix_rotation_signs(gltf, data, 0)
        if flipped:
            bin_path.write_bytes(bytes(data))
    if flipped:
        print(f"[modelgen] flipped {flipped} quaternion keys for sign consistency")
    return flipped


def _fix_rotation_signs(gltf: dict, data: bytearray, base: int) -> int:
    flipped = 0
    seen: set[int] = set()
    for anim in gltf.get("animations", []):
        rotation_samplers = {
            ch["sampler"] for ch in anim["channels"] if ch["target"]["path"] == "rotation"
        }
        for si in rotation_samplers:
            sampler = anim["samplers"][si]
            acc_index = sampler["output"]
            if acc_index in seen:
                continue
            seen.add(acc_index)
            acc = gltf["accessors"][acc_index]
            if acc["componentType"] != 5126 or acc["type"] != "VEC4":
                continue  # Blender writes float quats; leave anything else alone
            view = gltf["bufferViews"][acc["bufferView"]]
            start = base + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = 3 if sampler.get("interpolation") == "CUBICSPLINE" else 1
            prev = None
            for k in range(acc["count"] // stride):
                at = start + (k * stride + stride // 2) * 16  # the value element
                q = struct.unpack_from("<4f", data, at)
                if prev is not None and sum(a * b for a, b in zip(prev, q)) < 0.0:
                    for e in range(stride):  # value and, for cubic, both tangents
                        el = start + (k * stride + e) * 16
                        struct.pack_into("<4f", data, el, *(-c for c in struct.unpack_from("<4f", data, el)))
                    q = tuple(-c for c in q)
                    flipped += 1
                prev = q
    return flipped
