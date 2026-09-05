"""Probe a .glb/.gltf export: animation inventory and quaternion sign-flip check.

    python tools/probe_glb.py output/whisperwing_rigged_idle_walk_fly.glb [-v]

Runs on plain Python (no bpy). For every animation it lists the channel count;
for every rotation sampler it checks that consecutive quaternion keys stay on
the same hypersphere hemisphere (dot >= 0). A negative dot means a glTF viewer
will interpolate the long way round and the bone visibly snaps — the exporter
can emit this for euler-keyed clips exported with ACTIONS + unsampled, and
``modelgen.export.fix_rotation_signs`` (run automatically by ``export_gltf``)
repairs it. A clean report here is the gate before handing a file to Flint.

Exit code: 0 when no flips were found, 1 otherwise.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def load(path: Path) -> tuple[dict, bytes]:
    if path.suffix.lower() == ".glb":
        data = path.read_bytes()
        assert data[:4] == b"glTF", f"{path} is not a glb"
        gltf = None
        blob = b""
        off = 12
        while off < len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8 : off + 8 + clen]
            if ctype == 0x4E4F534A:
                gltf = json.loads(chunk)
            elif ctype == 0x004E4942:
                blob = chunk
            off += 8 + clen
        return gltf, blob
    gltf = json.loads(path.read_text())
    blob = (path.parent / gltf["buffers"][0]["uri"]).read_bytes()
    return gltf, blob


def read_accessor(gltf: dict, blob: bytes, idx: int) -> list:
    acc = gltf["accessors"][idx]
    view = gltf["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ncomp = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
    fmt = {5126: "f", 5123: "H", 5121: "B", 5122: "h", 5120: "b"}[acc["componentType"]]
    size = struct.calcsize(fmt) * ncomp
    out = []
    for i in range(acc["count"]):
        vals = struct.unpack_from("<" + fmt * ncomp, blob, start + i * size)
        out.append(vals if ncomp > 1 else vals[0])
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "-v"]
    verbose = "-v" in sys.argv
    path = Path(args[0])
    gltf, blob = load(path)
    nodes = gltf.get("nodes", [])
    total_flips = 0
    for anim in gltf.get("animations", []):
        print(f"=== animation {anim['name']!r}: {len(anim['channels'])} channels ===")
        for ch in anim["channels"]:
            if ch["target"]["path"] != "rotation":
                continue
            node = nodes[ch["target"]["node"]].get("name", "?")
            sampler = anim["samplers"][ch["sampler"]]
            times = read_accessor(gltf, blob, sampler["input"])
            quats = read_accessor(gltf, blob, sampler["output"])
            interp = sampler.get("interpolation", "LINEAR")
            if interp == "CUBICSPLINE":  # (in-tangent, value, out-tangent) per key
                quats = quats[1::3]
            flips = []
            for i in range(1, len(quats)):
                dot = sum(a * b for a, b in zip(quats[i - 1], quats[i]))
                if dot < 0.0:
                    flips.append((times[i - 1], times[i], dot))
            if flips:
                total_flips += len(flips)
                detail = ", ".join(f"t={t0:.2f}->{t1:.2f} dot={d:.3f}" for t0, t1, d in flips)
                print(f"  {node:14s} n={len(quats)} interp={interp}  SIGN FLIPS: {detail}")
            elif verbose:
                print(f"  {node:14s} n={len(quats)} interp={interp} ok")
    print("clean: no quaternion sign flips" if not total_flips else f"FOUND {total_flips} sign flips")
    return 1 if total_flips else 0


if __name__ == "__main__":
    sys.exit(main())
