"""Compare a generated trike glb against the reference, node by node.

Imports both files into Blender and reports, per node: parent, local translation
and rotation error, vertex count, primitive materials, and the symmetric
vertex-set distance (max over one mesh's verts of the distance to the nearest
vert of the other). Exits non-zero if any node is missing or drifts past the
tolerances.

Run inside Blender:
    blender --background --python scripts/compare_trike.py -- \
        --reference ../Trike/models/TrikeTestProc.glb --candidate output/TrikeTestProc.glb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.scene import reset_scene  # noqa: E402


def rest_nodes(path: Path) -> dict:
    """Node rest TRS straight from the glb JSON — the importer would pose any
    embedded clip at frame 0 and hide a residual rotation."""
    import json
    import struct

    from mathutils import Quaternion

    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + length])
    out = {}
    for node in gltf["nodes"]:
        t = node.get("translation", [0.0, 0.0, 0.0])
        x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        out[node["name"]] = {"loc": Vector(t), "quat": Quaternion((w, x, y, z)),
                             "scale": Vector(node.get("scale", [1.0, 1.0, 1.0]))}
    return out, [a.get("name") for a in gltf.get("animations", [])]


def snapshot(path: Path) -> dict:
    reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(path))
    rest, clips = rest_nodes(path)
    out = {"__animations__": clips}
    for o in bpy.data.objects:
        entry = {
            "type": o.type,
            "parent": o.parent.name if o.parent else None,
            "loc": rest[o.name]["loc"],
            "quat": rest[o.name]["quat"],
        }
        if o.type == "MESH":
            entry["verts"] = [v.co.copy() for v in o.data.vertices]
            entry["tris"] = sum(len(p.vertices) - 2 for p in o.data.polygons)
            entry["mats"] = [m.name if m else None for m in o.data.materials]
        out[o.name] = entry
    return out


def set_distance(a: list, b: list) -> float:
    """Symmetric max nearest-neighbour distance between two vertex sets."""
    if not a or not b:
        return float("inf")
    from mathutils.kdtree import KDTree

    def one_way(src, dst):
        tree = KDTree(len(dst))
        for i, v in enumerate(dst):
            tree.insert(v, i)
        tree.balance()
        return max(tree.find(v)[2] for v in src)

    return max(one_way(a, b), one_way(b, a))


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--loc-tol", type=float, default=1e-5)
    p.add_argument("--mesh-tol", type=float, default=2e-3)
    p.add_argument("--allow-moved", default="",
                   help="comma-separated nodes whose parent/translation may differ (mesh must still match)")
    p.add_argument("--allow-extra", default="", help="comma-separated nodes the candidate may add")
    p.add_argument("--allow-changed", default="",
                   help="comma-separated meshes whose vertices may differ (materials must still match)")
    args = p.parse_args(argv)

    moved = {n for n in args.allow_moved.split(",") if n}
    extra_ok = {n for n in args.allow_extra.split(",") if n}
    changed = {n for n in args.allow_changed.split(",") if n}
    ref = snapshot(Path(args.reference))
    cand = snapshot(Path(args.candidate))

    ok = True
    print("animations:", ref.pop("__animations__"), "vs", cand.pop("__animations__"))
    print(f"{'node':12} {'parent':10} {'dloc':>9} {'drot°':>7} {'verts r/c':>11} {'tris r/c':>10} {'meshdist':>9}  materials")
    for name, r in ref.items():
        c = cand.get(name)
        if c is None:
            print(f"{name:12} MISSING in candidate")
            ok = False
            continue
        dloc = (r["loc"] - c["loc"]).length
        drot = r["quat"].rotation_difference(c["quat"]).angle * 180.0 / 3.141592653589793
        line = f"{name:12} {str(c['parent']):10} {dloc:9.6f} {drot:7.3f}"
        if r["type"] == "MESH":
            d = set_distance(r["verts"], c["verts"]) if c["type"] == "MESH" else float("inf")
            line += f" {len(r['verts']):5}/{len(c.get('verts', [])):<5} {r['tris']:4}/{c.get('tris', 0):<4} {d:9.5f}  {r['mats']} vs {c.get('mats')}"
            shape_differs = d > args.mesh_tol or r["tris"] != c.get("tris")
            if r["mats"] != c.get("mats") or (shape_differs and name not in changed):
                ok = False
                line += "  <-- DIFF"
            elif shape_differs:
                line += "  (changed: allowed)"
        else:
            line += f" {'-':>11} {'-':>10} {'-':>9}"
        if name in moved:
            line += "  (moved: allowed)"
        elif r["parent"] != c["parent"] or dloc > args.loc_tol or drot > 0.01:
            ok = False
            line += "  <-- DIFF"
        print(line)
    extra = set(cand) - set(ref)
    if extra - extra_ok:
        print("unexpected extra nodes in candidate:", sorted(extra - extra_ok))
        ok = False
    elif extra:
        print("extra nodes (allowed):", sorted(extra))
    print("MATCH" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
