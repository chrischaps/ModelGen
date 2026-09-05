"""Move the star's painted face up the star, inside output/starthing.glb.

    blender --background --python scripts/move_star_face.py -- --dz 0.045

The star's eyes and mouth are painted into the textures right at the star's
centre, where the star-arm bones root, so any arm pose squashes them. The star
has no face geometry and its UVs are auto-unwrapped into many small islands, so
the face cannot simply be nudged in the image. Instead this re-projects it:

1. find the face — dark texels on the star's front around its centre;
2. paint them out, filling from the surrounding texture;
3. for every texel higher up the star, look ``dz`` *down* on the surface, and if
   that spot was part of the face, copy its colour (and normal / roughness) in.

The eyes and mouth are also sculpted into the normal map, and the sockets
reach a little beyond the dark paint, so the face mask is grown by ``--grow``
metres along the surface before use — otherwise a ghost of the relief stays
behind. Everything is done on the surface (3D) rather than in the image: the
star's UV islands are tiny, so image-space neighbours are not surface neighbours.

The asset is rewritten in place; the original is kept as ``starthing_original.glb``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.scene import reset_scene  # noqa: E402

TEXTURES = ("base_color", "normal", "metallic_roughness")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Move the star's painted face up.")
    p.add_argument("--glb", default=str(REPO_ROOT / "output" / "starthing.glb"))
    p.add_argument("--dz", type=float, default=0.045, help="how far up, in metres")
    p.add_argument("--dark", type=float, default=0.32, help="luminance below which a texel is face")
    p.add_argument("--grow", type=float, default=0.006, help="metres to grow the face mask by (covers the relief)")
    return p.parse_args(argv)


def _image(obj, name):
    for node in obj.data.materials[0].node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image.name == name:
            return node.image
    raise KeyError(name)


def _pixels(img) -> np.ndarray:
    w, h = img.size
    return np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)


def _rasterise(tris, uv_layer, matrix, w, h) -> np.ndarray:
    """Per texel: the world position it paints (NaN where no star triangle lands)."""
    pos = np.full((h, w, 3), np.nan, dtype=np.float32)
    for f in tris:
        uvs = [l[uv_layer].uv.copy() for l in f.loops]
        ws = [matrix @ l.vert.co for l in f.loops]
        a, b, c = [Vector((u.x * w, u.y * h)) for u in uvs]
        area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)
        if abs(area) < 1e-9:
            continue
        x0, x1 = max(int(min(a.x, b.x, c.x)) - 1, 0), min(int(max(a.x, b.x, c.x)) + 2, w)
        y0, y1 = max(int(min(a.y, b.y, c.y)) - 1, 0), min(int(max(a.y, b.y, c.y)) + 2, h)
        for y in range(y0, y1):
            for x in range(x0, x1):
                p = Vector((x + 0.5, y + 0.5))
                w0 = ((b.x - p.x) * (c.y - p.y) - (c.x - p.x) * (b.y - p.y)) / area
                w1 = ((p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y)) / area
                w2 = 1.0 - w0 - w1
                if min(w0, w1, w2) >= -0.002:
                    pos[y, x] = ws[0] * w0 + ws[1] * w1 + ws[2] * w2
    return pos


def _near(points, radius, candidates):
    """For each candidate (N×3), whether any of ``points`` lies within ``radius``."""
    tree = KDTree(len(points))
    for i, q in enumerate(points):
        tree.insert(q, i)
    tree.balance()
    return np.array([tree.find_range(q, radius) != [] for q in candidates], dtype=bool) if len(candidates) else np.zeros(0, bool)


def _fill(pixels: dict, holes: dict, donors, pos, k: int = 6) -> dict:
    """Paint the face out, in 3D: each hole texel takes the average of the ``k``
    nearest *on the surface* texels that are not face. Working on the surface
    rather than in the image matters — the star's UV islands are tiny, so image
    neighbours are usually somewhere else on the star entirely."""
    ys, xs = np.nonzero(donors)
    tree = KDTree(len(ys))
    for i, (y, x) in enumerate(zip(ys, xs)):
        tree.insert(pos[y, x], i)
    tree.balance()
    out = {n: px.copy() for n, px in pixels.items()}
    for n, hole in holes.items():
        for y, x in zip(*np.nonzero(hole)):
            near = [i for _, i, _ in tree.find_n(pos[y, x], k)]
            out[n][y, x, :3] = pixels[n][ys[near], xs[near], :3].mean(axis=0)
    return out


def move_face(obj, dz: float, dark: float, grow: float) -> int:
    matrix = obj.matrix_world
    zs = [(matrix @ v.co).z for v in obj.data.vertices]
    top = max(zs)
    star_z = top - 0.25  # the star is the top ~27 cm of the model

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active
    tris = [f for f in bm.faces if all((matrix @ v.co).z > star_z for v in f.verts)]
    bvh = BVHTree.FromBMesh(bm)

    images = {n: _image(obj, n) for n in TEXTURES}
    base = images["base_color"]
    w, h = base.size
    pos = _rasterise(tris, uv_layer, matrix, w, h)
    star = ~np.isnan(pos[..., 0])
    pixels = {n: _pixels(img) for n, img in images.items()}

    # 1. The face: dark texels on the front of the star's middle. The model faces
    # -Y as imported, so "front" is y < 0.
    lum = pixels["base_color"][..., :3].mean(axis=2)
    p = np.nan_to_num(pos)
    region = star & (p[..., 1] < 0) & (np.abs(p[..., 2] - (top - 0.14)) < 0.04) & (np.abs(p[..., 0]) < 0.045)
    paint = (lum < dark) & region & (np.abs(p[..., 2] - (top - 0.14)) < 0.02) & (np.abs(p[..., 0]) < 0.03)
    if not paint.any():
        raise RuntimeError("no face found on the star")
    # Drop stray dark specks (crease shadows): real paint comes in dense blobs.
    pts = p[paint]
    tree = KDTree(len(pts))
    for i, q in enumerate(pts):
        tree.insert(q, i)
    tree.balance()
    dense = np.array([len(tree.find_range(q, 0.002)) >= 12 for q in pts])
    paint[paint] = dense
    # The colour map only needs the paint itself (plus a hair of soft edge); the
    # sculpted sockets and lips in the normal / roughness maps reach past the
    # paint, so those get a mask grown ``grow`` metres along the surface. Keeping
    # the colour mask tight keeps the moved patch of yellow from showing.
    masks = {}
    for n, radius in (("base_color", 0.0015), ("normal", grow), ("metallic_roughness", grow)):
        m = np.zeros_like(star)
        m[region] = _near(p[paint], radius, p[region])
        masks[n] = m
    face = masks["normal"]
    fz = p[..., 2][face]
    print(f"[modelgen] face: {int(paint.sum())} painted / {int(face.sum())} relief texels, z {fz.min():.3f}..{fz.max():.3f} (top {top:.3f})")

    # 2. Paint it out, filling from the surrounding star surface.
    src = {n: px.copy() for n, px in pixels.items()}
    out = _fill(pixels, masks, region & ~face, pos)

    # 3. Re-stamp it ``dz`` higher: for each front texel up there, look down.
    fx = p[..., 0][face]
    zone = (
        star & (p[..., 1] < 0)
        & (p[..., 2] > fz.min() + dz - 0.01) & (p[..., 2] < fz.max() + dz + 0.01)
        & (p[..., 0] > fx.min() - 0.01) & (p[..., 0] < fx.max() + 0.01)
    )
    inv = matrix.inverted()
    stamped = 0
    for y, x in zip(*np.nonzero(zone)):
        q = Vector(pos[y, x]) - Vector((0.0, 0.0, dz))
        loc, _normal, index, _dist = bvh.find_nearest(inv @ q)
        if index is None:
            continue
        f = bm.faces[index]
        uv = barycentric_transform(loc, *[l.vert.co for l in f.loops], *[l[uv_layer].uv.to_3d() for l in f.loops])
        sx, sy = int(uv.x * w), int(uv.y * h)
        if not (0 <= sx < w and 0 <= sy < h) or not face[sy, sx]:
            continue
        for n in TEXTURES:
            if masks[n][sy, sx]:
                out[n][y, x, :3] = src[n][sy, sx, :3]
        stamped += 1
    for n, img in images.items():
        img.pixels = out[n].ravel().tolist()
        img.pack()
    bm.free()
    return stamped


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    glb = Path(args.glb).resolve()
    backup = glb.with_name(glb.stem + "_original.glb")
    if not backup.exists():
        shutil.copy2(glb, backup)
        print(f"[modelgen] backed up to {backup}")

    reset_scene()
    # Raw import, no re-orientation: what goes out must match what came in.
    bpy.ops.import_scene.gltf(filepath=str(glb))
    obj = next(o for o in bpy.context.selected_objects if o.type == "MESH")
    stamped = move_face(obj, args.dz, args.dark, args.grow)
    print(f"[modelgen] stamped {stamped} texels {args.dz * 100:.1f} cm higher")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True, export_image_format="AUTO")
    print(f"[modelgen] wrote {glb}")


if __name__ == "__main__":
    main()
