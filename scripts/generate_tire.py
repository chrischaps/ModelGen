"""Generate a lone tyre (the trike's wheel rubber) for a close look: .blend +
glTF in output/, and with --preview an EEVEE turnaround sheet so the tread and
sidewall can be judged at full size.

Run inside Blender:
    tools/run_blender.ps1 scripts/generate_tire.py -- --glb --preview
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.tire import TireSpec, build_tire  # noqa: E402
from modelgen.scene import reset_scene, select_only  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a tyre and export it.")
    p.add_argument("--name", default="Tire", help="output file stem")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    p.add_argument("--segments", type=int, default=TireSpec.segments)
    p.add_argument("--preview", action="store_true", help="also render an EEVEE turnaround sheet")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    tire = build_tire(args.name, TireSpec(segments=args.segments))
    select_only(tire)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(30.0))  # as the trike's meshes
    blend = save_blend(out / f"{args.name}.blend")
    gltf = export_gltf(out / f"{args.name}.gltf", glb=args.glb)
    tris = sum(len(p.vertices) - 2 for p in tire.data.polygons)
    print(f"[modelgen] {args.name}: {len(tire.data.vertices)} verts, {tris} tris")
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")
    if args.preview:
        from modelgen.turnaround import build_turnaround

        result = build_turnaround(blend, views=("three_quarter", "left", "front"), portrait=False,
                                  engine="eevee", resolution=768, out_dir=out, stem=args.name)
        print(f"[modelgen] wrote {result.sheet_png}")


if __name__ == "__main__":
    main()
