"""Generate a lone alloy rim (the trike's wheel centre) for a close look: .blend +
glTF in output/, and with --preview an EEVEE turnaround sheet so the spokes, hub
and paint can be judged at full size. --with-tire seats it in a tyre first, which
is how it is ever seen.

Run inside Blender:
    tools/run_blender.ps1 scripts/generate_rim.py -- --glb --preview --with-tire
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
from modelgen.generators.rim import RimSpec, build_rim  # noqa: E402
from modelgen.generators.tire import TireSpec, build_tire  # noqa: E402
from modelgen.scene import reset_scene, select_only  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a rim and export it.")
    p.add_argument("--name", default="Rim", help="output file stem")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    p.add_argument("--segments", type=int, default=RimSpec.segments)
    p.add_argument("--with-tire", action="store_true", dest="with_tire",
                   help="join the rim into a tyre, as the trike's wheels are")
    p.add_argument("--preview", action="store_true", help="also render an EEVEE turnaround sheet")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    subject = build_rim(args.name, RimSpec(segments=args.segments))
    tris = sum(len(p.vertices) - 2 for p in subject.data.polygons)
    print(f"[modelgen] {args.name}: {len(subject.data.vertices)} verts, {tris} tris")
    if args.with_tire:
        tire_spec = TireSpec()
        tire = build_tire("Tire", tire_spec)
        select_only(tire)
        subject.select_set(True)
        bpy.ops.object.join()
        subject = tire
        subject.name = args.name
    select_only(subject)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(30.0))  # as the trike's meshes
    blend = save_blend(out / f"{args.name}.blend")
    gltf = export_gltf(out / f"{args.name}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")
    if args.preview:
        from modelgen.turnaround import build_turnaround

        result = build_turnaround(blend, views=("three_quarter", "left", "front"), portrait=False,
                                  engine="eevee", resolution=768, out_dir=out, stem=args.name)
        print(f"[modelgen] wrote {result.sheet_png}")


if __name__ == "__main__":
    main()
