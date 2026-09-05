"""Generate the Trike vehicle, save it as .blend and export it as glTF, plus a
TOML sidecar with the geometry the game script depends on.

Run inside Blender:
    blender --background --python scripts/generate_trike.py -- --glb --out output
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.trike import TrikeSpec, build_trike, geometry_toml, splice_rhai  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the Trike vehicle and export it.")
    p.add_argument("--name", default="TrikeTestProc", help="output file stem")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    p.add_argument("--flat", action="store_true", help="flat shading, as the original hand-built reference")
    p.add_argument("--rhai", action="append", default=[],
                   help="a Rhai script to receive the generated geo_*() block (repeatable, "
                        "e.g. Trike/scripts/trick_test.rhai and kart_controller.rhai)")
    p.add_argument("--front", default="raked", choices=["raked", "cross_tube"],
                   help="front end: the raked steering head (default) or the earlier vertical-axis "
                        "cross-tube head, for rolling the shipped asset back")
    p.add_argument("--steer", type=float, default=None,
                   help="pose SteerPivot at this steer angle (degrees) for a visual lock check; "
                        "writes <name>_lock<deg>.blend/.glb only and skips the sidecar and rhai")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    spec = TrikeSpec(smooth_shading=not args.flat, front_end=args.front)
    build_trike(spec)

    stem = args.name
    if args.steer is not None:
        # Steering is about SteerPivot's local Z (engine Y), the raked axis.
        bpy.data.objects["SteerPivot"].rotation_euler.z = math.radians(args.steer)
        bpy.context.view_layer.update()
        stem = f"{args.name}_lock{args.steer:g}"

    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")
    if args.steer is not None:
        print("[modelgen] posed export: sidecar and rhai untouched")
        return
    sidecar = out / f"{args.name}_geometry.toml"
    sidecar.write_text(geometry_toml(spec), encoding="utf-8")
    print(f"[modelgen] wrote {sidecar}")
    for rhai in args.rhai:
        changed = splice_rhai(rhai, spec)
        print(f"[modelgen] {'updated' if changed else 'unchanged'} geometry block in {rhai}")


if __name__ == "__main__":
    main()
