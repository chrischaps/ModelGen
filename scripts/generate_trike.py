"""Generate the Trike vehicle, save it as .blend and export it as glTF, plus a
TOML sidecar with the geometry the game script depends on.

Run inside Blender:
    blender --background --python scripts/generate_trike.py -- --glb --out output
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.trike import (  # noqa: E402
    REST_POSES,
    TrikeSpec,
    build_trike,
    geometry_toml,
    pose_trike,
    splice_rhai,
)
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
    p.add_argument("--pose", default=None, choices=sorted(REST_POSES),
                   help="pose the body at one of the trick system's rest poses (pitch, rear fold, "
                        "front fold = -pitch) and drop it onto the ground; a posed export like --steer")
    p.add_argument("--front-fold", type=float, default=None, dest="front_fold",
                   help="pose FrontFold at this angle (degrees) instead of the pose's rest law; "
                        "a posed export like --steer")
    p.add_argument("--lean", default=None, metavar="PITCH,ROLL",
                   help="pose the pilot leaning (degrees: pitch back-positive, roll right-positive), "
                        "e.g. 12,-15; a posed export like --steer, which also turns the pilot's yoke")
    p.add_argument("--tucked", action="store_true",
                   help="with --pose: fold by -pitch only (head upright, wheel tucked toward the "
                        "body) instead of the extended law (-pitch - 2*rake plus a 180° steer swivel)")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    spec = TrikeSpec(smooth_shading=not args.flat, front_end=args.front)
    root = build_trike(spec)

    stem = args.name
    posed = args.steer is not None or args.pose is not None or args.front_fold is not None or args.lean
    if posed:
        pitch, fold = REST_POSES[args.pose or "normal"]
        lean = tuple(float(v) for v in args.lean.split(",")) if args.lean else (0.0, 0.0)
        # Steering is about SteerPivot's local Z (engine Y), the raked axis; the
        # folds are about X. The rest pose keeps the wheels on the ground either way.
        front_fold = pose_trike(root, pitch_deg=pitch, fold_deg=fold,
                                front_fold_deg=args.front_fold, steer_deg=args.steer or 0.0,
                                extended=not args.tucked, ground=args.pose is not None,
                                lean=lean, pilot_spec=spec.pilot)
        if args.pose:
            stem += f"_{args.pose}" + ("_tucked" if args.tucked else "")
        if args.front_fold is not None:
            stem += f"_ffold{front_fold:g}"
        if args.steer is not None:
            stem += f"_lock{args.steer:g}"
        if args.lean:
            stem += f"_leanP{lean[0]:g}R{lean[1]:g}"

    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")
    if posed:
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
