"""Add a breathing idle to a rigged humanoid and export it.

Two ways to run it, mirroring how the steps compose:

  * fresh: box-model + rig the stick figure, then animate it
        blender --background --python scripts/generate_breathing_idle.py -- --out output
  * on an existing rig: open any .blend holding an armature with the humanoid bone
    names (hips/spine/chest/neck/head/shoulder.R/.L) and animate that
        ... -- --blend output/stickfigure.blend --armature StickFigureRig

or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from modelgen.animations.breathing_idle import build_breathing_idle  # noqa: E402
from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.stick_figure import (  # noqa: E402
    build_stick_figure,
    stick_figure_joints,
    stick_figure_proportions,
)
from modelgen.rigging import rig_humanoid  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Animate a breathing idle on a humanoid rig.")
    p.add_argument("--blend", help="existing .blend to animate (default: build a stick figure)")
    p.add_argument("--armature", help="armature object name (default: the only armature)")
    p.add_argument("--height", type=float, default=1.8, help="figure height when building")
    p.add_argument("--frames", type=int, default=96, help="frames per breath (default 96)")
    p.add_argument("--fps", type=int, default=24, help="playback rate (default 24)")
    p.add_argument("--depth", type=float, default=1.0, help="breath intensity (default 1.0)")
    p.add_argument("--name", default="BreathingIdle", help="action name")
    p.add_argument("--stem", default="stickfigure_idle", help="output file stem")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def find_armature(name: str | None):
    if name:
        return bpy.data.objects[name]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise SystemExit(f"expected exactly one armature, found {[a.name for a in arms]}; use --armature")
    return arms[0]


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    if args.blend:
        bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
        arm = find_armature(args.armature)
    else:
        reset_scene()
        obj = build_stick_figure(height=args.height)
        arm = rig_humanoid(obj, stick_figure_joints(stick_figure_proportions(args.height)))

    action = build_breathing_idle(
        arm, frames=args.frames, fps=args.fps, depth=args.depth, name=args.name
    )
    print(f"[modelgen] keyed {action.name} on {arm.name}: {args.frames} frames @ {args.fps} fps")

    blend = save_blend(out / f"{args.stem}.blend")
    gltf = export_gltf(out / f"{args.stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
