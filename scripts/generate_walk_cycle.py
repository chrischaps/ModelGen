"""Add a walk cycle to a rigged humanoid and export it.

Two ways to run it, mirroring how the steps compose:

  * fresh: box-model + rig the stick figure, then animate it
        blender --background --python scripts/generate_walk_cycle.py -- --out output
  * on an existing rig: open any .blend holding an armature with the humanoid bone
    names (root, hips/spine/chest/neck/head, upper_arm/forearm/hand .R/.L,
    thigh/shin/foot .R/.L) and animate that
        ... -- --blend output/stickfigure.blend --armature StickFigureRig

or via tools/run_blender.ps1. By default the figure walks in place; ``--root-motion``
makes the ``root`` bone travel one stride (+Y) per cycle instead, for engines that
drive the character from the clip.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from modelgen.animations.walk_cycle import build_walk_cycle  # noqa: E402
from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.stick_figure import (  # noqa: E402
    build_stick_figure,
    stick_figure_joints,
    stick_figure_proportions,
)
from modelgen.rigging import rig_humanoid  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Key a looping walk cycle on a humanoid rig.")
    p.add_argument("--blend", help="existing .blend to animate (default: build a stick figure)")
    p.add_argument("--armature", help="armature object name (default: the only armature)")
    p.add_argument("--height", type=float, default=1.8, help="figure height when building")
    p.add_argument("--frames", type=int, default=32, help="frames per cycle = two steps (default 32)")
    p.add_argument("--fps", type=int, default=24, help="playback rate (default 24)")
    p.add_argument("--samples", type=int, default=8, help="poses blocked per cycle (default 8)")
    p.add_argument("--stride", type=float, default=None, help="metres per cycle (default: from the legs)")
    p.add_argument("--root-motion", action="store_true", help="travel on the root bone instead of walking in place")
    p.add_argument("--intensity", type=float, default=1.0, help="swing scale; 0 = standing")
    p.add_argument("--lead", default="R", choices=["R", "L"], help="foot that strikes at frame 1 (default R)")
    p.add_argument("--name", default="WalkCycle", help="action name")
    p.add_argument("--stem", default=None, help="output file stem (default stickfigure_walk[_rm])")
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
    stem = args.stem or ("stickfigure_walk_rm" if args.root_motion else "stickfigure_walk")

    if args.blend:
        bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
        arm = find_armature(args.armature)
    else:
        reset_scene()
        obj = build_stick_figure(height=args.height)
        arm = rig_humanoid(obj, stick_figure_joints(stick_figure_proportions(args.height)))

    action = build_walk_cycle(
        arm, frames=args.frames, fps=args.fps, samples=args.samples,
        stride_length=args.stride, root_motion=args.root_motion,
        intensity=args.intensity, lead_side=args.lead, name=args.name,
    )
    travel = f"{action['stride_length']:.3f} m/cycle on root" if args.root_motion else "in place"
    print(f"[modelgen] keyed {action.name} on {arm.name}: {args.frames} frames @ {args.fps} fps, {travel}")

    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
