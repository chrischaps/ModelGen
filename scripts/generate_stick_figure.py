"""Box-model a stick figure, save it as .blend and export it as glTF.

Run inside Blender:
    blender --background --python scripts/generate_stick_figure.py -- --rig --all --out output
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.animation import build_clip_set, set_playback  # noqa: E402
from modelgen.animations.breathing_idle import build_breathing_idle  # noqa: E402
from modelgen.animations.flying_loop import build_flying_loop  # noqa: E402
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
    p = argparse.ArgumentParser(description="Box-model a stick figure and export it.")
    p.add_argument("--height", type=float, default=1.8, help="figure height (default 1.8)")
    p.add_argument("--limb-thickness", type=float, default=0.15, help="limb girth (default 0.15)")
    p.add_argument("--head-size", type=float, default=0.34, help="head diameter (default 0.34)")
    p.add_argument("--subdiv", type=int, default=2, help="subdivision levels (default 2)")
    p.add_argument("--name", default="StickFigure", help="object/mesh name")
    p.add_argument("--rig", action="store_true", help="add a humanoid armature (auto weights)")
    p.add_argument("--idle", action="store_true", help="with --rig: key a looping breathing idle")
    p.add_argument("--fly", action="store_true", help="with --rig: key a looping Superman hover")
    p.add_argument("--walk", action="store_true", help="with --rig: key a looping walk cycle")
    p.add_argument("--all", action="store_true", help="with --rig: idle + walk + fly, each on its own track")
    p.add_argument("--root-motion", action="store_true", help="with --walk: travel on the root bone")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    obj = build_stick_figure(
        height=args.height,
        limb_thickness=args.limb_thickness,
        head_size=args.head_size,
        subdiv_levels=args.subdiv,
        name=args.name,
    )
    stem = args.name.lower()
    export_kwargs = {}
    clips_wanted = args.idle or args.fly or args.walk or args.all
    if args.rig:
        proportions = stick_figure_proportions(args.height, args.limb_thickness, args.head_size)
        arm = rig_humanoid(obj, stick_figure_joints(proportions))
        builders = [
            ("idle", lambda: build_breathing_idle(arm)),
            ("walk_rm" if args.root_motion else "walk", lambda: build_walk_cycle(arm, root_motion=args.root_motion)),
            ("fly", lambda: build_flying_loop(arm)),
        ]
        on = (args.idle or args.all, args.walk or args.all, args.fly or args.all)
        builders = [b for b, flag in zip(builders, on) if flag]
        # Several clips in one file: each on its own NLA track, exported as
        # separate sparse animations (sampling would bake every bone into each).
        clips = build_clip_set(arm, builders, layered=len(builders) > 1)
        stem += "".join(f"_{label}" for label, _ in clips)
        if len(clips) > 1:
            export_kwargs = {"animation_mode": "ACTIONS", "sampled": False}
            first = clips[0][1]
            set_playback(int(first.frame_range[0]), int(first.frame_range[1]) - 1)
    elif clips_wanted:
        raise SystemExit("--idle/--fly/--walk/--all need --rig: clips are keyed on the armature")

    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb, **export_kwargs)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
