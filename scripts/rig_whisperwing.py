"""Import whisperwing.glb, attach the humanoid rig (+ wings and tail), key clips.

Run inside Blender:
    blender --background --python scripts/rig_whisperwing.py -- --all --out output
or via tools/run_blender.ps1.

Body clips (--idle / --walk / --fly, or --all) each go to their own NLA track and
export as separate glTF animations, exactly like rig_starthing.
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
from modelgen.characters.whisperwing import rig_whisperwing, whisperwing_profile  # noqa: E402
from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.whisperwing import build_whisperwing  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rig the whisperwing model.")
    p.add_argument("--glb", default=str(REPO_ROOT / "whisperwing.glb"), help="source .glb")
    p.add_argument("--name", default="Whisperwing", help="object/mesh name")
    p.add_argument("--idle", action="store_true", help="key a looping breathing idle")
    p.add_argument("--walk", action="store_true", help="key a looping walk cycle")
    p.add_argument("--fly", action="store_true", help="key a looping Superman hover")
    p.add_argument("--all", action="store_true", help="idle + walk + fly, each on its own track")
    p.add_argument("--root-motion", action="store_true", help="with --walk: travel on the root bone")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--binary", action="store_true", help="export a single .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    obj = build_whisperwing(args.glb, name=args.name)
    joints, _ = whisperwing_profile(obj)
    for k, v in joints.items():
        print(f"[modelgen] joint {k:14s} ({v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f})")
    arm = rig_whisperwing(obj)

    builders = [
        ("idle", lambda: build_breathing_idle(arm)),
        ("walk_rm" if args.root_motion else "walk", lambda: build_walk_cycle(arm, root_motion=args.root_motion)),
        ("fly", lambda: build_flying_loop(arm)),
    ]
    on = (args.idle or args.all, args.walk or args.all, args.fly or args.all)
    builders = [b for b, flag in zip(builders, on) if flag]
    layered = len(builders) > 1
    bodies = build_clip_set(arm, builders, layered=layered)

    export_kwargs = {}
    if layered:  # separate, sparse animations (sampling would bake every bone into each)
        export_kwargs = {"animation_mode": "ACTIONS", "sampled": False}
    if bodies:  # the timeline stays on the first body clip
        first = bodies[0][1]
        set_playback(int(first.frame_range[0]), int(first.frame_range[1]) - 1)

    stem = args.name.lower() + "_rigged" + "".join(f"_{label}" for label, _ in bodies)
    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.binary, **export_kwargs)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
