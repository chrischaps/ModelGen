"""Import output/starthing.glb, attach the humanoid rig (+ star arms), key clips.

Run inside Blender:
    blender --background --python scripts/rig_starthing.py -- --all --star cower --out output
    blender --background --python scripts/rig_starthing.py -- --combo   # everything, one file
or via tools/run_blender.ps1.

Body clips (--idle / --walk / --fly, or --all) and a star clip (--star) may be
combined: each is pushed down to its own NLA track and exported as a separate
glTF animation. A single body + star pair can be baked into one with
--bake-layers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.animation import build_clip_set, push_down, set_playback  # noqa: E402
from modelgen.animations.breathing_idle import build_breathing_idle  # noqa: E402
from modelgen.animations.flying_loop import build_flying_loop  # noqa: E402
from modelgen.animations.star_bones import StarBones  # noqa: E402
from modelgen.animations.star_breathing_idle import build_star_breathing_idle  # noqa: E402
from modelgen.animations.star_cower import build_star_cower, build_star_cower_in  # noqa: E402
from modelgen.animations.star_point import build_star_point  # noqa: E402
from modelgen.animations.star_ride import build_star_ride, build_star_ride_in  # noqa: E402
from modelgen.animations.star_shrug import build_star_shrug  # noqa: E402
from modelgen.animations.star_wave import build_star_wave  # noqa: E402
from modelgen.animations.walk_cycle import build_walk_cycle  # noqa: E402
from modelgen.characters.starthing import rig_starthing, starthing_fly_adjust, starthing_profile  # noqa: E402
from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.starthing import build_starthing  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402

STAR_CLIPS = {
    "idle": build_star_breathing_idle,
    "wave": build_star_wave,
    "shrug": build_star_shrug,
    "point": build_star_point,
    "cower": build_star_cower,
    "cower_in": lambda arm, frames=None, **kw: build_star_cower_in(arm, **kw),  # transitions keep their own length
    "cower_out": lambda arm, frames=None, **kw: build_star_cower_in(arm, reverse=True, **kw),
    "ride": build_star_ride,
    "ride_in": lambda arm, frames=None, **kw: build_star_ride_in(arm, **kw),
    "ride_out": lambda arm, frames=None, **kw: build_star_ride_in(arm, reverse=True, **kw),
}
# Star loops take the length of the body clip they are meant to play over, so
# the two close on the same frame (ride's bumps must land on the walk's steps).
# Anything unlisted pairs with the idle, else the longest body clip present.
STAR_PAIRS = {"ride": ("walk", "walk_rm")}


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rig the starthing model.")
    p.add_argument("--glb", default=str(REPO_ROOT / "output" / "starthing.glb"), help="source .glb")
    p.add_argument("--name", default="Starthing", help="object/mesh name")
    p.add_argument("--idle", action="store_true", help="key a looping breathing idle")
    p.add_argument("--fly", action="store_true", help="key a looping Superman hover")
    p.add_argument("--walk", action="store_true", help="key a looping walk cycle")
    p.add_argument("--all", action="store_true", help="idle + walk + fly, each on its own track")
    p.add_argument("--root-motion", action="store_true", help="with --walk: travel on the root bone")
    p.add_argument("--star", action="append", choices=sorted(STAR_CLIPS) + ["all"], default=[],
                   help="key a star clip on its own layer (repeatable; 'all' for every one)")
    p.add_argument("--combo", action="store_true", help="--all plus every star clip: one file with everything")
    p.add_argument("--bake-layers", action="store_true", help="bake body + star into one animation")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--binary", action="store_true", help="export a single .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    obj = build_starthing(args.glb, name=args.name)
    joints, bones = starthing_profile(obj)
    for k, v in joints.items():
        print(f"[modelgen] joint {k:14s} ({v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f})")
    arm = rig_starthing(obj)

    # Body clips, in a fixed order. When more than one clip ships in the file,
    # every clip goes to its own NLA track so they coexist and export separately.
    # With a star layer, the star bones are handed over to it.
    builders = [
        ("idle", lambda: build_breathing_idle(arm)),
        ("walk_rm" if args.root_motion else "walk", lambda: build_walk_cycle(arm, root_motion=args.root_motion)),
        ("fly", lambda: build_flying_loop(arm, adjust=starthing_fly_adjust)),
    ]
    every = args.all or args.combo
    on = (args.idle or every, args.walk or every, args.fly or every)
    builders = [b for b, flag in zip(builders, on) if flag]
    stars = list(STAR_CLIPS) if args.combo or "all" in args.star else list(dict.fromkeys(args.star))
    layered = len(builders) + len(stars) > 1
    bodies = build_clip_set(arm, builders, layered=layered, hand_over=StarBones().all() if stars else ())

    stem = args.name.lower() + ("_combo" if args.combo else "_rigged" + "".join(f"_{label}" for label, _ in bodies))
    export_kwargs = {}
    if layered:  # separate, sparse animations (sampling would bake every bone into each)
        export_kwargs = {"animation_mode": "ACTIONS", "sampled": False}
    if stars:
        bake = bool(args.bake_layers and len(bodies) == 1 and len(stars) == 1)
        lengths = {label: int(b.frame_range[1] - b.frame_range[0]) for label, b in bodies}
        for clip in stars:
            # Same length as its body clip so the two loops close on the same frame
            # (a shorter star strip would hold its last pose for the remainder).
            star_kwargs = {"set_scene_range": not bodies}
            if bodies:
                wanted = [lengths[l] for l in STAR_PAIRS.get(clip, ("idle",)) if l in lengths]
                star_kwargs["frames"] = wanted[0] if wanted else max(lengths.values())
            star = STAR_CLIPS[clip](arm, **star_kwargs)
            push_down(arm, star, blend="COMBINE" if bake else "REPLACE")
        if bake:  # one animation: the exporter bakes the COMBINE stack
            export_kwargs = {"animation_mode": "NLA_TRACKS"}
        if not args.combo:
            stem += "_star_" + "_".join(stars) + ("_baked" if bake else "")
    if bodies:  # the timeline stays on the first body clip
        first = bodies[0][1]
        set_playback(int(first.frame_range[0]), int(first.frame_range[1]) - 1)

    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.binary, **export_kwargs)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
