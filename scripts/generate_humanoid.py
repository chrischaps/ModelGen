"""Build a game-ready humanoid: modelled, rigged, unwrapped, baked, with levels
of detail and clips. Saves a .blend, exports a .glb and checks the file.

Run inside Blender:
    blender --background --python scripts/generate_humanoid.py -- --preset default --out output
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.animation import build_clip_set, set_playback  # noqa: E402
from modelgen.animations.breathing_idle import build_breathing_idle  # noqa: E402
from modelgen.animations.walk_cycle import build_walk_cycle  # noqa: E402
from modelgen.export import export_levels, save_blend  # noqa: E402
from modelgen.gamecheck import check_character  # noqa: E402
from modelgen.generators.humanoid import PRESETS, build_game_humanoid, humanoid_preset  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a game-ready humanoid character.")
    p.add_argument("--preset", default="default", choices=sorted(PRESETS), help="which character")
    p.add_argument("--name", default=None, help="object / file name (default: the preset's)")
    p.add_argument("--height", type=float, default=None, help="override the preset's height in metres")
    p.add_argument("--texture-size", type=int, default=2048, help="atlas size in pixels (power of two)")
    p.add_argument("--lods", type=int, default=3, choices=(1, 2, 3), help="levels of detail to keep")
    p.add_argument("--no-bake", action="store_true", help="skip the atlas; keep a material per region")
    p.add_argument("--no-clips", action="store_true", help="skip the idle and walk clips")
    p.add_argument("--max-triangles", type=int, default=15000, help="budget for the most detailed mesh")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)
    spec = humanoid_preset(args.preset)
    if args.height:
        spec = dataclasses.replace(spec, height=args.height)
    name = args.name or ("Humanoid" if args.preset == "default" else args.preset.title().replace("_", ""))
    stem = name.lower()

    reset_scene()
    character = build_game_humanoid(spec, name, textures_dir=None if args.no_bake else out / f"{stem}_textures",
                                    texture_size=args.texture_size, lods=args.lods)
    clips = []
    if not args.no_clips:
        arm = character.armature
        clips = build_clip_set(arm, [("idle", lambda: build_breathing_idle(arm)),
                                     ("walk", lambda: build_walk_cycle(arm))], layered=True)
        first = clips[0][1]
        set_playback(int(first.frame_range[0]), int(first.frame_range[1]) - 1)

    blend = save_blend(out / f"{stem}.blend")
    kwargs = {"animation_mode": "ACTIONS", "sampled": False} if clips else {}
    levels = export_levels(out / f"{stem}.glb", character.lods, **kwargs)
    print(f"[modelgen] wrote {blend}")
    ok = True
    for glb in levels:
        print(f"[modelgen] wrote {glb}")
        report = check_character(glb, max_triangles=args.max_triangles, require_textures=not args.no_bake,
                                 max_materials=1 if not args.no_bake else 16,
                                 require_clips=tuple(action.name for _label, action in clips))
        print("[modelgen] " + report.summary().replace("\n", "\n[modelgen] "))
        ok = ok and report.ok
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()