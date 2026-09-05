"""Render the cinematic Opsroom orbit: probe stills or the full loopable video.

Run inside Blender via tools/run_blender.ps1:
    # probe three angles at low cost, printing per-frame timings:
    ... scripts/render_opsroom_film.py -- --frame 1 --frame 120 --frame 240 --samples 128
    # the full 15s render (resumable — rerun after a crash to continue):
    ... scripts/render_opsroom_film.py -- --video
    # re-encode existing frames only:
    ... scripts/render_opsroom_film.py -- --encode-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from modelgen.film import (  # noqa: E402
    encode_mp4,
    enrich_for_film,
    film_look,
    light_for_film,
    orbit_rig,
    render_frames,
    setup_cycles,
)
from modelgen.generators.opsroom import build_opsroom  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cinematic Opsroom orbit render.")
    p.add_argument("--frame", type=int, action="append", default=[],
                   help="probe: render just this frame (repeatable)")
    p.add_argument("--video", action="store_true", help="render all frames + encode")
    p.add_argument("--encode-only", action="store_true",
                   help="skip rendering; encode existing frames")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--engine", choices=["cycles", "eevee"], default="cycles")
    p.add_argument("--cpu", action="store_true", help="force CPU rendering")
    p.add_argument("--out", default=str(REPO_ROOT / "output" / "film"))
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)
    frames = round(args.seconds * args.fps)
    res_x, res_y = (int(v) for v in args.res.lower().split("x"))

    if args.encode_only:
        mp4 = encode_mp4(out, out.parent / "opsroom_orbit.mp4", fps=args.fps)
        print(f"[modelgen] wrote {mp4}")
        return

    reset_scene()
    build_opsroom()
    enrich_for_film()
    light_for_film()
    if args.engine == "cycles":
        device = setup_cycles(samples=args.samples, use_gpu=not args.cpu)
        print(f"[modelgen] cycles device: {device}")
    else:
        try:
            bpy.context.scene.render.engine = "BLENDER_EEVEE"
        except TypeError:
            bpy.context.scene.render.engine = "BLENDER_EEVEE_NEXT"
    film_look()
    orbit_rig(frames=frames)

    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = res_x, res_y
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps

    if args.frame:
        scene.render.image_settings.file_format = "PNG"
        scene.render.film_transparent = False
        times = []
        for f in args.frame:
            t0 = time.perf_counter()
            scene.frame_set(f)
            path = out / f"probe_f{f:04d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            dt = time.perf_counter() - t0
            times.append(dt)
            print(f"[modelgen] probe frame {f}: {dt:.1f}s -> {path}")
        if len(times) > 1:
            # First frame pays kernel compile; later frames predict the run.
            steady = sum(times[1:]) / len(times[1:])
            print(f"[modelgen] projected full render: "
                  f"{steady * frames / 3600:.1f} h ({steady:.1f}s/frame x {frames})")

    if args.video:
        stats = render_frames(out, start=1, end=frames)
        print(f"[modelgen] rendered {stats['rendered']} skipped {stats['skipped']} "
              f"({stats['seconds_per_frame']:.1f}s/frame)")
        mp4 = encode_mp4(out, out.parent / "opsroom_orbit.mp4", fps=args.fps)
        print(f"[modelgen] wrote {mp4}")


if __name__ == "__main__":
    main()
