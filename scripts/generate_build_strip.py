"""Record a generator's build and lay chosen steps side by side — the modelling
session as one picture.

    blender --background --python scripts/generate_build_strip.py -- stick_figure
    ... -- rim --view right --steps 0,2,3,5,7,9
    ... -- stick_figure --list            # just print the recorded verbs

or via tools/run_blender.ps1. Writes output/<thing>_build_strip.png (Workbench),
the .blend holding every placed step, and <thing>_build_steps.txt (the verb log).
Steps default to the ones that grew the mesh plus the last, thinned to --max.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mathutils import Vector  # noqa: E402

from modelgen.export import save_blend  # noqa: E402
from modelgen.history import BuildHistory  # noqa: E402
from modelgen.preview import VIEWS, character_bounds, frame_view, render_view, setup_studio, union_bounds  # noqa: E402
from modelgen.scene import reset_scene, select_only  # noqa: E402

import bpy  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record a generator's build as a strip of steps.")
    p.add_argument("generator", help="module under modelgen/generators exposing build_<name>(), e.g. stick_figure")
    p.add_argument("--steps", help="comma-separated step indices (default: an automatic pick)")
    p.add_argument("--max", type=int, default=8, help="most steps in an automatic pick (default 8)")
    p.add_argument("--view", default="front", choices=sorted(VIEWS), help="camera direction (default front)")
    p.add_argument("--gap", type=float, default=0.25, help="space between steps, as a fraction of the widest")
    p.add_argument("--highlight", default="new", choices=["new", "selected", "none"])
    p.add_argument("--list", action="store_true", help="print the verb log and stop")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    return p.parse_args(argv)


def auto_steps(history: BuildHistory, limit: int) -> list[int]:
    """Steps that grew the mesh (more faces than the step before), always
    ending on the finished model, thinned evenly to ``limit``."""
    grew = [s.index for s in history.steps
            if s.index == 0 or len(s.mesh.polygons) > len(history[s.index - 1].mesh.polygons)]
    last = len(history) - 1
    if last not in grew:
        grew.append(last)
    if len(grew) <= limit:
        return grew
    keep = [grew[round(k * (len(grew) - 1) / (limit - 1))] for k in range(limit)]
    return list(dict.fromkeys(keep))


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)
    module = importlib.import_module(f"modelgen.generators.{args.generator}")
    build = getattr(module, f"build_{args.generator}")

    reset_scene()
    with BuildHistory().record(module) as history:
        model = build()
    log = history.summary()
    print(log)
    if args.list:
        return
    (out / f"{args.generator}_build_steps.txt").parent.mkdir(parents=True, exist_ok=True)
    (out / f"{args.generator}_build_steps.txt").write_text(log + "\n")

    steps = [int(s) for s in args.steps.split(",")] if args.steps else auto_steps(history, args.max)
    select_only(model)
    bpy.ops.object.delete()  # the strip shows the recorded steps, not the live model

    # Lay the steps out across the view, left to right, each spaced by the
    # widest step so nothing overlaps.
    view = Vector(VIEWS[args.view])
    across = Vector((0, 0, 1)).cross(view) if abs(view.z) < 0.99 else Vector((1, 0, 0))
    across.normalize()
    placed = [history.place(i, highlight=args.highlight) for i in steps]
    bpy.context.view_layer.update()
    width = max(max(abs(b.size.dot(across)), 1e-3) for b in map(character_bounds, placed))
    for k, obj in enumerate(placed):
        obj.location = across * (k * width * (1.0 + args.gap))
    bpy.context.view_layer.update()

    bounds = union_bounds(*map(character_bounds, placed))
    setup_studio(transparent=False)
    cam = frame_view(placed[0], args.view, bounds=bounds, margin=0.08)
    aspect = max(1.0, len(placed) * (1.0 + args.gap) / 1.6)
    res = (min(4096, int(1024 * aspect)), 1024)
    cam.data.ortho_scale = max(abs(bounds.size.dot(across)), bounds.size.z * res[0] / res[1]) * 1.08
    png = render_view(cam, out / f"{args.generator}_build_strip.png", resolution=res)
    blend = save_blend(out / f"{args.generator}_build_strip.blend")
    print(f"[modelgen] steps {steps}")
    print(f"[modelgen] wrote {png}")
    print(f"[modelgen] wrote {blend}")


if __name__ == "__main__":
    main()
