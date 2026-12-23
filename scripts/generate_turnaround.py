"""Render a character turnaround / model sheet.

    blender --background --python scripts/generate_turnaround.py -- stick_figure --pose WalkCycle:8
    blender --background --python scripts/generate_turnaround.py -- output/starthing_combo.blend \
        --pose WalkCycle:8 --pose FlyingLoop:30 --engine eevee
or via tools/run_blender.ps1. Writes output/<stem>_sheet.png, one PNG per panel and
<stem>_sheet.json naming each cell.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.preview import VIEWS  # noqa: E402
from modelgen.turnaround import DEFAULT_VIEWS, build_turnaround, parse_pose  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Character turnaround sheet.")
    p.add_argument("source", help=".blend / .glb path, or a generator: stick_figure, humanoid[:preset], starthing")
    p.add_argument("--view", action="append", choices=sorted(set(VIEWS) - {"portrait"}),
                   help="turnaround views in order (repeatable; default front, three_quarter, left, back)")
    p.add_argument("--no-portrait", action="store_true")
    p.add_argument("--pose", action="append", default=[], metavar="CLIP:FRAME",
                   help="render a pose from a keyed clip, e.g. WalkCycle:8 (repeatable)")
    p.add_argument("--engine", default="workbench", choices=["workbench", "eevee"])
    p.add_argument("--res", type=int, default=1024, help="per-panel render size (square)")
    p.add_argument("--stem", help="output filename stem (default: source name)")
    p.add_argument("--subject", help="frame this object (by name) instead of the armature / largest mesh; "
                                     "an empty frames its mesh children, e.g. the Trike's Pilot")
    p.add_argument("--lod", type=int, default=0,
                   help="which level of detail to render when the source carries several (default 0)")
    p.add_argument("--out", default=str(REPO_ROOT / "output"))
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    result = build_turnaround(
        args.source,
        views=tuple(args.view) if args.view else DEFAULT_VIEWS,
        portrait=not args.no_portrait,
        poses=[parse_pose(s) for s in args.pose],
        engine=args.engine,
        resolution=args.res,
        out_dir=args.out,
        stem=args.stem,
        subject=args.subject,
        lod=args.lod,
    )
    for name, path in result.panels.items():
        print(f"[modelgen] panel {name:16s} {path}")
    for name in result.skipped:
        print(f"[modelgen] skipped {name}")
    print(f"[modelgen] wrote {result.sheet_png}")


if __name__ == "__main__":
    main()
