"""Build the storm lantern: three levels, one atlas, a checked .glb and a Flint prefab.

    blender --background --python scripts/generate_lantern.py -- --out output
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.generators.lantern import LanternSpec, build_lantern  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Build the storm lantern.")
    p.add_argument("--wear", type=float, default=LanternSpec.wear, help="0 new .. 1 a working life")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--texture-size", type=int, default=512)
    p.add_argument("--name", default="Lantern")
    p.add_argument("--out", default=str(REPO_ROOT / "output"))
    args = p.parse_args(argv)
    reset_scene()
    made = build_lantern(args.out, LanternSpec(scale=args.scale, wear=args.wear), args.name, size=args.texture_size)
    print("[modelgen] " + made.report.summary().replace("\n", "\n[modelgen] "))
    print(f"[modelgen] levels hand over at {', '.join(f'{d:.1f} m' for d in made.switches)}")
    print(f"[modelgen] wrote {made.glb} and {made.prefab}")
    if not made.report.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
