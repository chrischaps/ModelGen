"""Build Queen Anne's Revenge, at one to one: thirty metres of her on deck and forty-three from keel to truck.

    blender --background --python scripts/generate_queen_annes_revenge.py
    blender --background --python scripts/generate_queen_annes_revenge.py -- --clashes     # move everything, and say what hits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.generators.queen_annes_revenge import MEANT_TO_MEET, build_queen_annes_revenge, queen  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Build Queen Anne's Revenge.")
    p.add_argument("--texture-size", type=int, default=2048)
    p.add_argument("--out", default=str(REPO_ROOT / "output"))
    p.add_argument("--clashes", action="store_true", help="only move each part through its travel and say what it runs into")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    reset_scene()
    if args.clashes:
        found = queen().clashes(ignore=MEANT_TO_MEET)
        for clash in found:
            print(f"[modelgen] {clash}")
        print(f"[modelgen] {len(found)} clashes")
        raise SystemExit(1 if found else 0)
    made = build_queen_annes_revenge(args.out, size=args.texture_size)
    print("[modelgen] " + made.report.summary().replace("\n", "\n[modelgen] "))
    for path in (*made.files, made.prefab):
        print(f"[modelgen] {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if not made.report.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
