"""Generate the Opsroom's hexagonal shell, save .blend and export glTF.

Run inside Blender:
    blender --background --python scripts/generate_opsroom_shell.py -- --out output
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.opsroom_shell import build_opsroom_shell  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the Opsroom shell and export it.")
    p.add_argument("--across-flats", type=float, default=10.0, help="room width in metres")
    p.add_argument("--height", type=float, default=3.2)
    p.add_argument("--no-ceiling", action="store_true", help="omit ceiling and downlights")
    p.add_argument("--name", default="OpsroomShell")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    build_opsroom_shell(
        across_flats=args.across_flats,
        height=args.height,
        include_ceiling=not args.no_ceiling,
        name=args.name,
    )

    stem = args.name.lower()
    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
