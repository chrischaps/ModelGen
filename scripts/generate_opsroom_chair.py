"""Generate the Cybersyn Opsroom chair, save .blend and export glTF.

Run inside Blender:
    blender --background --python scripts/generate_opsroom_chair.py -- --out output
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
from modelgen.generators.opsroom_chair import build_opsroom_chair  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the Opsroom chair and export it.")
    p.add_argument("--shell-width", type=float, default=0.82, help="outer width in metres")
    p.add_argument("--seat-height", type=float, default=0.40)
    p.add_argument("--name", default="OpsroomChair", help="object/mesh name")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    build_opsroom_chair(
        shell_width=args.shell_width, seat_height=args.seat_height, name=args.name
    )

    stem = args.name.lower()
    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
