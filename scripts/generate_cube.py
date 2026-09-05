"""Generate a cube, save it as .blend and export it as glTF.

Run inside Blender:
    blender --background --python scripts/generate_cube.py -- --size 2 --out output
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
from modelgen.generators.cube import build_cube  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a cube and export it.")
    p.add_argument("--size", type=float, default=2.0, help="edge length (default 2.0)")
    p.add_argument("--name", default="Cube", help="object/mesh name")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export a single .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    build_cube(size=args.size, name=args.name)

    stem = args.name.lower()
    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
