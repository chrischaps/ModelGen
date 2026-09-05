"""Generate the full Cybersyn Opsroom, save .blend, export glTF, and optionally
render interior stills from the surviving photo's viewpoint.

Run inside Blender:
    blender --background --python scripts/generate_opsroom.py -- --glb --stills
or via tools/run_blender.ps1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.opsroom import build_opsroom  # noqa: E402
from modelgen.preview import interior_view, render_view, setup_studio  # noqa: E402
from modelgen.scene import ensure_object_mode, reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the Opsroom and export it.")
    p.add_argument("--chairs", type=int, default=7)
    p.add_argument("--no-ceiling", action="store_true")
    p.add_argument("--stills", action="store_true",
                   help="also render EEVEE interior views into <out>")
    p.add_argument("--name", default="Opsroom")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def _light(location, energy: float, size: float = 0.5) -> None:
    bpy.ops.object.light_add(type="POINT", location=location)
    lamp = bpy.context.active_object
    lamp.data.energy = energy
    lamp.data.shadow_soft_size = size
    lamp.data.color = (1.0, 0.94, 0.86)  # gently warm, like the downlights


def _render_stills(out: Path, res: int = 1280) -> None:
    """Two interior views: the photo's own vantage (from the rear, looking at
    the boards on the front wall) and a reverse angle over the screen wall."""
    setup_studio(engine="EEVEE", transparent=False)
    ensure_object_mode()
    for x, y in ((0.0, 0.0), (2.2, 2.2), (-2.2, 2.2), (0.0, -2.8)):
        _light((x, y, 2.9), energy=160.0)
    shots = {
        "photo_angle": ((0.0, -3.9, 1.75), (0.0, 3.0, 1.3)),
        "reverse_angle": ((1.8, 3.6, 1.9), (-1.2, -2.5, 0.9)),
    }
    for stem, (loc, target) in shots.items():
        cam = interior_view(loc, target, lens=17.0)
        path = render_view(cam, out / f"opsroom_{stem}.png", resolution=(res, res * 9 // 16))
        print(f"[modelgen] wrote {path}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    build_opsroom(
        chairs=args.chairs,
        include_ceiling=not args.no_ceiling,
        name=args.name,
    )

    stem = args.name.lower()
    blend = save_blend(out / f"{stem}.blend")
    gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
    print(f"[modelgen] wrote {blend}")
    print(f"[modelgen] wrote {gltf}")

    if args.stills:
        _render_stills(out)


if __name__ == "__main__":
    main()
