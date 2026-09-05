"""Generate Opsroom wall panels, save .blend and export glTF per panel.

Run inside Blender:
    blender --background --python scripts/generate_opsroom_panels.py -- --panel vsm_panel
    blender --background --python scripts/generate_opsroom_panels.py -- --panel all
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
from modelgen.generators.opsroom_panels import PANEL_BUILDERS  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Opsroom wall panels and export them.")
    p.add_argument("--panel", default="all",
                   choices=["all", *PANEL_BUILDERS], help="which panel (default all)")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="output directory")
    p.add_argument("--glb", action="store_true", help="export .glb instead of .gltf+.bin")
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    keys = list(PANEL_BUILDERS) if args.panel == "all" else [args.panel]
    for key in keys:
        reset_scene()
        PANEL_BUILDERS[key]()
        stem = f"opsroom_panel_{key}"
        blend = save_blend(out / f"{stem}.blend")
        gltf = export_gltf(out / f"{stem}.gltf", glb=args.glb)
        print(f"[modelgen] wrote {blend}")
        print(f"[modelgen] wrote {gltf}")


if __name__ == "__main__":
    main()
