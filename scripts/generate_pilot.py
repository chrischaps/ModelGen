"""Generate the seated pilot figure on its own (it normally rides inside the
Trike pod — see scripts/generate_trike.py) and export it.

Run inside Blender:
    blender --background --python scripts/generate_pilot.py -- --glb --out output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.export import export_gltf, save_blend  # noqa: E402
from modelgen.generators.pilot import PilotSpec, build_pilot, pilot_reach  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Generate the seated Trike pilot.")
    p.add_argument("--name", default="Pilot")
    p.add_argument("--out", default=str(REPO_ROOT / "output"))
    p.add_argument("--glb", action="store_true")
    args = p.parse_args(argv)

    reset_scene()
    spec = PilotSpec()
    build_pilot(spec)
    print(f"[modelgen] pilot reach {pilot_reach(spec):.3f} m of {spec.seat_radius} m pod")
    out = Path(args.out)
    print(f"[modelgen] wrote {save_blend(out / f'{args.name}.blend')}")
    print(f"[modelgen] wrote {export_gltf(out / f'{args.name}.gltf', glb=args.glb)}")


if __name__ == "__main__":
    main()
