"""Render the generated Opsroom chair next to the community STL recreation.

Calibration only: the reference mesh is imported, framed alongside our build,
rendered from a few views, and the script exits WITHOUT saving or exporting
anything — the STL must never ship as our geometry (see CLAUDE.md / plan).

Run inside Blender:
    blender --background --python scripts/compare_chair_reference.py -- --out output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.generators.opsroom_chair import build_opsroom_chair  # noqa: E402
from modelgen.preview import (  # noqa: E402
    character_bounds,
    frame_view,
    render_view,
    setup_studio,
    union_bounds,
)
from modelgen.reference import import_reference  # noqa: E402
from modelgen.scene import reset_scene, select_only  # noqa: E402

VIEWS = ("front", "left", "three_quarter", "top")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chair vs. STL reference comparison renders.")
    p.add_argument("--stl", default=str(REPO_ROOT / "reference" / "CyberSyn_seat.stl"))
    p.add_argument("--ref-height", type=float, default=None,
                   help="rescale the reference to this height in metres (STL units are unknown)")
    p.add_argument("--out", default=str(REPO_ROOT / "output"), help="render directory")
    p.add_argument("--res", type=int, default=1024)
    return p.parse_args(argv)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = Path(args.out)

    reset_scene()
    ref = import_reference(args.stl, scale_to_height=args.ref_height)
    ref.rotation_euler.z = 3.14159265  # the STL faces -Y; match our +Y convention
    chair = build_opsroom_chair()

    # Reference on the left (-X), our chair on the right (+X), both on the floor.
    gap = 0.15
    rb, cb = character_bounds(ref), character_bounds(chair)
    ref.location.x = -(rb.size.x / 2 + gap / 2)
    chair.location.x = cb.size.x / 2 + gap / 2
    select_only(ref)

    setup_studio()
    both = union_bounds(character_bounds(ref), character_bounds(chair))
    for view in VIEWS:
        cam = frame_view(chair, view, bounds=both, margin=0.15)
        path = render_view(cam, out / f"chair_compare_{view}.png",
                           resolution=(args.res, args.res))
        print(f"[modelgen] wrote {path}")
    # Deliberately no save_blend/export_gltf: the reference never persists.


if __name__ == "__main__":
    main()
