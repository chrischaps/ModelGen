"""Build the harbour kit: eight pieces on one sheet, laid out as an island quay.

    blender --background --python scripts/generate_quay.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modelgen.generators.quay import ISLAND, SEA, build_quay, quay_forms  # noqa: E402
from modelgen.kit import gaps  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Build the harbour kit.")
    p.add_argument("--texture-size", type=int, default=1024)
    p.add_argument("--out", default=str(REPO_ROOT / "output"))
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    reset_scene()
    forms = quay_forms()
    for name, form in forms.items():
        print(f"[modelgen] {name}: {form.triangles} triangles {'; '.join(form.problems())}")
    open_ = gaps(forms, ISLAND, above=SEA)
    for gap in open_:
        print(f"[modelgen] gap: {gap}")
    made = build_quay(args.out, size=args.texture_size)
    print("[modelgen] " + made.report.summary().replace("\n", "\n[modelgen] "))
    print(f"[modelgen] {len(ISLAND)} places, {sum(forms[p.piece].triangles for p in ISLAND)} triangles in all")
    if open_ or not made.report.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
