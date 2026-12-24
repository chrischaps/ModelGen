"""Build the lighthouse keeper, or look at him part-way.

    blender --background --python scripts/generate_keeper.py -- --stage clay [--detail 1] [--wire]
    blender --background --python scripts/generate_keeper.py -- --stage flex
    blender --background --python scripts/generate_keeper.py -- [--texture-size 1024]
    blender --background --python scripts/generate_keeper.py -- --recipe ~/ModelGen/characters/nan.toml     # somebody from tools/creator.py

``clay`` draws the form in flat colours; ``flex`` puts it through its range of motion,
prints the measurements and draws every trial; ``clips`` draws the moving poses. With no
stage it paints, bakes, rigs, animates, exports and checks him.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402

from modelgen.acting import range_of_motion  # noqa: E402
from modelgen.animations.keeper_clips import CLIPS  # noqa: E402
from modelgen.flex import FAR, Limits, flex  # noqa: E402
from modelgen.generators import keeper as K  # noqa: E402
from modelgen.generators.lantern import LanternSpec  # noqa: E402
from modelgen.materials import MaterialSpec, make_material_from_spec  # noqa: E402
from modelgen.parts import STUFF  # noqa: E402
from modelgen.preview import Shot, contact_sheet, setup_studio  # noqa: E402
from modelgen.recipe import Recipe  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402

NAVY, DRAB = (0.10, 0.16, 0.26), (0.16, 0.14, 0.12)
CLAY = {"knit": NAVY, "sleeve": NAVY, "collar": NAVY, "canvas": DRAB, "leg": DRAB, "rubber": (0.42, 0.26, 0.06), "sole": (0.05, 0.05, 0.05),
        "skin": (0.62, 0.36, 0.26), "lips": (0.50, 0.20, 0.16), "eye": (0.90, 0.90, 0.88),
        **{region: stuff.colour(K.KeeperSpec()) for region, stuff in STUFF.items()}}


def clay_shots(skeleton):
    """The whole figure from four sides, then the face from three."""
    tall = 1.05 * skeleton["head"].tail[2]
    eye, chin = skeleton["eye.R"].head[2], skeleton["jaw"].tail[2]
    body, face, size = (0, 0, 0.5 * tall), (0, 0.03, 0.6 * eye + 0.4 * chin), 3.6 * (eye - chin)
    return (*(Shot(body, d, 1.12 * tall) for d in ((0, 1, 0), (0.7, 0.7, 0.12), (-0.5, -0.8, 0.15))),
            *(Shot(face, d, size) for d in ((0, 1, 0), (0.6, 0.8, 0.05), (1, 0, 0))))


def clay(form, *, wire: bool = False):
    obj = form.build({r: make_material_from_spec("clay_" + r, MaterialSpec((*c, 1), roughness=0.7)) for r, c in CLAY.items()})
    if wire:
        mod = obj.modifiers.new("Wire", "WIREFRAME")
        mod.thickness, mod.use_replace, mod.material_offset = 0.0016, False, len(obj.data.materials)
        obj.data.materials.append(make_material_from_spec("clay_line", MaterialSpec((0, 0, 0, 1))))
    return obj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["clay", "flex", "clips", "ship"], default="ship")
    p.add_argument("--preset", choices=sorted(K.PRESETS), default="keeper")
    p.add_argument("--recipe", type=Path, help="somebody's recipe, instead of a preset")
    p.add_argument("--texture-size", type=int, default=1024)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--detail", type=int, default=0)
    p.add_argument("--wire", action="store_true")
    p.add_argument("--only", help="flex: just the trials whose name contains this (or, with commas, any of these), seen closer and from two sides")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "output")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    recipe = Recipe.read(args.recipe) if args.recipe else Recipe(args.preset, K.PRESETS[args.preset])
    spec = recipe.spec
    reset_scene()
    if args.stage == "ship":
        made = K.build_keeper(args.out, spec, recipe.asset, size=args.texture_size, samples=args.samples)
        for report in made.reports:
            print("[modelgen] " + report.summary().replace("\n", "\n[modelgen] "))
        print(f"[modelgen] the lighter level may take over at {', '.join(f'{d:.0f} m' for d in made.switches)}")
        skeleton, (pose, seconds) = K.keeper_skeleton(spec), CLIPS["RaiseLight"]
        where, yaw = K.held(skeleton, pose(skeleton, 0.46), spec)
        print(f"[modelgen] at {0.46 * seconds:.1f} s of RaiseLight a lantern hangs at "
              f"--with lantern@{where[0]:.3f},{where[1] - LanternSpec().sockets['grip'][2]:.3f},{where[2]:.3f},{yaw:.0f}")
        if not all(r.ok for r in made.reports):
            raise SystemExit(1)
        if args.recipe:                                    # beside the file, what it was made from
            (args.out / f"{recipe.stem}.recipe.toml").write_text(recipe.text(), encoding="utf-8")
        return
    form = K.keeper_form(spec, args.detail)
    print(f"[modelgen] {form.triangles} triangles")
    if args.stage == "clay":
        print(f"[modelgen] {form.triangles_by_part()}")
    for problem in form.problems():
        print(f"[modelgen] problem: {problem}")
    obj = clay(form, wire=args.wire)
    setup_studio(transparent=False)
    world = bpy.data.worlds.new("Grey")
    world.color = (0.55, 0.55, 0.55)
    bpy.context.scene.world = world
    if args.stage == "clay":
        print(f"[modelgen] wrote {contact_sheet(clay_shots(K.keeper_skeleton(spec)), args.out / f'{recipe.stem}_clay{args.detail}.png')}")
        return

    skeleton = K.keeper_skeleton(spec)
    poses = range_of_motion(skeleton)
    if args.stage == "clips":
        marks = {"Watch": (0.0, 0.3, 0.55, 0.75), "WalkCycle": tuple(i / 8 for i in range(8)), "RaiseLight": (0.12, 0.3, 0.46, 0.68)}
        poses = {f"{clip} {t:.2f}": CLIPS[clip][0](skeleton, t) for clip, times in marks.items() for t in times}
    trials = flex(form, skeleton, poses)
    for trial in trials:
        print(f"[modelgen] {trial.row()}")
    for problem in [p for t in trials for p in t.problems(FAR if args.detail else Limits())]:
        print(f"[modelgen] problem: {problem}")
    if args.only:
        trials = [t for t in trials if any(o in t.name for o in args.only.split(",")) for _ in range(3)]
    used = sorted({v for f in form.faces for v in f.verts})             # the order build() wrote them in

    def before(k):
        obj.data.vertices.foreach_set("co", trials[k].points[used].astype("float32").ravel())
        obj.data.update()

    views = [(0.55, 0.8, 0.25)] if not args.only else [(0.1, 1, 0.1), (1, 0.15, 0.1), (-0.5, -0.8, 0.3)]
    if args.stage == "clips" and not args.only:
        views = [(1, 0.35, 0.12)]
    shots = [Shot((0, 0.05, 0.90), views[k % len(views)], 2.15 if not args.only else 1.9) for k in range(len(trials))]
    sheet = contact_sheet(shots, args.out / f"{recipe.stem}_{args.stage}{args.detail}.png", cell=(400, 460) if not args.only else (520, 640),
                          columns=4 if not args.only else 3, before=before)
    print(f"[modelgen] wrote {sheet}")


if __name__ == "__main__":
    main()
