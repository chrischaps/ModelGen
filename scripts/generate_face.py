"""Look at faces in grey clay: the shape alone, with nothing to flatter it.

    blender --background --python scripts/generate_face.py --                         # an ordinary adult, four sides
    blender --background --python scripts/generate_face.py -- --set age=6 --set cheek_full=0.5
    blender --background --python scripts/generate_face.py -- --cast                  # everybody in modelgen.cast
    blender --background --python scripts/generate_face.py -- --sweep nose_out,jaw_width    # each control at its two ends
    blender --background --python scripts/generate_face.py -- --random 12 --seed 3
    blender --background --python scripts/generate_face.py -- --shelf haircut --wears glasses=round      # every hair there is
    blender --background --python scripts/generate_face.py -- --cast --only pip,clerk,singer --feel all
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from modelgen.face import CONTROLS, Face  # noqa: E402
from modelgen.head import bust  # noqa: E402
from modelgen.materials import MaterialSpec, make_material_from_spec  # noqa: E402
from modelgen.preview import Shot, contact_sheet, setup_studio  # noqa: E402
from modelgen.scene import reset_scene  # noqa: E402

CLAY = {"inside": (0.10, 0.07, 0.06), "teeth": (0.82, 0.80, 0.76), "skin": (0.52, 0.50, 0.48), "lips": (0.50, 0.47, 0.45), "hair": (0.40, 0.385, 0.37), "eye": (0.72, 0.71, 0.70), "iris": (0.13, 0.13, 0.13),
        "locks": (0.30, 0.285, 0.27), "curls": (0.30, 0.285, 0.27), "wool": (0.42, 0.44, 0.46), "tweed": (0.42, 0.44, 0.46), "cloth": (0.42, 0.44, 0.46), "oilskin": (0.42, 0.44, 0.46),
        "straw": (0.42, 0.44, 0.46), "band": (0.24, 0.25, 0.26), "leather": (0.10, 0.10, 0.105), "frames": (0.06, 0.06, 0.06)}
FRONT, THREE, SIDE, BACK = (0.0, 1, 0.02), (0.62, 0.80, 0.06), (1, 0.0, 0.0), (0.5, -0.85, 0.1)


def sculptor_light() -> None:
    """One lamp high to the side, a weak one opposite and a little sky: soft light all
    round, which is what a studio setup gives, hides the very forms being judged."""
    setup_studio(engine="EEVEE", transparent=False)
    scene = bpy.context.scene
    for lamp in [o for o in scene.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(lamp)
    for name, direction, power, wide in (("key", (-0.75, 0.80, 0.95), 3.3, 9.0), ("fill", (0.9, 0.6, 0.1), 0.55, 40.0), ("rim", (0.5, -0.9, 0.5), 1.2, 15.0)):
        data = bpy.data.lights.new(name, "SUN")
        data.energy, data.angle = power, math.radians(wide)
        lamp = bpy.data.objects.new(name, data)
        lamp.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
        scene.collection.objects.link(lamp)
    background = scene.world.node_tree.nodes["Background"]
    background.inputs[0].default_value, background.inputs[1].default_value = (0.30, 0.32, 0.35, 1.0), 0.45


def felt(form, face, feeling: str, much: float):
    """A copy of somebody's bust with a feeling on it."""
    from modelgen.feeling import feel
    from modelgen.generators.keeper import KeeperSpec, keeper_skeleton
    from modelgen.skeleton import deform
    from modelgen.skin import matrix

    if feeling == "rest":
        return form
    how = {k: float(v) for k, _, v in (w.partition("=") for w in feeling.split("+"))} if "=" in feeling else feeling
    skeleton = keeper_skeleton(KeeperSpec(face=face, head=1.0, legs=1.0))       # as the bust stands: nothing between them but the pose
    posed = deform(np.array(form.points), matrix(form, skeleton.names), skeleton.matrices(feel(skeleton, how, much)))
    return replace(form, name=f"{form.name} {feeling}", points=list(posed))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", default=[], metavar="CONTROL=VALUE")
    p.add_argument("--cast", action="store_true")
    p.add_argument("--only", help="with --cast: these people, comma separated")
    p.add_argument("--sweep", help="controls, comma separated")
    p.add_argument("--wears", default="", help="what they have on, as hat=flat,haircut=bob; nothing if not said")
    p.add_argument("--shelf", choices=("hat", "haircut", "beard", "brows", "glasses"), help="everything on one shelf: hat, haircut, beard, brows or glasses")
    p.add_argument("--feel", help="everybody at rest and then with each of these, comma separated: names, words as smile=0.3+jaw=4, or all")
    p.add_argument("--much", type=float, default=1.0, help="with --feel: how strongly")
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--views", default="", help="any of front,three,side,back")
    p.add_argument("--detail", type=int, default=0)
    p.add_argument("--wire", action="store_true")
    p.add_argument("--span", type=float, default=0.30)
    p.add_argument("--cell", type=int, default=420)
    p.add_argument("--columns", type=int, default=0)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "output" / "faces.png")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

    base = Face.of({k: float(v) for k, _, v in (s.partition("=") for s in args.set)})
    if args.cast:
        from modelgen.cast import CAST

        people = {n: f for n, f in CAST.items() if not args.only or n in args.only.split(",")}
    elif args.sweep:
        people = {f"{n} {end}": base.but(**{n: getattr(CONTROLS[n], end)}) for n in args.sweep.split(",") for end in ("low", "high")}
    elif args.random:
        from modelgen.cast import anybody

        people = {f"{args.seed + k}": anybody(args.seed + k) for k in range(args.random)}
    else:
        people = {"face": base}
    named = {"front": FRONT, "three": THREE, "side": SIDE, "back": BACK}
    views = [named[v] for v in args.views.split(",") if v] or ([FRONT, THREE, SIDE, BACK] if len(people) == 1 else [FRONT, THREE, SIDE] if args.sweep else [FRONT] if args.feel else [FRONT, THREE])

    from modelgen import parts

    on = parts.wears_of(dict(w.split("=") for w in args.wears.split(",") if w), parts.BARE)
    if args.shelf:
        made = [parts.bust(face, parts.wears_of({args.shelf: style}, on), args.detail, f"{name} {style}") for style in parts.SHELF[args.shelf] for name, face in people.items()]
    else:
        made = [parts.bust(face, on, args.detail, name) if args.wears else bust(face, args.detail, name) for name, face in people.items()]

    if args.feel:
        from modelgen.feeling import FEELINGS

        feelings = ["rest", *(FEELINGS if args.feel == "all" else args.feel.split(","))]
        made = [felt(form, face, f, args.much) for form, face in zip(made, people.values()) for f in feelings]
        args.columns = args.columns or len(feelings) * len(views)

    reset_scene()
    mats = {r: make_material_from_spec("clay_" + r, MaterialSpec((*c, 1), roughness=0.75)) for r, c in CLAY.items()}
    objects = []
    for form in made:
        for problem in form.problems():
            print(f"[modelgen] {form.name}: {problem}")
        obj = form.build(mats)
        if args.wire:
            mod = obj.modifiers.new("Wire", "WIREFRAME")
            mod.thickness, mod.use_replace, mod.material_offset = 0.0005, False, len(obj.data.materials)
            obj.data.materials.append(make_material_from_spec("clay_line", MaterialSpec((0, 0, 0, 1))))
        objects.append(obj)
    sculptor_light()

    def before(k):
        for i, obj in enumerate(objects):
            obj.hide_render = i != k // len(views)

    shots = [Shot((0, 0.0, 1.497), v, args.span) for _ in objects for v in views]
    columns = args.columns or (4 if len(views) != 3 else 6)
    print(f"[modelgen] wrote {contact_sheet(shots, args.out, cell=(int(args.cell * 0.88), args.cell), columns=columns, before=before)}")


if __name__ == "__main__":
    main()
