# ModelGen — project guidance

## Vision
ModelGen is an **agent's workshop for real-time game assets**: characters, props and
environments, from the first measurement to a file that is checked and has been looked at
in the engine. It should be good at what an agent is good at (proportion, structure,
measurement, repetition without boredom) and still care how the thing looks.

## Policy: named geometry first, Blender operators where they are strong
Chris agreed this on 2026-12-23. It replaces "prefer `bpy.ops`, model like a human artist".
- **Lay surfaces out from measurements** with `modelgen.form`: every vertex is made at a
  station along a named part and a place around it. UVs, seams, hard edges, materials,
  weights and lighter levels are read off those names. Do not build a shape and then find
  its parts again by testing coordinates.
- **One source for one number.** A profile or a joint position lives in the spec, and the
  mesh, its paint, its rig, its collider and its sockets all read it from there.
- **Use Blender for what it does best**: bevels, booleans, decimation, unwrapping odd
  shapes, baking, skinning maths, export. Context goes through `modelgen/scene.py`.
- Older generators (stick figure, humanoid, trike, opsroom) are operator-built and stay so
  until there is a reason to touch them. Their tyre and rim are where this policy came from.

## Every asset has a budget, and is looked at in Flint
- State an `AssetSpec` (`modelgen.asset`) before modelling. `modelgen.gamecheck.check_asset`
  reads the exported file and holds it to that. Change a limit in the open
  (`spec.allowing(triangles=...)`), never by skipping the check.
- `modelgen.asset.ENGINE` records what Flint was *seen* to do. Add to it when a file breaks.
- **Look at it in the engine**: `python tools/flint_lab.py <name>` renders the exported file in
  Flint. A character passed every check here and was solid blue metal there.
- In Blender, visual checks go through `modelgen.preview` / `scripts/generate_turnaround.py`
  (then Read the PNG); don't hand-roll throwaway render scripts.

## Characters
Start from `generators/keeper.py`. The order matters: fix the model before the weights.
- **One fixed plan, reshaped by its spec** (`KeeperSpec.place`), so weights, UVs and clips carry
  over. Bind in an A-pose. Three rings at an elbow or knee; the sleeve grows from a hole.
- **Anchor weights by name** (`modelgen.skin`); never automatic weights on a named form.
- **Poses go through `modelgen.acting`** so the collarbone moves with the arm and planted feet
  stay planted. Helper joints are keyed into clips, because Flint has no driven joints: a pose
  made at run time leaves them behind.
- **Run `--stage flex` and look at the pictures**, then in Flint. Blender draws both sides of a
  face: the first beard was inside out and only Flint showed it (`Form.problems` now does).
- **A face is a `Face`** (`modelgen.face`), never edits to the mesh. Hats, hair, beards and paint are placed
  from `Head` (`spot`, `over`, `round`), so they fit whoever is wearing them. Judge a face in clay first
  (`scripts/generate_face.py`): paint hides a weak shape.
- **What a head wears is a part** (`modelgen.parts`): one function that lays its grids on a `Fit`, one name on
  `SHELF`, one entry in `STUFF` for each new region. Page, recipe, paint and tests read those. Parts never look at
  each other's vertices; they meet at the hat line (`Fit.line`). A flat face between four points that clear a
  round skull can still cut into it, so test the middles of faces, on many heads (`tests/test_parts.py`).
- **What a body wears is cut from one block** (`modelgen.parts.tailor`). A garment is a description on a shelf, not a
  mesh: the outermost layer *is* the trunk, and what is sewn on it (`Tailor.on`, `patch`, `strap`) is placed by row
  and column of the cloth and takes its weights. Garments meet at the neck, armhole, waist and boot top, nowhere else.
- **Ask whether there is a whole person.** Every piece of a jacket over a skirt was sound, and the skirt was not there:
  only a picture showed it. `tests/test_clothes.py` now looks straight through every pair of garments. A new way for
  parts to leave each other out needs the same question asked of it.
- **A thin lining comes through a bent face** unless both are cut along the same diagonal (`Form.grid(fold=...)`). It
  shows as a hard-edged dark patch in the bake, on one side only. Straps must follow the cloth across as well as along.
- **One name, one thing.** A bare arm called `arm` took the paint and weights of a pair of spectacles' arms.
- **Somebody is a `Recipe`** (`modelgen.recipe`), one small file. Anything that makes people (page, script,
  text) writes one and leaves what is `locked` alone; people Chris makes live in `~/ModelGen/characters`, never in this repo; ask `sculpt.eased()` before keeping a face.
- **Words become a recipe and nothing else** (`modelgen.describe`). The brief is written from the controls' own names and
  end words, so a new control or garment is known to Claude the day it is added: word both ends for a stranger. Nothing in
  the answer is trusted (`made`), and locks are kept in code, not asked for. Asked twice, a model thinks of the same person
  twice, so what the words leave open (name, skin, one colour) is thrown for. Tests never ask Claude; look at ten real
  people side by side after changing the brief.
- **The creator page shows the mesh that ships** (`modelgen.sitting`), never a likeness: a test holds the two
  equal. Colour that paint and page share (`flushes`, `lip_colour`) has one source in `keeper.py`. Try skin
  colours at both ends: a blush tuned on fair skin was powder on dark.
- **When dark skin is lost, look to the light, not the paint.** The darkest of `SKINS` is as dark as skin has been measured, with its
  shine left out; shine is half of what is seen of it, and Flint's shade has none (#2438). More ambient washes out everything pale and leaves
  it flat. A low light from the side gives it back its cheekbones, in the lab and in a game.
- **Look at moving skin where it ends up, too.** An eyelid that was fine open showed three faults shut: the eye came
  through between its rings, baked shadow came down with it (`ship_character(lit=...)`), and it was
  shaded as the fold it had been (`Form.look`).
- **A feeling is a pose** (`modelgen.feeling`), in shares of the face it is on: a mouth's width, an eye's opening. One table serves
  everybody, so tune it on a sheet of very different faces, never on one. Faces ship as clips that key `feeling.BONES` only, to be
  layered over a body clip; `flint_lab.py --face` shows one. A figure has 79 of its 80 joints: the next one has to replace another.
- **What comes out through a face is found by asking every face.** Teeth looked right on six people and came through the cheeks of
  several in seventy. Measure over strangers first, then look at the worst of them.
- **Marks on skin sit on the mesh's flat faces, not on the curve they stand for** (`complexion._on`), cut along the same diagonal as `Form`
  cuts them. A few millimetres off is wider than a freckle, so it is painted nowhere.
- A check that cannot fail is decoration. When adding one, break the asset and see it object.

## Environment kits
Start from `generators/quay.py`.
- **No unwrapping and no bake**: faces are laid on the bands of one trim sheet (`modelgen.trim`)
  at true size, so a new piece costs triangles and no texture.
- **Pieces that must meet share one profile** (`RIM` runs straight for an edge, mitred for a corner).
- **Test a closed loop** (`modelgen.kit.gaps`), and keep a test that breaks the loop.
- **Ship a layout as one file.** Flint keeps textures by asset, so a file per piece loads the
  sheet once per piece. In one file it loads once and copies of a mesh are drawn together.
- **Put weight on it**: `flint_lab.py <name> --settle 4 --with lantern@x,y,z` plays the scene and says
  where things came to rest.

## Things with parts that move, and ships
Start from `generators/queen_annes_revenge.py`; `modelgen.moving` knows nothing about ships.
- **An `Assembly` is parts, joints and states**, and one manifest that the engine script, tests and pictures all read. A new
  thing to work is a `Joint`, a `prompt` and a `box`; never a script of its own.
- **Move everything before looking at anything** (`--clashes`): ladders behind guns, shrouds across ports and lids that cut into
  barrels all looked fine standing still. What is meant to touch is said by name (`MEANT_TO_MEET`).
- **Curved things lean.** A station is a place at deck height; ask `Lines.y(s, z)` where it is higher up. A chest went through a wall for want of it.
- **Put weight on every deck** (`--settle 5 --drop`), then scatter two dozen balls: one found a crease the seven named ones missed.
- **Then walk on it** (`--walk`, or the same scene under `playtest` with an input script). Balls rested on every deck of a ship nobody
  could walk on: Flint's walker sticks to a `kinematic` floor (#2447). What stands still is `static`; a door is kinematic only on its way.
- **Look from both sides of a hand-over.** Every check passed while the hull vanished at 450 m and left its guns on the water, and then
  while the far mesh vanished with it. A child without its own `lod` takes its parent's; `draw_distance = 0` is how it says no limit.
- `flint playtest` needs `--render` to load a model's nodes. A script must wait for them, not look once in `on_init`.
- **Say what is known and what is invented**, in `docs/`, for anything that really existed, and whose suffering it was part of.

## Names are global in Flint
Skeletal clips are kept by bare name across every loaded model. Two characters that each ship a
`Watch` both play the last one's, and stand at the wrong height. Clips are `<Asset>_<Clip>`, and
`check_asset` refuses others. Look at characters **together**, not only one at a time.

## Engine limits worked around here
Filed 2026-12-24 on chrischaps/Flint; when one closes, the workaround can go: clip names #2428,
texture names #2429, holding a thing in a hand #2430, skinned levels #2431, shared textures #2432,
texture compression #2433, `base_color_*` on bounds #2434, helper joints at run time #2435,
components on a model's nodes #2444, the sea inside a hull #2445,
`draw_distance` below a model's first level of nodes #2446, walking on what moves #2447, no reflection in shade #2438 (so the lab's dusk has an afterglow and a zenith light), `[environment]` ambient under a sky #2439.

## Running
- Headless via `tools/run_blender.ps1`. Tests live in `tests/` and run inside Blender
  (`tools/run_blender.ps1 tests/run_tests.py`).

## Conventions
- Every generator: `modelgen/generators/<thing>.py` exposing `build_<thing>(...)`
  that returns the resulting object; a matching `scripts/generate_<thing>.py`.
- Outputs go to `output/` (gitignored): `.blend` plus glTF via `modelgen.export`.