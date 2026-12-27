# ModelGen

Procedural 3D model generators built on Blender's Python API (`bpy`), growing toward
an agent's workshop for real-time assets: characters, props and environments. **Project
policy: named geometry first, Blender operators where they are strong, a budget for
everything** (see `CLAUDE.md`). Each tool saves a `.blend` and exports glTF for use in
engines (e.g. Flint).

## Requirements
- Blender 4.5+ (tested on 5.2 LTS), installed under `C:\Program Files\Blender Foundation\`
  or pointed to via `$env:BLENDER`.

## Make somebody
```powershell
python tools\creator.py
```
opens a page on this computer: somebody on a turntable, with sliders beside them. Pull on the face to
shape it, drag beside it to turn it. *Wears* has hats, hair, beards, eyebrows and glasses, *Clothes* has tops,
what goes over them, legs and feet; each is shown on them, and any goes with any other. *Body* has height,
girth, shoulders, belly, bust, hips and limbs, and *Skin* has its tone, freckles, blush and wrinkles, which come with age.
Under the turntable, *Happy*, *Sad*, *Angry*, *Afraid* and *Surprised* show how a face moves. That is a way of looking
and is not saved; everybody is built with all five.

Or say who they are: *a retired boxer who bakes*. Claude sets the same controls, says what it chose, and every word of
that opens its slider. Then change them: *older, kinder, in a hat*. What is locked stays as it is, *Put back* undoes it, and
you can ask for someone new instead. This uses the `claude` command and the sign-in it already has (the box is not
shown without it). What you write, and that person's name and settings, go to Claude; nothing else leaves
the computer. Which Claude is asked and how much effort it makes are picked under the box; the usual is Opus at low effort,
which takes about seven seconds (`--model` and `--effort` change the usual). It has no tools, and its answer can only be a recipe. It also works without the page:
`python -m modelgen.describe "a retired boxer who bakes" --out people`.

Lock what you like, then ask for *Someone else* or *Nine more like
this*. Save writes one small recipe to `~/ModelGen/characters`,
outside this repo (set `MODELGEN_CHARACTERS` or pass `--characters` to keep them elsewhere, in a game's repo say); Build has Blender paint them, checks the file and
photographs it in Flint, in about a minute. It needs Python 3.11+ with numpy.

```toml
name = "Old Nan"          # oldnan.toml: edit it by hand, or open it on the page again
[face]
age = 84
mouth_corners = 1
[body]
hips = 0.5
[skin]
blush = 0.4
wrinkles = 0.3            # more than her years would give her
[wears]                   # what isn't said is what the keeper wears: a watch cap, a full beard, a gansey, trousers, sea boots
hat = "none"
haircut = "bun"
beard = "none"
glasses = "half"
top = "shirt"
over = "apron"
bottom = "skirt"
shoes = "shoes"
[colours]
coat = "#d9d2c0"         # whatever goes over the top
```
```powershell
.\tools\run_blender.ps1 scripts\generate_keeper.py -- --recipe $HOME\ModelGen\characters\oldnan.toml     # the same build, without the page
```

## Usage
```powershell
.\tools\run_blender.ps1 scripts\generate_cube.py -- --size 2 --out output
# -> output\cube.blend, output\cube.gltf, output\cube.bin
.\tools\run_blender.ps1 scripts\generate_cube.py -- --glb   # single .glb instead
.\tools\run_blender.ps1 scripts\generate_stick_figure.py -- --height 1.8 --out output
# -> box-modelled figure: one cube, extruded limbs, Mirror + Subdivision modifiers
.\tools\run_blender.ps1 scripts\generate_stick_figure.py -- --rig   # + humanoid armature
.\tools\run_blender.ps1 scripts\generate_stick_figure.py -- --rig --idle   # + looping breathing idle
.\tools\run_blender.ps1 scripts\generate_humanoid.py -- --preset hero
# -> a game-ready character: output\hero.glb, hero_lod1.glb, hero_lod2.glb (52 bones, idle + walk, one baked
#    2048 atlas) + hero.blend + hero_textures\; the file is checked before the script exits
.\tools\run_blender.ps1 scripts\generate_lantern.py -- --wear 0.8
# -> a storm lantern inside a prop's budget: three levels, one 512 atlas (metal, enamel,
#    wood, a glowing flame), glass, and a Flint prefab with its collider and light
.\tools\run_blender.ps1 scripts\generate_keeper.py -- --preset keeper
# -> a stylised, animated character inside a character's budget: keeper.glb + keeper_lod1.glb,
#    79 bones, Watch / WalkCycle / RaiseLight and five faces, one 1024 atlas. Also --preset mate, boy
.\tools\run_blender.ps1 scripts\generate_face.py -- --cast
# -> twelve people in grey clay, no paint to flatter them. Also --set nose_out=0.8 --set age=70,
#    --sweep jaw_width (a control at its two ends), --random 12 --seed 3,
#    --shelf haircut (everything on one shelf), --wears hat=flat,glasses=round,
#    --feel all (the five feelings; also --feel sad --much 0.5, or --feel smile=0.3+jaw=4)
.\tools\run_blender.ps1 scripts\generate_keeper.py -- --stage flex
# -> the same figure through its range of motion: a table of measurements and a picture of each
.\tools\run_blender.ps1 scripts\generate_quay.py
# -> a harbour kit: eight pieces on one 1024 trim sheet, laid out as an island quay in one
#    quay.glb, seams tested, with a prefab whose collider is the stone itself
.\tools\run_blender.ps1 scripts\generate_queen_annes_revenge.py
# -> Blackbeard's ship at one to one, thirty metres on deck: 194 parts, and guns, lids, sails, helm, doors and
#    anchors that work in Flint. docs\queen-annes-revenge.md says how, and what is known and what is guessed
python tools\flint_lab.py queenannesrevenge --walk --sea 0       # go aboard and work her
python tools\flint_lab.py queenannesrevenge --sea 0 --do MainBraces=port_tack,ForeSheets=furled
python tools\flint_lab.py quay --sea -1.45 --settle 4 --with lantern@-1,0.6,0   # does it hold things up?
python tools\flint_lab.py lantern      # render the exported file in Flint, day and dusk
python tools\flint_lab.py keeper --light dusk --clip Keeper_RaiseLight --at 2.3 --with lantern@0.053,1.014,-0.642,-118
.\tools\run_blender.ps1 scripts\generate_turnaround.py -- humanoid:stylized --pose WalkCycle:9
# -> model sheet of a preset (default, hero, stylized, stocky, slender) with close-ups
.\tools\run_blender.ps1 scripts\generate_breathing_idle.py -- --frames 96 --depth 1.0
# -> builds + rigs + animates; or animate an existing rig:  -- --blend output\stickfigure.blend
.\tools\run_blender.ps1 scripts\generate_build_strip.py -- stick_figure
# -> records the build verb by verb; chosen steps side by side, new geometry in orange
.\tools\run_blender.ps1 scripts\generate_build_strip.py -- rim --view right --list   # just the verb log
.\tools\run_blender.ps1 tests\run_tests.py                    # tests run inside Blender
```

Two scripts need files that aren't in the repo because they aren't ours to share:
`compare_chair_reference.py` (pass `--stl`) and `rig_whisperwing.py` (pass `--glb`).

## Layout
```
modelgen/            package (importable from inside Blender)
  form.py            named geometry: Form.lathe() / tube() / grid() / disc() / box(), each
                     vertex at a station along a part; pack() lays out one chart per part,
                     build() makes the mesh with UVs, hard edges, weights and part names;
                     look() says how folded skin is shaded, for when it unrolls
  asset.py           AssetSpec, Budget, BUDGETS by kind (hero, character, prop, kit), and
                     ENGINE: what Flint was seen to do with a file
  ship.py            ship_still(): levels + painted regions -> atlas, distance bands measured
                     to a pixel, .glb, prefab, and the check
                     ship_character(): the same for a skinned asset, one file per level
  timber.py          Wright: boards, bars, spars and turned things cut from a trim sheet at true size
  moving.py          Assembly: a model of parts that slide, swing and swap. Finds what runs into what, and
                     writes the manifest, prefab and script (scripts/flint/moving_parts.rhai) that work it
  shipyard/          Lines (a table of offsets) and Hull (planking, ports, decks), rig, guns, fittings, sheet
  skeleton.py        joints, poses and skinning in numpy: a pose is rotations in the rest pose's
                     own axes; helper joints follow a share of another bone; key_clip()
  acting.py          poses in plain terms: arm(toward, elbow), leg(), stand() (leg IK from a
                     planted foot), grip(), look(); the collarbone moves with the arm;
                     range_of_motion(): what a character must survive
  skin.py            weights laid out: anchor the rings whose answer is known, spread() the rest
                     along the surface, share_with() a half-turn joint
  flex.py            flex(form, skeleton, poses): stretch, tears and ring girth in every pose,
                     held to Limits
  face.py            Face: 73 controls as plain numbers. Six broad ones (age, weight, ...) move
                     many of the fine ones, and the fine ones can still be moved after
  head.py            Head(face): bones and soft tissue blended as a distance field, and one fixed
                     mesh plan cast onto it: skin, lids, lips, ears, eyes. Weights are measured
                     once and serve everybody; faults() finds folds and eyes through lids
  feeling.py         feel(skeleton, "sad"): five feelings as poses of a face's joints, in measures of the face
                     they are on, so one short table does for everybody; shut() blinks over any of them
  complexion.py      freckles and wrinkles as marks at places on one face, for paint and page alike
  cast.py            twelve people as recipes; anybody(seed) makes a stranger, dressed() clothes them
  plan.py            the figure's joints and measurements, and the few curves everything is cut with
  parts/             what somebody can have on, a name on a SHELF each. For the head: hats, hair, beards, brows,
                     glasses, laid on a Fit. Below it: clothes.py and shoes.py are descriptions, and
                     tailor.py cuts them from one pattern block so that they meet; stuff.py paints them all
  recipe.py          Recipe: somebody as one small TOML file, which the page, scripts and hands all edit
  describe.py        somebody in words: asks Claude, and makes a sound recipe of whatever comes back
  sculpt.py          shaping by hand: Grips (how far each control moves each point), pull() a point
                     somewhere and find the controls that take it there, eased(), like()
  sitting.py         sit(spec, dress): the mesh that ships with flat colour, in 0.2 s and without Blender
  scene.py           reset_scene(), select_only(), edit-mode vocabulary:
                     select_faces_by_normal(), extrude_faces(), scale_selection(),
                     bevel_edges(), add_modifier(), shade_smooth()
                     lofting: extrude_to() / fit_selection() (extrude, then scale and move
                     to a measured box), round_selection(), grab() (proportional edit),
                     save_selection() / select_saved(), bridge_selected_loops(),
                     extrude_along_normals(), mark_seam(), join_objects()
  export.py          save_blend(), export_gltf(extras=True writes custom properties)
  rigging.py         optional step: build_humanoid_armature(), attach_armature(), rig_humanoid();
                     HUMANOID_FULL_BONES adds fingers and toes; bind_rigidly(),
                     limit_influences() (4 bones a vertex, weights summing to 1)
  uv.py              unwrap_profile() for lathed parts; unwrap_seams() for organic ones
                     (Unwrap > Average Islands Scale > Pack), scale_islands() for texel density
  paint.py           Painter(material): texture painting in an artist's terms, built as an
                     object-space shader graph: spot() / band() places, noise() / cells() /
                     radial() textures, tint() / shade() / roughness() / bump() marks
  bake.py            bake_atlas(): Cycles bakes of colour / AO / roughness / normal composed
                     into base colour (AO multiplied in), normal and glTF ORM PNGs;
                     add_surface_detail() for cloth, denim and leather grain
  trim.py            one repeating sheet for a whole kit: bands (rubble, setts, coping, timber,
                     iron) painted as fields; quad() / wall() / paving() / beam() / turned()
                     lay faces on a band at true size
  kit.py             Place(piece, x, y, turns), gaps(): every open edge nothing meets,
                     ship_layout(): one file, a node a place, a mesh a piece, one sheet
  gameready.py       make_game_ready(cage, armature): apply Mirror, unwrap, LOD0 = subdivided,
                     LOD1 = the cage, LOD2 = decimated, one atlas material, weights cleaned,
                     Flint `flint_lod` distance bands on each mesh
  gamecheck.py       check_asset(glb, spec) for any asset; check_character(glb): reads the exported file back and checks triangle
                     budget, UVs, influences, weight sums, bone count, textures, LOD bands
  animation.py       animator's toolkit: go_to_frame(), rotate_bone(), key_whole_character(),
                     make_cyclic() — pose-mode ops, independent of how the rig was built
  animations/breathing_idle.py build_breathing_idle(armature, BreathingBones(...)) —
                     keyed rest → inhale → rest, Bezier, Cycles modifier; bone names only
  animations/flying_loop.py build_flying_loop(armature, FlyingBones(...)) — Superman
                     hover: prone pose + layered sine drift blocked over N sampled
                     frames (key_sampled_loop); no root motion, hips bob nets to zero
  animations/walk_cycle.py build_walk_cycle(armature, WalkBones(...), root_motion=False) —
                     FK walk, two steps per cycle, feet kept on the floor; in place by
                     default, or the `root` bone travels one stride (+Y) per cycle
  preview.py         artist's F12: frame_view(obj, "front"|"left"|"three_quarter"|"portrait"...),
                     setup_studio(), render_view(); set_pose() shows a keyed clip at a frame
  sheet.py           numpy + bpy.data.images compositing: layout_rows(), compose(), save_png()
  turnaround.py      build_turnaround(source, views, poses, ...) -> one model-sheet PNG + json
  history.py         BuildHistory().record(generator_module): a mesh snapshot after every
                     artist verb; new_faces(i) = what step i made; place(i) shows a step
  generators/lantern.py  storm lantern: a prop from named geometry
  generators/keeper.py   lighthouse keeper: a character from named geometry; PRESETS reshape one plan
  generators/quay.py     harbour kit: floor, edge, corner, slip, parapet, pier, bollard, post
  animations/keeper_clips.py  watch(), walk(), raise_light() as pose_at(phase); stride(); FACES
  generators/cube.py build_cube() via bpy.ops.mesh.primitive_cube_add
  generators/stick_figure.py build_stick_figure() — box modelling from a single cube
  generators/humanoid.py build_humanoid(HumanoidSpec) — a ring-lofted figure with hands,
                     a face, hair and clothes; humanoid_joints(), rig_humanoid_figure(),
                     build_game_humanoid() for the whole pipeline; PRESETS
scripts/             entrypoints run via `blender --background --python`
tools/               run_blender.ps1 launcher, flint_lab.py, creator.py (its page is creator_page/)
tests/               unittest suite, run via tests/run_tests.py inside Blender
output/              generated files (gitignored)
```

## Faces
```python
from modelgen.face import Face
from modelgen.head import Head
Head(Face.of(age=70, weight=-0.3, nose_out=0.9, jaw_width=0.5)).faults()      # [] when it is sound
```
A face is a list of numbers and nothing else, so a slider, a script or a sentence can all write
one. `KeeperSpec(face=...)` puts it on a body with the same rig, UVs and clips as everyone else.
`tests/test_head.py` builds 300 strangers and every control at both ends, and breaks a head four
ways to see the check object. The limit: with *every* control at an extreme at once, about three
heads in ten still fold somewhere, so whatever makes faces should ask `faults()` before keeping one.

### How they feel
Flint has no morph targets, so an expression is a pose: six joints were added at the corners of the mouth, the lips and the
cheeks, for 79 of the 80 a character may have. Each feeling ships as a clip that keys the face and nothing else, and has its own
blinks, so a game lays it over whatever the body is doing:
```toml
[entities.nan.animator]
clip = "Nan_WalkCycle"
layers = [{ clip = "Nan_Happy", mode = "override", weight = 1.0 }]      # fade the weight to bring it on
```
`python tools/flint_lab.py nan --clip WalkCycle --face Happy --at 0.3` shows that. `tests/test_feeling.py` puts all five on 72 people
and asks whether they can be told apart, whether the eyes stay behind their lids, blinking too, and whether teeth show between
the lips and nowhere else. The limits: a full beard hides most of a mouth, and with one joint to spare there is
no room for a tongue or for lips that shape words.

## Clothes
A garment is a few numbers, cut from the same block as every other, so it brings its weights and its place in
the texture with it:
```python
WAISTCOAT = Over("waistcoat", swell=0.007, opening=(0.007, 0.030, 0.046, 0.054, 0.056))
SKIRT = Bottom("skirt", pleats=0.045, skirt=((0.460, 0.232, 0.174, -0.178), ...))        # (height, half width, front, back) up from the hem
```
They meet at four places only: the neck, the armhole, the waist and the top of the boot. Nothing hidden is
built: the outermost layer is the body. A bib, braces, lapels or an apron are sewn on, by row and column of the
cloth beneath. To add one, describe it, give it a name in `SHELF` and its cloth an entry in `STUFF`;
`tests/test_clothes.py` then wears it with everything else, on three figures, at both levels, through the range
of motion. The limit: nothing here is simulated, so legs show through a long skirt in a deep squat or a chair.

## Adding an animation clip
Clips live in `modelgen/animations/<clip>.py` as `build_<clip>(armature, bones=...)`
and must depend on bone *names* only (a role→bone map with defaults matching
`rigging.HUMANOID_BONES`), so they compose with any rig. Build them the animator's
way with `modelgen.animation`: scrub to a frame, pose bones with transform ops,
press `I` (`key_whole_character`), then loop with `make_cyclic`. Always scrub
*before* posing — changing frame re-evaluates the action. For cycles with
continuous motion (sways, bobs), hand `key_sampled_loop` a `pose_at(phase)` that
rebuilds the whole pose for a phase in 0..1 and let it block N evenly spaced keys.

**Root motion.** The humanoid rig has a non-deforming `root` bone on the floor,
pointing forward (+Y); `hips` hangs off it. In-place clips leave it at zero.
Travelling clips key its location (`key_sampled_loop(..., wrap=False)` so the last
key is one stride on, `make_cyclic(action, offset_bones=("root",))` so the cycle
repeats with offset). The exported glTF holds one cycle; the engine loops it and
accumulates the root's translation.

## Game-ready characters
`build_humanoid(spec)` models a figure the way the stick figure is modelled, only with
everything a shipped character needs: a torso lofted ring by ring from a 12-sided
cylinder, limbs extruded out of it with three loops at each elbow and knee, hands and a
head blocked from cubes and bridged on, landmarks pulled out with proportional-edit
grabs, hair and clothes raised off the surface with Extrude Along Normals. A
`HumanoidSpec` is ratios against a reference adult (`heads`, `shoulders`, `waist`,
`arms`, `leg_length`...) plus an `Outfit` (colours, sleeve and trouser length, footwear,
hair, stubble); `PRESETS` holds five.

**The head** is planned on a cube before it is rounded: its cuts are slid to the brow,
eye, nose and hairline, loop cuts are added through the eye and round the jaw at the
mouth and chin, the eye's and mouth's faces are inset to leave rings of their own, and
the scalp is painted as hair. After To Sphere those rings become lids over a socket
(with an eyeball set inside) and lips around a mouth line; the nose and ears are
extruded; the hair is raised off the scalp, thinned to nothing along the hairline, and
grown into tapered locks face by face. Then it is painted (`modelgen.paint`): blood in
the cheeks, nose and ears, shadow in the orbits, brows and a lash line, pores and an
uneven sheen on the skin; strands running out from the crown in the hair; an iris of
fibres with a limbal ring and a catchlight; creased lips. The paint is procedural and
in object space, so EEVEE shows it live (`generate_turnaround.py -- humanoid --engine
eevee`) and the bake carries it into the atlas.

`build_game_humanoid(spec, textures_dir=...)` then does what a game needs done:

| step | what | why |
|---|---|---|
| rig | `HUMANOID_FULL_BONES` (52 bones with fingers and toes), automatic weights, face and hair bound whole to `head` | the existing clips play unchanged; nothing in a face smears |
| unwrap | seams where clothes have them and under the jaw, the face uncut, minimum-stretch unwrap, a third of the texels on the head | one UV set, no overlaps, inside 0-1 |
| LODs | `LOD0` subdivided (~14k tris, a third of them hair), `LOD1` the cage (~3.5k), `LOD2` decimated (~1.8k) | all three share the UV layout, so one texture set |
| bake | region materials, painted head and procedural grain into one 2048 atlas (`--texture-size`): base colour with AO multiplied in, normal, ORM | one material, one draw call; Flint has no `occlusionTexture` slot |
| weights | at most 4 influences, normalised, on every level | Flint reads `JOINTS_0`/`WEIGHTS_0` only and does not renormalise |
| files | one `.glb` per level (`export_levels`) | Flint reads `flint_lod` bands on still meshes only; skinned levels sharing a file all draw at once |

`modelgen.gamecheck.check_character(glb)` reads the exported file and reports anything
an engine would choke on; `scripts/generate_humanoid.py` exits non-zero if it finds any.

## Recording a build
A generator is a sequence of artist verbs, and `modelgen.history` can play it back.
`with BuildHistory().record(module) as h: module.build_thing()` wraps the verbs the
generator module imported (and restores them on exit), keeping a snapshot of the mesh
after each one with its selection. `h.summary()` is the verb log; `h.new_faces(i)` is the
geometry step *i* created or moved (by face centre: extrude reuses old face indices);
`h.place(i)` puts a step in the scene in clay with that geometry in Blender's selection
orange. Generators get this for free as long as they import their verbs by name from
`modelgen.scene`, which is also what keeps them readable.

## Adding a generator
1. Create `modelgen/generators/<thing>.py` with `build_<thing>(...)` composed of
   Blender operators (add primitive, edit-mode ops, modifiers) and returning the object.
2. Add `tests/test_<thing>.py` (unittest, runs inside Blender).
3. Add `scripts/generate_<thing>.py` modeled on `generate_cube.py`.