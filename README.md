# ModelGen

Procedural 3D model generators built on Blender's Python API (`bpy`), growing toward
an agent that models inside Blender the way an artist would. **Project policy: prefer
`bpy.ops` over raw mesh data** (see `CLAUDE.md`). Each tool saves a `.blend` and
exports glTF for use in engines (e.g. Flint).

## Requirements
- Blender 4.5+ (tested on 5.2 LTS), installed under `C:\Program Files\Blender Foundation\`
  or pointed to via `$env:BLENDER`.

## Usage
```powershell
.\tools\run_blender.ps1 scripts\generate_cube.py -- --size 2 --out output
# -> output\cube.blend, output\cube.gltf, output\cube.bin
.\tools\run_blender.ps1 scripts\generate_cube.py -- --glb   # single .glb instead
.\tools\run_blender.ps1 scripts\generate_stick_figure.py -- --height 1.8 --out output
# -> box-modelled figure: one cube, extruded limbs, Mirror + Subdivision modifiers
.\tools\run_blender.ps1 scripts\generate_stick_figure.py -- --rig   # + humanoid armature
.\tools\run_blender.ps1 scripts\generate_stick_figure.py -- --rig --idle   # + looping breathing idle
.\tools\run_blender.ps1 scripts\generate_breathing_idle.py -- --frames 96 --depth 1.0
# -> builds + rigs + animates; or animate an existing rig:  -- --blend output\stickfigure.blend
.\tools\run_blender.ps1 scripts\generate_build_strip.py -- stick_figure
# -> records the build verb by verb; chosen steps side by side, new geometry in orange
.\tools\run_blender.ps1 scripts\generate_build_strip.py -- rim --view right --list   # just the verb log
.\tools\run_blender.ps1 tests\run_tests.py                    # tests run inside Blender
```

## Layout
```
modelgen/            package (importable from inside Blender)
  scene.py           reset_scene(), select_only(), edit-mode vocabulary:
                     select_faces_by_normal(), extrude_faces(), scale_selection(),
                     bevel_edges(), add_modifier(), shade_smooth()
  export.py          save_blend(), export_gltf()
  rigging.py         optional step: build_humanoid_armature(), attach_armature(), rig_humanoid()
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
  generators/cube.py build_cube() via bpy.ops.mesh.primitive_cube_add
  generators/stick_figure.py build_stick_figure() — box modelling from a single cube
scripts/             entrypoints run via `blender --background --python`
tools/               run_blender.ps1 launcher
tests/               unittest suite, run via tests/run_tests.py inside Blender
output/              generated files (gitignored)
```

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
