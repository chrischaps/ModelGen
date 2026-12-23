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

## Running
- Headless via `tools/run_blender.ps1`. Tests live in `tests/` and run inside Blender
  (`tools/run_blender.ps1 tests/run_tests.py`).

## Conventions
- Every generator: `modelgen/generators/<thing>.py` exposing `build_<thing>(...)`
  that returns the resulting object; a matching `scripts/generate_<thing>.py`.
- Outputs go to `output/` (gitignored): `.blend` plus glTF via `modelgen.export`.