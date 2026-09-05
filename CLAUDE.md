# ModelGen — project guidance

## Vision
ModelGen is growing toward an **agent that builds 3D models inside Blender the way a
human artist would** — selecting, extruding, beveling, applying modifiers — rather than
emitting raw vertex arrays.

## Policy: prefer Blender operators
- Use `bpy.ops.*` (and `bmesh.ops` where an editor op has no clean equivalent) whenever
  feasible. Reach for raw data APIs (`from_pydata`, direct `mesh.vertices` writes) only
  when no operator does the job, and say why in a comment.
- Model actions as an artist would: add primitive → select → transform/edit → modifier.
  Keep that vocabulary in function names (`add_cube`, `extrude_faces`, `bevel_edges`).
- Operators need correct context (mode, selection, active object). Helpers in
  `modelgen/scene.py` own that bookkeeping; generators should not hand-roll it.
- Always run headless via `tools/run_blender.ps1`. Tests live in `tests/` and run
  inside Blender (`tools/run_blender.ps1 tests/run_tests.py`).

- Visual verification goes through `modelgen.preview` / `scripts/generate_turnaround.py`
  (then Read the PNG) � don't hand-roll throwaway render scripts.

## Conventions
- Every generator: `modelgen/generators/<thing>.py` exposing `build_<thing>(...)`
  that returns the resulting object; a matching `scripts/generate_<thing>.py`.
- Outputs go to `output/` (gitignored): `.blend` plus glTF via `modelgen.export`.
