# Trike: give the front wheel a real steering head

> Prompt for the ModelGen agent. Written 2026-09-05 as the model-side follow-up to
> the kinematic bicycle steering model landed in `kart_controller.rhai` on 2026-09-04.

## Context

`ModelGen/modelgen/generators/trike.py` builds `Trike/models/TrikeTestProc.glb`
(`scripts/generate_trike.py --glb --rhai <path>`). The Trike race controller now
steers with a kinematic bicycle model (yaw rate = v / wheelbase * tan(steer)),
but the model's steering geometry does not match that physics.

Today `SteerPivot` is an empty on the frame cross-tube with a **vertical** steer
axis, and the fork sleeves reach forward and down from it at 15° below
horizontal (`fork_lean_deg`) to the front axle. In engine frame (Y up, +Z rear):

| point                        | x | y     | z      |
|------------------------------|---|-------|--------|
| SteerPivot (steer axis)      | 0 | 0.424 | -1.040 |
| front axle / wheel centre    | 0 | 0.300 | -1.488 |
| front contact patch          | 0 | 0.000 | -1.488 |

So the steer axis meets the ground 0.45 m behind the contact patch. Under lock
the wheel sweeps sideways in an arc instead of pivoting where it touches the
ground, which is the opposite of what the bicycle model assumes.

## Goal

Rework the front end so the steer axis passes through, or within a few
centimetres behind, the front contact patch, the way a bicycle or tricycle head
tube does. Concretely:

- Introduce a raked steer axis. A rake of roughly 20–25° from vertical with a
  small positive trail (axis meets the ground 3–5 cm ahead of the contact patch,
  i.e. contact trails the axis) is the target. Do not simply tilt the existing
  axis to hit the contact patch from the current head position; that needs
  ~47° of rake and would look wrong.
- Re-place the head accordingly (further forward and higher than the current
  cross-tube) and route the frame tube out to it. The fork legs should drop
  from the head to the axle along the raked axis, so `fork_axis` becomes the
  steer axis direction and the hydraulic piston keeps sliding along it.
- Keep it parametric. Add `rake_deg` and `trail` (or equivalent) to `TrikeSpec`
  and derive the head position, fork geometry and fork axis from them plus the
  wheel radius and front contact position. The old defaults may go; the shipped
  look changes on purpose here.

## Hierarchy and script contract

Scripts drive steering with plain Euler `set_rotation(SteerPivot, 0, steer, 0)`
about the pivot's **local Y**, and `set_rotation` replaces the rest rotation
rather than composing with it. Keep that contract by carrying the rake on a
parent empty:

```
TrikeBody
└── SteerHead        (new empty: rest rotation = rake about X, never animated)
    └── SteerPivot   (rotates about local Y = the raked axis; scripts unchanged)
        ├── ForkL, ForkR
        └── HydraulicPiston (prismatic along fork axis)
            └── PistonRodL/R, FrontAxle, FrontWheel
```

Note this changes the expanded entity names in Flint from
`trike__TrikeBody__SteerPivot__...` to `trike__TrikeBody__SteerHead__SteerPivot__...`.
Flag that clearly in the hand-off; it is a three-line change in each script.

## Geometry export

`generate_trike.py` writes `models/TrikeTestProc_geometry.toml` and a `geo_*()`
function block into a Rhai script (`--rhai`). Extend both with:

- `steer_head` position (engine frame), `steer_axis` unit vector (head → contact),
  `rake_deg`, `trail`.
- `piston_rest` and `fork_axis` re-derived in **SteerPivot-local** coordinates,
  since that frame is now rotated by the rake. The bench script feeds
  `fork_axis` straight into a Rapier prismatic joint on `HydraulicPiston`, so
  check which frame the engine expects for `joint.axis` (parent-local vs
  child-local) before deciding what to emit.

Both `Trike/scripts/trick_test.rhai` and `Trike/scripts/kart_controller.rhai`
carry a copy of the geo block; regenerate both.

## Verification

- `scripts/compare_trike.py` against the current asset with `--allow-moved
  --allow-extra`: every mesh not part of the front end (wheels, fold section,
  pod, ring, gimbal chain) must still be vertex-identical.
- Add a unit test that, for the default spec, the steer axis line intersects
  the ground plane at `z = front_contact.z - trail` (engine frame) within 1 mm,
  and that `wheel_radius`, `front_wheel`, `rear_wheel_rest` and `fold_joint`
  are unchanged.
- Render with `flint render` from a low three-quarter front angle at steer
  0° and at full lock (35°) — you will have to rotate SteerPivot in a copy of
  the scene since render runs no scripts — and confirm the tyre stays over its
  contact patch at lock.

## Gotchas already learned

- Blender axes in the generator are Z up, +Y forward, +X rider's right; the
  `engine()` helper converts to the Y-up, +Z-rear frame. Emit everything
  through it.
- The Rhai scripts contain box-drawing characters. Read and write them with
  `encoding='utf-8', newline=''` or Python on this machine raises
  UnicodeDecodeError under cp1252.
- Smooth shading is the shipped look; keep `--flat` working.
- The 162-vert pod is an icosphere at subdivisions 3, tilted 15° about X with
  the ring. Do not touch it.

## Hand-off (Trike repo, not this task)

List these in your final report so the Trike-side agent can pick them up:

1. Update the three `get_entity(...)` lookups in `trick_test.rhai` and the
   matching ones in `kart_controller.rhai` / `kart_visuals.rhai` for `SteerHead`.
2. `kart_visuals.rhai` still steers the race-mode wheel by rotating the wheel
   entity about vertical Y through its mesh centre (`PIVOT_WHEEL_F`). It should
   drive `SteerPivot` the way the bench does so race mode gets the raked axis.
3. Re-run the joint bench with `RUST_LOG=info` and confirm the prismatic
   piston still reports its limits correctly with the new axis.
