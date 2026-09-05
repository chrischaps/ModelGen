---
name: rig-character
description: Rig an imported character mesh (.glb) on ModelGen's shared humanoid rig and attach the base animation clips (breathing idle, walk cycle, flying loop), with verification gates at each stage. Use this whenever the user adds a new character model to the project and wants it rigged or animated, says "rig this glb/mesh/model", asks for base anims on a character, hits skinning trouble (zero weights, "has no skin", floating or frozen parts, mesh not following bones), or reports glTF playback glitches such as bones snapping/jumping in an external viewer.
---

# Rig an imported character

Turn a static character glb into a rigged, animated one the way an artist would:
measure the body, build the humanoid armature over it, auto-weight, tidy, key the
base clips, export — and *verify with renders and probes at every stage*, because
every failure mode in this pipeline is silent.

Two characters already went through this pipeline and are the canonical examples:

- `modelgen/{generators,characters}/whisperwing.py` + `scripts/rig_whisperwing.py`
  — shell-based measurement, extra appendage bones (wings, tail), weight rescue.
- `modelgen/{generators,characters}/starthing.py` + `scripts/rig_starthing.py`
  — slice-based measurement, an overlay gesture layer on extra bones.

Read the whisperwing triple before writing anything; new characters copy its shape.

## Conventions (non-negotiable)

- Everything runs headless via `tools\run_blender.ps1 <script> -- <args>`.
- Three files per character:
  `modelgen/generators/<name>.py` (import/tidy + joint measurement),
  `modelgen/characters/<name>.py` (bone table + rig + weight split),
  `scripts/rig_<name>.py` (CLI: clips, export).
- Outputs go to `output/` (gitignored). Prefer `bpy.ops` per project policy.
- Figure convention: +Z up, **facing +Y**, right side on +X, feet at Z=0.

## The pipeline

### 1. Probe before touching anything

Import the glb in a scratch Blender script and print: object/mesh count, bounds,
loose-shell count, existing animations. Then render the *raw* mesh:

    tools\run_blender.ps1 scripts\generate_turnaround.py -- <file>.glb --no-portrait --stem <name>_raw

and **Read the PNG**. You are looking for: which way it faces (if the face shows
in the `back` panel, the model faces -Y and needs the 180° flip — every
AI-generated model so far has), what the anatomy actually is, and which parts are
not body (wings, tails, held props, eyes) and will need their own bones.

### 2. Import and tidy

`build_whisperwing` / `build_starthing` show the recipe: import, rotate 180° about
Z if it faces -Y, apply transforms, **weld** (`remove_doubles` +
`dissolve_degenerate` in edit mode), drop to the floor, apply again.

The weld is load-bearing: AI-generated glbs arrive as hundreds of loose shells
(every UV split is a real split). Bone heat cannot solve on that — `parent_set
(ARMATURE_AUTO)` will *succeed* while assigning **zero weights everywhere**, and
the only symptom is a one-line "Bone Heat Weighting: failed" and a later "has no
skin" from the exporter.

### 3. Measure joints

Print every joint you compute (`[modelgen] joint <name> (x, y, z)`) and sanity-
check the numbers against the turnaround before rigging.

Two measurement strategies, chosen by anatomy:

- **Slices** (`starthing_joints`): horizontal bands; crotch = lowest band solid
  across the centre line, arm line = widest band, neck = narrowest band above the
  arms *capped before the head flares* (or a spire/star wins).
- **Shells** (`whisperwing_joints`): when appendages out-compete the arms for
  "widest" (big wings, cloaks), classify the post-weld loose shells first —
  largest = body, symmetric off-centre pairs = paired appendages, tiny front pair
  = eyes — and measure the body shell alone; appendage joints come from their own
  shells' extremes.

### 4. Extend the bone table

`rigging.HUMANOID_BONES` is the base. Appendages get their own bones appended:

- Right side only with `.R` suffixes — `symmetrize` makes `.L`; centred bones
  (a tail) take no suffix and pass through symmetrize untouched.
- Parent off the nearest torso bone (`chest`, `head`), unconnected.
- Two segments per appendage (root→mid→tip) if it should ever curl or flap.
- The `root` motion bone must stay non-deforming (handled by
  `build_humanoid_armature`).

### 5. Rig and tidy the weights

`rig_humanoid(obj, joints, bones=...)` builds, symmetrizes and auto-weights.
Then two cleanups, in this order (see `whisperwing_split_weights`):

1. **Shell-exclusive split** — auto weights bleed across gaps: remove each
   non-body shell from every group not its own (eyes keep only `head`), and
   remove appendage groups from the body, then `vertex_group_normalize_all`.
2. **Rescue weightless verts** — the split can leave verts with *zero total
   weight* (whisperwing's right eye had bone-heat weights only in wing groups);
   they freeze at rest pose and float in mid-air once the body moves. Pin each to
   its nearest **allowed** bone — nearest-overall would hand an eye right back to
   the wing it sits beside (`_rescue_weightless`).

### 6. Clips, export, and the gates

The base clips are generic and name-driven (`BreathingIdle`, `WalkCycle`,
`FlyingLoop`); missing bones are skipped, and each clip takes an optional
per-character `adjust` hook for geometry it cannot know about (starthing's lead
fist must clear its bowl head). Wire them exactly as `scripts/rig_whisperwing.py`
does: `build_clip_set` (one NLA track per clip), export via
`modelgen.export.export_gltf` with `animation_mode="ACTIONS", sampled=False` when
more than one clip ships (sampling bakes every bone into every clip).

Then run the gates — all three, every time:

1. **Quaternion probe**: `python tools/probe_glb.py output/<file>.glb` must say
   `clean`. Euler-keyed clips exported unsampled can land consecutive quaternion
   keys on opposite hemispheres; Blender plays the euler curves and never shows
   it, but glTF viewers snap the bone the long way round. `export_gltf` runs
   `fix_rotation_signs` automatically — the probe is the proof it worked.
2. **Posed turnaround**: render the *exported* file with a pose from each clip

       tools\run_blender.ps1 scripts\generate_turnaround.py -- output\<stem>.blend --pose BreathingIdle:12 --pose WalkCycle:8 --pose FlyingLoop:30

   and **Read the PNG**. Look for floating/frozen pieces (weight bugs), limbs
   through the body (needs an `adjust` hook), appendages misbehaving.
3. **Weight audit** (when anything looks off): count verts whose total deform
   weight is < 1e-4 — it must be zero — and print each shell's dominant groups.

A render you did not look at is not a verification. Send the final sheet to the
user.

## Headless Blender gotchas (Blender 5.x, background mode)

- Keying ops (`anim.keyframe_insert*`) poll-fail without a screen; use the
  helpers in `modelgen/animation.py` (`_screen_context`, `go_to_frame`,
  `select_bones`) — never hand-roll context.
- Always scrub (`frame_set`) *then* pose *then* key; scrubbing re-evaluates the
  action and overwrites un-keyed poses.
- Transform ops ignore the pivot-point setting headlessly — pass
  `center_override`.
- `Bone.select` is gone in 5.x; select by name via `object.select_pattern`.
- `track.strips.new()` leaves `strip.influence = 0.0` — a strip that silently
  does nothing. `push_down` handles this; use it.
- Never export with `export_optimize_animation_keep_anim_armature=False`: it
  drops held non-rest poses as "constant channels".
