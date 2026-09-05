# Trike: steering that works right side up and flipped — the options

> Written 2026-09-05 after the raked steering head landed and turned out to break the
> flipped driving poses. Companion to `prompt-steering-head-model.md`.
> Status: **Option A chosen and built in ModelGen on 2026-09-05**, then revised the same
> day after a look at the result: the pin and the crown overlapped, so the head gained a
> real head tube (pin → head tube on `FrontFold` → steerer → crown), the rake went to 35°
> (chopper) to keep the pin low, and the flipped rest law became **extended**: front fold
> = −pitch − 2·rake plus a 180° steer swivel, the mirror of the rest head, so the wheel
> hangs away from the body (36 cm from the pod instead of 4, flipped wheelbase ≈ upright).
> Rest pitches −169.4° / +193.9°, pod ~0.80 / 0.85 m. Previews:
> `scripts/generate_trike.py --pose flipped_fwd|flipped_back [--steer 35] [--tucked]`.
> Diagrams: `flip-safe-steering-options.html` (the options) and the head-tube mock-up
> artifact linked from the Trike hand-off (`Trike/docs/front-fold-handoff.md`).

## 1. Where we are

### Rollback (done, verified)

The shipped raked head can be undone with one flag. `TrikeSpec.front_end` is `"raked"`
(current) or `"cross_tube"` (the 2026-09-04 vertical-axis head). Both put the same node
names under `SteerHead > SteerPivot`, so the game scripts do not change between them; in
the cross-tube build `SteerHead` is an identity empty.

```
tools\run_blender.ps1 scripts\generate_trike.py -- --glb --front cross_tube ^
    --rhai ..\Trike\scripts\trick_test.rhai --rhai ..\Trike\scripts\kart_controller.rhai
copy output\TrikeTestProc.glb ..\Trike\models\
copy output\TrikeTestProc_geometry.toml ..\Trike\models\
```

`scripts/compare_trike.py` against `output/snapshots/TrikeTestProc_vertical_head_2026-09-04.glb`
(exported from Blender's pre-change backup) reports MATCH with `--allow-extra SteerHead
--allow-moved SteerPivot`. The raked asset is kept at
`output/snapshots/TrikeTestProc_raked_head_2026-09-05.glb`. ModelGen has no git
repository; these snapshots plus the flag are the safety net.

### The flipped poses (numbers)

From `trick_test.rhai` (engine frame, Y up, forward = −Z, wheel radius 0.3). The flipped
rest poses are solved at init so the front and rear wheels are level:

| pose | body pitch | fold | front wheel Z | rear pair Z | pod Y | SteerHead Y |
|---|---|---|---|---|---|---|
| normal | 0° | 0° | −1.488 | +0.612 | 0.600 | 0.689 |
| flipped forward | −154.4° | −120° | +1.213 | −1.039 | 0.542 | **0.052** |
| flipped back | +209.1° | −140° | +1.155 | −0.955 | 0.615 | **0.076** |

When flipped: the single wheel is still on the ground and load bearing, the paired axle
leads, and the vehicle is rear-steered like a forklift. The raked head, 0.69 m up and
0.24 m behind the axle at rest, ends up 5–8 cm above the floor, 0.25 m *below* the axle
and 0.38 m ahead of it in the travel direction. Its steer axis then leans 57° from
vertical and meets the ground 0.46 m ahead of the contact patch: a pushed caster with
large negative trail, and the crown skims the floor.

### Two facts that shape every option

**Fact 1: a flip reverses trail.** The flip is (nearly) a 180° rotation about the wheel's
axle line. That maps "above and behind the axle" to "below and ahead". Any steer axis
fixed to the body therefore has its trail sign reversed when flipped, and anything built
more than ~0.3 m above the axle goes underground. The old cross-tube head had the same
reversal (+0.45 m trail normal, −0.45 m flipped) and only survived because it was low.

The body is not exactly inverted: the fold constants leave a 25.6° tilt (pitch −154.4°
rather than −180°). A body-vertical axis through the wheel centre would have zero trail
normal and +14 cm trail flipped (0.3 × tan 25.6°). That tilt is set by the level solver
from the rear geometry and moves if the front geometry changes.

**Fact 2: the physics never reads the steer axis.** The controller is a kinematic
bicycle model: it yaws the root about a point on the paired axle from speed, wheelbase
and steer angle, then places the wheels. The model's steer axis decides only where the
*drawn* wheel goes under lock, and which axis the hydraulic prismatic joint slides on.
"Physically believable" here means the picture agrees with the motion: the single wheel
should visibly pivot near where it touches the ground, in both poses.

## 2. The options

Lettered for reference. A–C are candidates; D–K were considered and set aside, with the
reason, so they need not be rediscovered.

### A. Front fold: hang the steering head from a hinge, like the rear — recommended

Chris's suggestion, and the only family that gives positive trail in both poses.

- New empty `FrontFold` on the body at the end of the spar (hinge about X). The whole
  steering assembly (`SteerHead` rake → `SteerPivot` → forks / piston / wheel) hangs
  from it.
- Normal pose: fold 0°. Flipped poses: the fold counter-rotates so the assembly is
  upright in world again, fold = −(body pitch), wrapped. That is the law the pod gimbal
  already uses (`pod_target = -trick_pitch`).
- Schedule: **rear-style** — swing during the flip's 0.30–0.85 progress window through
  `fold_for()`, rigid otherwise. Wheelies, stoppies and balance tricks keep the fork
  rigid with the body and look mechanical. (See A2 for the alternative.)
- Keep `FrontFold` kinematic and posed with `set_rotation` each frame, exactly like
  `TrikeBody` pitch. The kinematic `SteerPivot` and the dynamic prismatic piston below it
  are unchanged, so no joint work.
- Put the pin low: head about 0.30 m above the axle and 0.20 m behind (fork length
  ~0.32, rake 22°, trail 4 cm), mirroring the rear pin's 0.47 m drop. A high pin makes
  the flipped root rise a lot, because the wheel hangs the full head height below it.
- Model the spar end as a clevis: two lugs at x ≈ ±0.30 straddling the crown, so the
  fork assembly can swing through the spar's line without intersecting it.
- Game side: `wheel_centers()` gains a front-fold term (front wheel = pitch-rotated pin
  + the rest offset of the wheel from the pin, rotated by pitch + front fold).
  `solve_level_pitch` and `solve_balance` already run at init, so `FLIP_TARGET`,
  `BACK_FLIP_TARGET` and the six balance angles re-solve themselves; `FOLD_FWD` /
  `FOLD_BACK` may need re-tuning for pod height. The same block is duplicated in
  `kart_controller.rhai`. This is the cost: a trick-system re-tune and a playtest.
- Result: a bicycle head that is a bicycle head in both poses, same rake and trail.
  In-universe it matches the folding rear and the gimballed pod.

#### A2. Same hinge, continuous counter-rotation

Fold = −pitch every frame, not just during flips. The head stays world-upright through
every wheelie and stoppie, like a caster on a pendulum, and the wheel always hangs
straight below the pin. Simplest law (two lines), and the front wheel then sits at a
fixed offset below the pin in world, which simplifies `wheel_centers()`. Visually odd
during a stoppie: the body rears up while the front end hangs limp. Kept as a variant;
A's schedule is preferred.

#### A3. Hinge at the axle instead of the head, with a telescoping spar

Rotate only the fork/head assembly about the wheel centre; the wheel's position relative
to the body never changes, so `wheel_centers()` and every solved pose stay exactly as
they are. But the spar from the ring to the head is then a rigid triangle with the forks
and cannot rotate; it would have to telescope from 0.45 m to about 0.9 m and hinge at
the ring. Two hinges, one slider and a hydraulic-looking spar. In-universe (there is
already a hydraulic piston) but the most mechanism of any option. Set aside unless the
trick re-tune in A proves too painful and the look of A is wanted.

### B. Front swingarm fold plus hub-centre steering

A folding front arm (like A) whose end is a hub housing with a vertical kingpin through
the wheel centre (like C). The fold keeps the kingpin vertical in world in both poses
(zero trail everywhere); the hub keeps everything inside the wheel radius. It combines
A's script cost with C's modelling cost, and C alone already survives the flip without
a fold. Only worth it if zero trail in both poses is wanted for its own sake.

### C. Hub-centre steering on a single-sided swingarm, no front fold — fallback

Move the steer axis inside the wheel, as on a Bimota Tesi or Yamaha GTS1000. A single-
sided arm runs from the ring anchor out to a fixed hub housing beside the wheel; the
wheel and a stub axle yaw about a body-vertical kingpin through the hub centre.

- Nothing sits more than ~0.16 m above or below the axle, so nothing can go underground.
  The wheel's position relative to the body is unchanged, so `wheel_centers()`, the flip
  targets and the balance angles are untouched. Steering stays `set_rotation(SteerPivot,
  0, steer, 0)` at the hub; the existing `steer_vis` sign flip handles inversion.
- Trail: 0 normal (the bicycle model's exact assumption), +14 cm flipped from the 25.6°
  tilt. Both believable.
- Pogo: there is no fork for the prismatic to slide along. Either a hinge at the arm's
  ring end (swingarm pogo; `HydraulicPiston` becomes a hinge with the stroke converted
  to degrees, ~3 lines in the joint block) or a short vertical strut inside the hub
  housing (keeps the prismatic; tight fit).
- Must be single-sided: a 0.32 m tyre at 35° lock sweeps to |x| = 0.30 at the axle line,
  so an arm end inside the wheel's sides collides, and a through-axle held from both
  sides cannot yaw. Left-side arm at x ≈ −0.36, forking off the ring.
- Cheapest on the game side; loses the fork silhouette and adds left-right asymmetry.

#### C2. Hub-centre, double-sided arm

Rejected on clearance: with this tyre width and lock the arm ends collide with the tyre
on the inside of the turn, and a housing spanning the wheel needs a through-axle, which
prevents yaw. Real hub-centre bikes get away with it because the tyre is narrow and the
lock is ~24°.

### D. Keep the raked head, shrink it, accept negative trail when flipped

Fork length ≤ 0.2 keeps the crown ~8 cm off the floor when flipped. Steering in the
flipped pose then has ~0.3 m negative trail (57° effective rake): the wheel sweeps
sideways under lock, which is the original complaint, now confined to the flipped
poses. No script changes beyond today's. Not recommended.

### E. Straighten the flipped pose to exactly 180°

Re-tune the rear fold constants and rear geometry so the flipped body is exactly
inverted (no 25.6° tilt). A body-vertical axis through the wheel centre then has zero
trail in both poses and option C needs no caveat. It is a trick-system change with
pod-height consequences, and it does nothing for a raked head (the trail reversal
remains). A refinement of C, not an option on its own.

### F. Body-symmetric "stubby" fork

A conventional fork whose crown sits inside the wheel radius so it cannot go
underground. Impossible: a crown must clear the tyre (radius 0.30 plus the tube), so
it sits ≥ 0.34 m above the axle and is underground when flipped. Rejected.

### G. Hoop or ring fork around the wheel

A symmetric fork with a crown above *and* below the wheel, or a ring around the tyre in
the wheel's plane (echoing the pod ring). Whatever is below the axle at more than the
wheel radius touches the ground; whatever is inside the wheel radius is F. Rejected.

### H. Keep today's raked head and mirror it in the scripts

Leave the geometry, and when flipped, draw the steer about a virtual vertical axis
through the contact patch (rotating the wheel entity as `kart_visuals.rhai` still does
with `PIVOT_WHEEL_F`). The crown still skims the floor and the forks still point the
wrong way; only the wheel's sweep is hidden. Rejected as a fix, though it is a useful
reminder that the wheel's *drawn* pivot can be decoupled from the model's axis.

### I. The cross-tube head (the rollback itself) as the answer

The 2026-09-04 design: vertical axis 0.45 m behind the contact patch, forks near
horizontal. Symmetric in its wrongness (+0.45 / −0.45 m trail), low enough to clear
the floor in every pose, and it has been driven. Not believable under lock in either
pose. The baseline to measure the others against; available today via `--front
cross_tube`.

### J. Two single wheels, one at each end

Give the flipped pose its own front wheel so nothing has to reverse. It changes the
vehicle (four wheels, two steer axes, twice the front-end mass) and the trick system
that assumes one single wheel and one pair. Out of scope.

### K. Steer by leaning the wheel (camber steer) with no yaw axis

A motorcycle-style lean-to-turn front wheel on a body-fixed axle. Symmetric under the
flip, but the trike has a paired rear axle and cannot lean, so the wheel would camber
against a flat body. It does not match the bicycle model's yaw. Rejected.

## 3. Comparison

| | trail normal | trail flipped | clears floor flipped | trick solver change | joint change | look | modelling |
|---|---|---|---|---|---|---|---|
| A front fold | +4 cm | +4 cm | yes | re-solve (auto) + fold constants | none | fork, kept | pin, clevis |
| A2 continuous | +4 cm | +4 cm | yes | simplified | none | fork hangs during wheelies | pin, clevis |
| A3 axle hinge | +4 cm | +4 cm | yes | none | two hinges + slider | fork + hydraulic spar | most |
| B fold + hub | 0 | 0 | yes | as A | as C | swingarm | arm, hub, pin |
| C hub-centre | 0 | +14 cm | yes | none | pogo → hinge or strut | swingarm, asymmetric | arm, hub |
| D short rake | +4 cm | −30 cm | barely | none | none | small fork | trivial |
| E straighten | 0 | 0 | with C | rear re-tune | as C | as C | as C |
| I cross-tube | −45 cm | +45 cm | yes | none | none | old | done |

## 4. Recommendation

Option A with the rear-style schedule, a low pin and a clevis spar. It is the only
design that is physically right in both poses, it reuses the rear's fold pattern and the
pod's counter-rotation law, and it keeps the look. Budget a trick-system re-tune. If
that re-tune proves painful, option C is the fallback that never touches the trick
solver. Everything else is either a compromise (D, I) or more mechanism for the same
result (A3, B).

## 5. What each candidate needs from ModelGen

| | A | C | D |
|---|---|---|---|
| new nodes | `FrontFold` empty, clevis lugs | `FrontArm`, `HubHousing`; drop forks / crown / stem | none |
| `TrikeSpec` | `front_pin` offset from the axle, `front_fold_deg` for previews | `arm_side`, `hub_housing_radius`, `kingpin_rake_deg` (0) | `fork_length` 0.2 |
| geometry export | `front_pin` (engine), `front_wheel_from_pin` | `kingpin` = wheel centre; `hub_housing` | unchanged |
| tests | pin ↔ wheel offset; upright when folded at −154° / +209° | nothing underground in the three poses; 35° lock clears the arm | crown clearance flipped |
| preview | `--front-fold <deg>` alongside `--steer` | `--steer` | `--steer` |

## 6. Verification for whichever is chosen

1. Unit test: for each of the three rest poses (pitch / fold from the table), no vertex
   of the front assembly below y = 0.02, and the steer axis meets the ground within
   0.15 m of the contact patch, on the trailing side (positive trail) for A.
2. `flint render` of a posed glb at each rest pose, 0° and 35° lock (extend `--steer`
   with `--pose flipped_fwd|flipped_back`, which applies pitch, fold and front fold).
3. Bench playtest [H]: flip, drive flipped at a crawl with full lock; the single wheel
   should pivot near its patch and the trike should arc about the paired axle.
