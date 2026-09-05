"""Trike — the three-wheeled stunt vehicle from the Trike game, rebuilt as a
parametric generator.

The reference asset (``Trike/models/TrikeTestProc.glb``) was hand-placed Blender
primitives: eight cylinders, an icosphere driver pod, a tilted torus body ring,
with wheel spokes bolted on afterwards by a raw-array script. This generator
builds the same vehicle the way an artist would — Add > Mesh > Cylinder, place,
apply transforms, parent — from one :class:`TrikeSpec`, so every dimension the
game script depends on lives in exactly one place and can be emitted as data
(:func:`trike_geometry`).

Coordinates are Blender's (Z up, the trike faces +Y). The glTF exporter turns
that into the engine's Y-up / -Z-forward frame. The node hierarchy and names are
the contract with ``trick_test.rhai`` (``trike__TrikeBody__FoldJoint__RearWheelL``
and friends), so do not rename nodes casually:

    TrikeBody (empty)
    ├── BodyRing, RearFrame (the spar from the ring out to the clevis), Clevis (two lugs straddling the crown)
    ├── GimbalYaw > GimbalPitch > GimbalRoll (empties at the pod centre)
    │   └── Capsule, Pilot (seated figure; rides the gimbal so it stays upright)
    │       └── Seat, Spine > {Neck, ShoulderR > ElbowR > HandR, PoleR, ...L}, YokeMount > Yoke > HandTargetR/L
    │           (pilot.py: the script leans Spine/Neck and turns Yoke; Flint's ik_two_bone keeps the hands on the bar)
    ├── FrontFold (hinge pin about X at the spar end; the whole steering assembly hangs from it)
    │   └── SteerHead (empty on the raked steer axis; rest rotation = rake about X, never animated)
    │       └── SteerPivot (empty at the head; its local Z *is* the steer axis)
    │           ├── Stem (head to fork crown), Frame (the crown cross-tube), ForkL, ForkR (the sleeves)
    │           └── HydraulicPiston (empty at the front axle; slides down the fork axis)
    │               └── PistonRodL, PistonRodR (hidden inside the forks at rest), FrontAxle, FrontWheel
    └── FoldJoint (hinge pin; its origin is the fold pivot)
        └── RearArm, RearAxle, RearWheelL, RearWheelR

Every pivot node except SteerHead (and the pilot's YokeMount) has an identity rest transform, so a script
may drive it with plain Euler ``set_rotation`` / ``set_position``: steering on
SteerPivot, pogo stroke on HydraulicPiston, pod counter-rotation on the gimbal
chain, the flip fold on FoldJoint, the front fold on FrontFold. SteerHead carries
the head-tube rake as a static rest rotation so that
``set_rotation(SteerPivot, 0, steer, 0)`` (which replaces rather than composes)
still turns about the raked axis. Phase 3 (engine joints) hangs physics on the
same nodes; Flint reads a joint's axis and anchor in the *child's* local frame,
so the front-end numbers in :func:`trike_geometry` are emitted SteerPivot-local.

FrontFold (2026-09-05) exists because a flip reverses the trail of any body-fixed
steer axis: in the flipped rest poses (body pitch −154° / +209°) the script
counter-rotates FrontFold by ``-pitch`` (wrapped), the same law the pod gimbal
uses, so the head is world-upright again with the same rake and trail. FrontFold
sits *above* SteerHead, so HydraulicPiston's SteerPivot-local prismatic axis and
anchor are untouched. :func:`pose_trike` applies those poses for previews and tests.

Front-end geometry is bicycle head geometry: the steer axis leans back
``rake_deg`` from vertical and meets the ground ``trail`` ahead of the front
contact patch; the fork legs run parallel to that axis, offset forward by
``fork_offset`` so they pass through the axle (a real fork's crown offset).

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import bpy

from modelgen.generators.pilot import PilotSpec, build_pilot, pilot_geometry, pose_pilot
from modelgen.generators.rim import RimSpec, build_rim
from modelgen.generators.tire import TireSpec, build_tire
from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.scene import (
    apply_transforms,
    ensure_object_mode,
    lowest_world_z,
    parent_to,
    select_only,
)

Vec3 = tuple[float, float, float]


# --- Materials --------------------------------------------------------------
# Names and values are those the engine already knows from the reference glb.

TRIKE_MATERIALS: dict[str, MaterialSpec] = {
    "Frame": MaterialSpec((0.8000074625015259, 0.016750197857618332, 0.0, 1.0), roughness=0.5),
    "Capsule": MaterialSpec((0.0, 0.37187299132347107, 0.8000074625015259, 1.0), roughness=0.5, alpha=0.5),
    # (The wheel's "Tire", "Rim" and "RimMarker" materials are textured and live in
    # TireSpec.material and RimSpec.material / .marker.)
    "Hub": MaterialSpec((0.8, 0.82, 0.85, 1.0), roughness=0.35, metallic=0.8, double_sided=False),
}


# --- Spec -------------------------------------------------------------------


@dataclass(frozen=True)
class TrikeSpec:
    """Every length the trike generator uses, in metres, Blender axes (Z up,
    +Y forward, +X the rider's right). Wheel, fold, rear-section and pod
    defaults are measured from the hand-built ``TrikeTestProc.glb`` (node
    translations verbatim from its JSON, primitive dimensions from the welded
    ``.blend`` source). The front end is derived from ``rake_deg``, ``trail``
    and ``fork_length`` instead (2026-09-05), so it no longer matches the
    reference on purpose."""

    # Wheels (all three share one tyre): axle along X.
    wheel_radius: float = 0.3
    wheel_width: float = 0.32055
    wheel_segments: int = 16  # tube sides; the tyre itself has its own TireSpec.segments
    front_wheel: Vec3 = (0.0, 1.4878756999969482, 0.29999998211860657)
    front_axle: Vec3 = (0.0, 1.4878753423690796, 0.30000001192092896)

    # Fold hinge (the pivot the rear section swings about) and the rear section
    # in *fold-joint-local* coordinates.
    fold_joint: Vec3 = (0.0, -0.2972758114337921, 0.7658533453941345)
    fold_pin_radius: float = 0.07596
    fold_pin_length: float = 0.08117
    rear_axle: Vec3 = (0.0, -0.3148484528064728, -0.4658532440662384)
    rear_axle_length: float = 1.82005
    track_half_width: float = 0.9000005125999451
    rear_wheel_z: float = -0.4658533036708832  # the wheels sit a hair off the axle line
    rear_wheel_y: float = -0.31484857201576233
    rear_arm_center: Vec3 = (0.0, -0.15169483423233032, -0.22708839178085327)
    rear_arm_length: float = 0.56733
    rear_arm_radius: float = 0.04041
    rear_arm_segments: int = 32

    # Front end. "raked": a bicycle-style steering head (2026-09-05). "cross_tube":
    # the earlier vertical-axis head on the frame cross-tube, kept so the shipped
    # asset can be rolled back with one flag. Both put the same node names under
    # SteerHead > SteerPivot, so the game scripts do not change between them.
    front_end: str = "raked"

    # Raked head: the steer axis leans ``rake_deg`` back from vertical and meets
    # the ground ``trail`` metres ahead of the front contact patch (positive
    # trail: the contact patch trails the axis). The fork legs run parallel to
    # the axis from the crown to the axle.
    rake_deg: float = 35.0              # chopper rake (2026-09-05): lowers the pin, and with the
    #                                     wheel extended when flipped it costs no wheelbase
    trail: float = 0.04
    fork_length: float = 0.50           # pin (steering head) to axle, along the axis
    # The head, top down: the fold pin at the head; a head tube hanging from it
    # (FrontFold's mesh, folds but never steers); the steerer inside that tube,
    # coming out below into the crown; the legs from the crown to the axle.
    head_tube_above: float = 0.04       # head tube above the pin (the bearing boss)
    head_tube_below: float = 0.08       # head tube below the pin
    head_tube_drop: float = 0.14        # crown below the pin; crown to axle is fork_length - this,
    #                                     which must stay >= wheel_radius + tube_radius
    steerer_top: float = 0.02           # the steerer starts this far below the pin, inside the tube
    fork_radius: float = 0.03758
    fork_x: tuple[float, float] = (-0.2170049399137497, 0.22477848827838898)  # leg centres, from the reference
    tube_radius: float = 0.04986        # crown / axle tubes
    tube_length: float = 0.50557        # front axle and the crown cross-tube
    piston_rod_radius: float = 0.025   # slides out of the fork sleeve on extension
    hydraulic_stroke: float = 0.15     # usable travel along the fork axis, metres
    frame_anchor: Vec3 = (0.0, 0.86, 0.46)  # where the spar leaves the body ring
    rear_frame_radius: float = 0.03682
    # Front fold (2026-09-05): the whole head hangs from a hinge pin about X at the
    # steering head (= the spar end). The spar ends in a clevis, two lugs either side
    # of the crown with the pin through both (one Clevis mesh, fixed to the body).
    front_pin_radius: float = 0.03      # the pin ends flush with the lugs' outer faces
    clevis_half_width: float = 0.31     # lug centre |x|; the inner faces clear ForkR (0.262) and the crown ends (0.253)
    clevis_reach: float = 0.15          # from the pin back along the spar to the clevis cross bar

    # Cross-tube head (front_end="cross_tube"), measured from the hand-built
    # reference: forks and the short frame stub all lean 15° back from vertical-
    # forward; the steer axis is world-vertical through the cross-tube centre.
    frame: Vec3 = (0.0, 1.039658546447754, 0.42391282320022583)
    fork_left: Vec3 = (-0.2170049399137497, 1.2489968538284302, 0.3658714294433594)
    fork_right: Vec3 = (0.22477848827838898, 1.2489968538284302, 0.3658714294433594)
    fork_lean_deg: float = 15.0
    cross_tube_fork_length: float = 0.51193
    rear_frame: Vec3 = (0.0, 0.9600415229797363, 0.4355461597442627)
    rear_frame_length: float = 0.20849

    # Driver pod and the ring it sits in.
    capsule: Vec3 = (0.0, 0.2992902398109436, 0.6000936031341553)
    capsule_radius: float = 0.57
    capsule_subdivisions: int = 3
    ring: Vec3 = (0.0, 0.3007098436355591, 0.6053922176361084)
    ring_major_radius: float = 0.61922
    ring_minor_radius: float = 0.06192
    ring_major_segments: int = 32
    ring_minor_segments: int = 12
    ring_tilt_deg: float = 15.0
    # The seated pilot inside the pod (None for an empty pod). Its joints are in
    # the pod's frame, so it lands on the gimbal with an identity transform.
    pilot: PilotSpec | None = field(default_factory=PilotSpec)

    # The tyre rubber (2026-09-05): profile, tread atlas and budget live in
    # TireSpec; its radius and width follow wheel_radius / wheel_width.
    tire: TireSpec = field(default_factory=TireSpec)
    # RimSpec; its barrel radius follows the tyre's bead. The once-per-revolution
    # marker is its spoke 0, pointing up at rest. Keep its faces within the fork
    # rods (|x| < 0.19 at the front axle).
    rim: RimSpec = field(default_factory=RimSpec)
    rim_clearance: float = 0.003  # barrel tucked this far inside the bead

    # Rendering: smooth faces meeting under 30° (the game asset since 2026-09-04);
    # False reproduces the flat-shaded hand-built reference exactly.
    smooth_shading: bool = True

    materials: dict[str, MaterialSpec] = field(default_factory=lambda: dict(TRIKE_MATERIALS))

    # -- Steering-head geometry (all derived; Blender frame) -----------------
    # Let u be the unit vector *up* the steer axis and n the unit normal to it
    # pointing forward. SteerHead's local Z is u and local Y is n, i.e. the head
    # is the identity frame rotated +rake about X.

    @property
    def raked(self) -> bool:
        if self.front_end not in ("raked", "cross_tube"):
            raise ValueError(f"front_end must be 'raked' or 'cross_tube', got {self.front_end!r}")
        return self.front_end == "raked"

    @property
    def head_rake_deg(self) -> float:
        """Rake actually built: the cross-tube head has a vertical axis."""
        return self.rake_deg if self.raked else 0.0

    @property
    def head_trail(self) -> float:
        """Where the steer axis meets the ground, ahead of the contact patch
        (negative for the cross-tube head, whose axis is well behind it)."""
        return self.trail if self.raked else self.frame[1] - self.front_wheel[1]

    @property
    def steer_axis(self) -> Vec3:
        """Unit vector down the steer axis, from the head toward the ground
        (``-u``)."""
        a = math.radians(self.head_rake_deg)
        return (0.0, math.sin(a), -math.cos(a))

    @property
    def _axis_up(self) -> Vec3:
        a = math.radians(self.rake_deg)
        return (0.0, -math.sin(a), math.cos(a))

    @property
    def _axis_normal(self) -> Vec3:
        a = math.radians(self.rake_deg)
        return (0.0, math.cos(a), math.sin(a))

    @property
    def ground_point(self) -> Vec3:
        """Where the steer axis meets the ground: ``trail`` ahead of the front
        contact patch."""
        return (0.0, self.front_wheel[1] + self.trail, 0.0)

    @property
    def fork_offset(self) -> float:
        """Perpendicular distance from the steer axis forward to the fork legs
        (and the axle): ``R sin(rake) - trail cos(rake)``."""
        a = math.radians(self.rake_deg)
        return self.wheel_radius * math.sin(a) - self.trail * math.cos(a)

    @property
    def axle_along_axis(self) -> float:
        """Distance up the axis from the ground point to the axle's foot."""
        a = math.radians(self.rake_deg)
        return self.wheel_radius * math.cos(a) + self.trail * math.sin(a)

    @property
    def steer_head(self) -> Vec3:
        """The steering head: on the axis, level with the fork tops (or the
        cross-tube centre for the legacy front end)."""
        if not self.raked:
            return self.frame
        s = self.axle_along_axis + self.fork_length
        g, u = self.ground_point, self._axis_up
        return (g[0] + u[0] * s, g[1] + u[1] * s, g[2] + u[2] * s)

    @property
    def steer_pivot(self) -> Vec3:
        """SteerPivot sits on the head (kept for older callers)."""
        return self.steer_head

    # -- Front fold ----------------------------------------------------------

    @property
    def front_pin(self) -> Vec3:
        """FrontFold's origin: the hinge about X the whole steering assembly hangs
        from. It is the steering head itself (on the steer axis), so every head
        derivation above still holds; the cross-tube build hinges at its frame."""
        return self.steer_head if self.raked else self.frame

    @property
    def front_pin_from_axle(self) -> Vec3:
        return tuple(p - a for p, a in zip(self.front_pin, self.front_axle))

    @property
    def front_wheel_from_pin(self) -> Vec3:
        """The front wheel centre relative to the pin, body frame at rest. A script
        rotates this by the front fold (then the body pitch) to place the wheel."""
        return tuple(w - p for w, p in zip(self.front_wheel, self.front_pin))

    @property
    def spar_direction(self) -> Vec3:
        """Unit vector from the ring anchor out to the pin."""
        d = tuple(p - a for p, a in zip(self.front_pin, self.frame_anchor))
        n = math.sqrt(sum(c * c for c in d))
        return tuple(c / n for c in d)

    @property
    def clevis_root(self) -> Vec3:
        """Where the spar ends and the clevis cross bar sits: ``clevis_reach``
        back from the pin along the spar."""
        u = self.spar_direction
        return tuple(p - u_i * self.clevis_reach for p, u_i in zip(self.front_pin, u))

    @property
    def front_pin_length(self) -> float:
        """The pin spans both lugs, flush with their outer faces."""
        return 2.0 * (self.clevis_half_width + self.rear_frame_radius)

    @property
    def front_fold_extended_deg(self) -> float:
        """Extra front fold that mirrors the head front-to-back (with a 180° steer
        swivel), so the wheel hangs *away* from the body when flipped: the flipped
        rest law is ``-pitch + front_fold_extended_deg``, wrapped."""
        return -2.0 * self.head_rake_deg

    @property
    def fork_crown(self) -> Vec3:
        """The crown cross-tube centre: the head pushed forward by the offset."""
        h, n, o = self.steer_head, self._axis_normal, self.fork_offset
        return (h[0] + n[0] * o, h[1] + n[1] * o, h[2] + n[2] * o)

    @property
    def fork_axis(self) -> Vec3:
        """Unit vector down the fork legs in SteerPivot-local coordinates. Raked:
        the legs are parallel to the steer axis, which is local -Z. Cross-tube:
        SteerPivot is an identity frame, so this is the world-space 15° lean."""
        if self.raked:
            return (0.0, 0.0, -1.0)
        a = math.radians(self.fork_lean_deg)
        return (0.0, math.cos(a), -math.sin(a))

    @property
    def piston_rest_local(self) -> Vec3:
        """The front axle (HydraulicPiston's rest position) in SteerPivot-local
        coordinates."""
        if self.raked:
            return (0.0, self.fork_offset, -self.fork_length)
        return tuple(a - h for a, h in zip(self.front_axle, self.frame))

    @property
    def rear_arm_angle(self) -> float:
        """Lean of the rear arm (radians about X) so it runs from the fold pivot
        down to the rear axle."""
        _, y, z = self.rear_axle
        return -math.atan2(-y, -z)


def trike_spec(**overrides) -> TrikeSpec:
    return TrikeSpec(**overrides)


# The trick system's rest poses (engine frame, degrees): body pitch about X and
# the rear fold. The front fold at each is -pitch - 2*rake wrapped, plus a 180°
# steer swivel, so the head is the mirror of its rest pose: level with the world
# and the wheel hanging away from the body. Pitches are what trick_test.rhai's
# level solver gives for this geometry (front and rear wheels level, rear folds
# FOLD_FWD -120 / FOLD_BACK -140); the wheel hangs the same distance below the
# pin whether tucked or extended, so the pitch does not depend on that choice.
REST_POSES: dict[str, tuple[float, float]] = {
    "normal": (0.0, 0.0),
    "flipped_fwd": (-169.4, -120.0),
    "flipped_back": (193.9, -140.0),
}


def wrap_deg(a: float) -> float:
    """Wrap an angle into (-180, 180], as the script's pod law does."""
    return -((-a + 180.0) % 360.0 - 180.0)


# --- Building blocks (Add > Mesh > …, then Ctrl+A) --------------------------


def _finish(obj, name: str, material: str | None, spec: TrikeSpec):
    obj.name = name
    obj.data.name = name
    if material is not None:
        obj.data.materials.append(make_material_from_spec(material, spec.materials[material]))
    return obj


def _add_cylinder(name, *, radius, depth, segments, location, rotation=(0.0, 0.0, 0.0),
                  phase_deg: float = 0.0, material=None, spec=None, cap="NGON"):
    """A cylinder whose axis is Blender's Z rotated by ``rotation`` (Euler XYZ,
    radians). ``phase_deg`` spins it about its own axis afterwards, for matching a
    reference whose polygon sits between the default vertices. Rotation is applied
    into the mesh so the object rests at identity."""
    ensure_object_mode()
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=segments, radius=radius, depth=depth, location=location, rotation=rotation,
        end_fill_type=cap,
    )
    obj = bpy.context.active_object
    apply_transforms(obj)
    if phase_deg:
        axis = _axis_after(rotation)
        obj.rotation_euler = tuple(a * math.radians(phase_deg) for a in axis)
        apply_transforms(obj)
    return _finish(obj, name, material, spec)


def _axis_after(rotation) -> Vec3:
    """Unit direction of a Z-axis primitive after ``rotation`` (Euler XYZ)."""
    from mathutils import Euler, Vector

    v = Euler(rotation, "XYZ").to_matrix() @ Vector((0.0, 0.0, 1.0))
    return (v.x, v.y, v.z)


def _along_x():
    return (0.0, math.radians(90.0), 0.0)


def _tube_x(name, *, radius, depth, location, spec, material="Frame", segments=None,
            phase_deg=0.0, cap="NGON"):
    """A tube lying along X (axles, the main frame member)."""
    return _add_cylinder(
        name, radius=radius, depth=depth, segments=segments or spec.wheel_segments,
        location=location, rotation=_along_x(), phase_deg=phase_deg, material=material, spec=spec,
        cap=cap,
    )


def _leaning_tube(name, *, radius, depth, location, lean_deg, spec, material="Frame"):
    """A tube standing roughly along Y, leaned ``lean_deg`` back from vertical-
    forward (the cross-tube front end's fork legs and frame stub)."""
    return _add_cylinder(
        name, radius=radius, depth=depth, segments=spec.wheel_segments, location=location,
        rotation=(math.radians(90.0 - lean_deg), 0.0, 0.0), material=material, spec=spec,
    )


def _tube_z(name, *, radius, depth, location, spec, material="Frame"):
    """A tube standing along Z (fork legs and piston rods, built in the raked
    head's local frame)."""
    return _add_cylinder(
        name, radius=radius, depth=depth, segments=spec.wheel_segments, location=location,
        material=material, spec=spec,
    )


def _tube_y(name, *, radius, depth, location, spec, material="Frame"):
    """A tube lying along Y (the stem from the head to the fork crown)."""
    return _add_cylinder(
        name, radius=radius, depth=depth, segments=spec.wheel_segments, location=location,
        rotation=(math.radians(-90.0), 0.0, 0.0), material=material, spec=spec,
    )


def _tube_between(name, a: Vec3, b: Vec3, *, radius, spec, material="Frame"):
    """A tube from point ``a`` to point ``b`` (the frame spar)."""
    from mathutils import Vector

    va, vb = Vector(a), Vector(b)
    d = vb - va
    rot = d.to_track_quat("Z", "Y").to_euler("XYZ")
    return _add_cylinder(
        name, radius=radius, depth=d.length, segments=spec.wheel_segments,
        location=tuple((va + vb) / 2.0), rotation=tuple(rot), material=material, spec=spec,
    )


def _build_wheel(name: str, location: Vec3, spec: TrikeSpec):
    """A wheel is a tyre and an alloy rim joined into one mesh, so the engine
    sees one node with three materials (tyre, rim, marker spoke). Built at the
    origin — the join is in tyre space — then moved into place."""
    tire_spec = replace(spec.tire, radius=spec.wheel_radius, width=spec.wheel_width)
    tire = build_tire(name, tire_spec)
    rim = build_rim(f"{name}_rim", replace(spec.rim, radius=tire_spec.bead_radius - spec.rim_clearance))

    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    rim.select_set(True)
    tire.select_set(True)
    bpy.context.view_layer.objects.active = tire
    bpy.ops.object.join()
    tire.location = location
    return tire


# --- The vehicle ------------------------------------------------------------


def build_trike(spec: TrikeSpec | None = None, name: str = "TrikeBody"):
    """Build the trike and return its root empty (``TrikeBody``)."""
    spec = spec or TrikeSpec()
    ensure_object_mode()

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
    root = bpy.context.active_object
    root.name = name

    # -- Body: the ring the pod sits in, and the pod ------------------------
    bpy.ops.mesh.primitive_torus_add(
        major_segments=spec.ring_major_segments, minor_segments=spec.ring_minor_segments,
        major_radius=spec.ring_major_radius, minor_radius=spec.ring_minor_radius,
        location=spec.ring, rotation=(-math.radians(spec.ring_tilt_deg), 0.0, 0.0),
    )
    ring = bpy.context.active_object
    apply_transforms(ring)
    _finish(ring, "BodyRing", "Frame", spec)

    gimbal = []
    for axis in ("Yaw", "Pitch", "Roll"):
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=spec.capsule)
        gimbal.append(bpy.context.active_object)
        gimbal[-1].name = f"Gimbal{axis}"

    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=spec.capsule_subdivisions, radius=spec.capsule_radius,
        location=spec.capsule, rotation=(-math.radians(spec.ring_tilt_deg), 0.0, 0.0),
    )  # the pod was tilted together with its ring
    capsule = bpy.context.active_object
    apply_transforms(capsule)
    _finish(capsule, "Capsule", "Capsule", spec)
    pilot = build_pilot(spec.pilot, location=spec.capsule) if spec.pilot else None

    # -- Front end, hung from the front fold hinge ---------------------------
    if spec.raked:
        front_fold, root_front = _build_raked_front(spec)
    else:
        front_fold, root_front = _build_cross_tube_front(spec)

    # -- Rear section, hung from the fold hinge ------------------------------
    fold = _tube_x("FoldJoint", radius=spec.fold_pin_radius, depth=spec.fold_pin_length,
                   location=spec.fold_joint, spec=spec, material=None)
    # Rear parts are specified fold-local; place them in world space and let
    # parenting (which keeps the world transform) turn that back into local.
    at_fold = lambda v: tuple(a + b for a, b in zip(spec.fold_joint, v))  # noqa: E731
    rear_arm = _add_cylinder(
        "RearArm", radius=spec.rear_arm_radius, depth=spec.rear_arm_length,
        segments=spec.rear_arm_segments, location=at_fold(spec.rear_arm_center),
        rotation=(spec.rear_arm_angle, 0.0, 0.0), material=None, spec=spec,
    )
    rear_axle = _tube_x("RearAxle", radius=spec.tube_radius, depth=spec.rear_axle_length,
                        location=at_fold(spec.rear_axle), spec=spec)
    wheel_l = _build_wheel("RearWheelL", at_fold((-spec.track_half_width, spec.rear_wheel_y, spec.rear_wheel_z)), spec)
    wheel_r = _build_wheel("RearWheelR", at_fold((spec.track_half_width, spec.rear_wheel_y, spec.rear_wheel_z)), spec)

    # -- Hierarchy (a parent must be parented before its own children) ----------
    for child in (ring, *root_front, fold, front_fold, gimbal[0]):
        parent_to(child, root)
    parent_to(gimbal[1], gimbal[0])
    parent_to(gimbal[2], gimbal[1])
    parent_to(capsule, gimbal[2])
    if pilot is not None:
        parent_to(pilot, gimbal[2])
    for child in (rear_arm, rear_axle, wheel_l, wheel_r):
        parent_to(child, fold)

    if spec.smooth_shading:
        for obj in root.children_recursive:
            if obj.type == "MESH":
                select_only(obj)
                bpy.ops.object.shade_smooth_by_angle(angle=math.radians(30.0))

    select_only(root)
    bpy.context.view_layer.update()  # so callers can read matrix_world at once
    return root


def _join(keep, parts):
    """Ctrl+J: join ``parts`` into ``keep`` (which keeps its name and origin)."""
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    keep.select_set(True)
    bpy.context.view_layer.objects.active = keep
    bpy.ops.object.join()
    return keep


def _build_clevis(spec: TrikeSpec):
    """The spar's end: a cross bar at the clevis root, a lug either side out to
    the pin, and the pin through both lugs, joined into one ``Clevis`` mesh
    (like a wheel's tyre + spokes). All of it is fixed to the body."""
    w, r = spec.clevis_half_width, spec.rear_frame_radius
    root, pin = spec.clevis_root, spec.front_pin
    bar = _tube_x("Clevis", radius=r, depth=2.0 * (w + r), location=root, spec=spec)
    parts = [
        _tube_between(f"Clevis_lug{side}", (x, root[1], root[2]), (x, pin[1], pin[2]),
                      radius=r, spec=spec)
        for side, x in (("L", -w), ("R", w))
    ]
    parts.append(_tube_x("Clevis_pin", radius=spec.front_pin_radius, depth=spec.front_pin_length,
                         location=pin, spec=spec, material="Hub"))
    return _join(bar, parts)


def _build_raked_front(spec: TrikeSpec):
    """The bicycle-style head on its fold hinge. Returns ``(FrontFold, meshes to
    parent to the root)``."""
    # The spar runs from the body ring out to the clevis, which straddles the crown.
    rear_frame = _tube_between("RearFrame", spec.frame_anchor, spec.clevis_root,
                               radius=spec.rear_frame_radius, spec=spec)
    clevis = _build_clevis(spec)

    # The head tube and the fork assembly are built at the origin in the head's
    # local frame (Z up the steer axis, Y forward perpendicular to it), parented
    # while everything is still at identity, and only then placed as one piece
    # by moving FrontFold to the pin. That leaves every node under FrontFold with
    # an identity local rotation (SteerHead excepted: it carries the rake) and
    # SteerHead at an exact zero offset from the pin.
    #
    # FrontFold's mesh is the head tube: it hangs from the pin on the steer
    # axis and folds with it but never steers. The rake is baked into its mesh
    # so the node itself rests at identity, like every other pivot.
    above, below = spec.head_tube_above, spec.head_tube_below
    front_fold = _tube_z("FrontFold", radius=spec.tube_radius, depth=above + below,
                         location=(0.0, 0.0, (above - below) / 2.0), spec=spec)
    apply_transforms(front_fold, location=True)  # origin back at the pin
    front_fold.rotation_euler = (math.radians(spec.rake_deg), 0.0, 0.0)
    apply_transforms(front_fold)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
    head = bpy.context.active_object
    head.name = "SteerHead"
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
    steer = bpy.context.active_object
    steer.name = "SteerPivot"
    o, L, d, t = spec.fork_offset, spec.fork_length, spec.head_tube_drop, spec.steerer_top
    # The steerer runs down the axis inside the head tube, comes out below it
    # and jogs forward into the crown: one Stem mesh.
    stem = _tube_z("Stem", radius=spec.fork_radius, depth=d - t, location=(0.0, 0.0, -(d + t) / 2.0), spec=spec)
    stub = _tube_y("Stem_stub", radius=spec.fork_radius, depth=o, location=(0.0, o / 2.0, -d), spec=spec)
    _join(stem, [stub])
    frame = _tube_x("Frame", radius=spec.tube_radius, depth=spec.tube_length,
                    location=(0.0, o, -d), spec=spec)  # the fork crown
    leg = L - d  # crown to axle
    fork_l = _tube_z("ForkL", radius=spec.fork_radius, depth=leg, location=(spec.fork_x[0], o, -(L + d) / 2.0), spec=spec)
    fork_r = _tube_z("ForkR", radius=spec.fork_radius, depth=leg, location=(spec.fork_x[1], o, -(L + d) / 2.0), spec=spec)
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=spec.piston_rest_local)
    piston = bpy.context.active_object
    piston.name = "HydraulicPiston"
    rod_l = _tube_z("PistonRodL", radius=spec.piston_rod_radius, depth=leg,
                    location=(spec.fork_x[0], o, -(L + d) / 2.0), spec=spec, material="Hub")
    rod_r = _tube_z("PistonRodR", radius=spec.piston_rod_radius, depth=leg,
                    location=(spec.fork_x[1], o, -(L + d) / 2.0), spec=spec, material="Hub")
    front_axle = _tube_x("FrontAxle", radius=spec.tube_radius, depth=spec.tube_length,
                         location=spec.piston_rest_local, spec=spec)
    front_wheel = _build_wheel("FrontWheel", spec.piston_rest_local, spec)
    # The whole assembly is raked below, which would tilt the tyre polygon and
    # the spoke marker with it; counter-rotate the wheel mesh so that at rest a
    # tyre vertex sits on the ground and the marker points up, as on the rear.
    front_wheel.rotation_euler = (-math.radians(spec.rake_deg), 0.0, 0.0)
    apply_transforms(front_wheel)
    for child in (stem, frame, fork_l, fork_r, piston):
        parent_to(child, steer)
    for child in (rod_l, rod_r, front_axle, front_wheel):
        parent_to(child, piston)
    parent_to(steer, head)
    head.rotation_euler = (math.radians(spec.rake_deg), 0.0, 0.0)
    bpy.context.view_layer.update()  # parent_to reads cached world matrices
    parent_to(head, front_fold)
    front_fold.location = spec.front_pin
    bpy.context.view_layer.update()
    return front_fold, (rear_frame, clevis)


def _build_cross_tube_front(spec: TrikeSpec):
    """The 2026-09-04 front end: a vertical steer axis on the frame cross-tube,
    forks reaching forward and down to the axle. Kept for rollback. FrontFold and
    SteerHead are identity empties here so the entity paths match the raked build."""
    frame = _tube_x("Frame", radius=spec.tube_radius, depth=spec.tube_length,
                    location=spec.frame, spec=spec)
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
    front_fold = bpy.context.active_object
    front_fold.name = "FrontFold"
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
    head = bpy.context.active_object
    head.name = "SteerHead"
    parent_to(head, front_fold)  # both at the origin: an exact zero local offset
    front_fold.location = spec.frame
    head.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=spec.frame)
    steer = bpy.context.active_object
    steer.name = "SteerPivot"
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=spec.front_axle)
    piston = bpy.context.active_object
    piston.name = "HydraulicPiston"
    L, lean = spec.cross_tube_fork_length, spec.fork_lean_deg
    rod_l = _leaning_tube("PistonRodL", radius=spec.piston_rod_radius, depth=L,
                          location=spec.fork_left, lean_deg=lean, spec=spec, material="Hub")
    rod_r = _leaning_tube("PistonRodR", radius=spec.piston_rod_radius, depth=L,
                          location=spec.fork_right, lean_deg=lean, spec=spec, material="Hub")
    rear_frame = _leaning_tube("RearFrame", radius=spec.rear_frame_radius,
                               depth=spec.rear_frame_length, location=spec.rear_frame,
                               lean_deg=lean, spec=spec)
    fork_l = _leaning_tube("ForkL", radius=spec.fork_radius, depth=L, location=spec.fork_left,
                           lean_deg=lean, spec=spec)
    fork_r = _leaning_tube("ForkR", radius=spec.fork_radius, depth=L, location=spec.fork_right,
                           lean_deg=lean, spec=spec)
    front_axle = _tube_x("FrontAxle", radius=spec.tube_radius, depth=spec.tube_length,
                         location=spec.front_axle, spec=spec)
    front_wheel = _build_wheel("FrontWheel", spec.front_wheel, spec)
    for child in (fork_l, fork_r, piston):
        parent_to(child, steer)
    for child in (rod_l, rod_r, front_axle, front_wheel):
        parent_to(child, piston)
    parent_to(steer, head)
    return front_fold, (frame, rear_frame)


# --- Posing (previews and tests; the game script does this at runtime) ------


def pose_trike(root, *, pitch_deg: float = 0.0, fold_deg: float = 0.0,
               front_fold_deg: float | None = None, steer_deg: float = 0.0,
               extended: bool = True, ground: bool = True,
               lean: tuple[float, float] = (0.0, 0.0), pilot_spec: PilotSpec | None = None) -> float:
    """Pose the built trike the way ``trick_test.rhai`` does: body pitch about X
    on the root, the rear fold on FoldJoint, the front fold on FrontFold, and
    steer about SteerPivot's local Z. When ``front_fold_deg`` is None and the
    body is pitched, the flipped-rest law applies: ``extended`` (the default)
    folds by ``-pitch - 2*rake`` and swivels the steering 180°, the mirror of
    the rest head with the wheel hanging away from the body; otherwise it folds
    by ``-pitch`` and the head stands upright with the wheel tucked toward the
    body. With ``ground`` the root is then dropped so the lowest wheel touches
    z = 0. The pilot turns the yoke toward the same lock (before any swivel) and
    leans by ``lean`` = (pitch back-positive, roll right-positive), see
    :func:`modelgen.generators.pilot.pose_pilot`. All zeros restores the rest
    pose. Returns the front fold applied."""
    nodes = {o.name: o for o in root.children_recursive}
    stick = steer_deg  # the pilot's lock: the stick, not the swivelled fork
    for name in ("FoldJoint", "FrontFold", "SteerHead", "SteerPivot"):
        if name not in nodes:
            raise ValueError(f"{root.name} has no {name} to pose")
    if front_fold_deg is None:
        rake = math.degrees(nodes["SteerHead"].rotation_euler.x)
        if pitch_deg != 0.0 and extended:
            front_fold_deg = wrap_deg(-pitch_deg - 2.0 * rake)
            steer_deg += 180.0
        else:
            front_fold_deg = wrap_deg(-pitch_deg)
    root.rotation_euler = (math.radians(pitch_deg), 0.0, 0.0)
    root.location = (0.0, 0.0, 0.0)
    nodes["FoldJoint"].rotation_euler = (math.radians(fold_deg), 0.0, 0.0)
    nodes["FrontFold"].rotation_euler = (math.radians(front_fold_deg), 0.0, 0.0)
    nodes["SteerPivot"].rotation_euler = (0.0, 0.0, math.radians(steer_deg))
    if "Pilot" in nodes:
        pose_pilot(nodes["Pilot"], pilot_spec, steer_deg=stick, lean_pitch_deg=lean[0], lean_roll_deg=lean[1])
    bpy.context.view_layer.update()
    if ground:
        wheels = [nodes[n] for n in ("FrontWheel", "RearWheelL", "RearWheelR")]
        drop = min(lowest_world_z(w) for w in wheels)
        if abs(drop) > 1e-6:  # the rest pose already touches; keep it exactly at the origin
            root.location.z -= drop
            bpy.context.view_layer.update()
    return front_fold_deg


# --- Geometry the game script needs ----------------------------------------


def trike_geometry(spec: TrikeSpec | None = None) -> dict:
    """The numbers ``trick_test.rhai`` hardcodes, in the engine's frame (Y up,
    +Z rearward), derived from the spec so they can never drift from the mesh."""
    spec = spec or TrikeSpec()

    def engine(v: Vec3) -> dict:
        x, y, z = v
        return {"x": x + 0.0, "y": z + 0.0, "z": (-y) + 0.0}  # "+ 0.0" folds -0.0 to 0.0

    fold = engine(spec.fold_joint)
    rear_local = engine((0.0, spec.rear_wheel_y, spec.rear_wheel_z))
    return {
        # Steering head, engine frame. The steer axis leans `rake_deg` back and
        # meets the ground `trail` ahead of the front contact patch.
        "steer_head": engine(spec.steer_head),
        "steer_pivot": engine(spec.steer_pivot),  # same point; kept for older readers
        "steer_axis": engine(spec.steer_axis),  # unit, head -> ground
        "front_end": spec.front_end,
        "rake_deg": spec.head_rake_deg,
        "trail": spec.head_trail,
        "fork_offset": spec.fork_offset if spec.raked else 0.0,
        "fork_length": spec.fork_length if spec.raked else spec.cross_tube_fork_length,
        # The piston's rest position and slide axis are *SteerPivot-local*:
        # that frame is rotated by the rake, and Flint authors a joint's axis and
        # anchor in the child's local frame (HydraulicPiston is an identity
        # empty under SteerPivot, so its frame is SteerPivot's).
        "piston_rest": engine(spec.piston_rest_local),
        "fork_axis": engine(spec.fork_axis),  # unit, head -> axle; positive extension
        "hydraulic_stroke": spec.hydraulic_stroke,
        "wheel_radius": spec.wheel_radius,
        "wheel_deg_per_m": 360.0 / (2.0 * math.pi * spec.wheel_radius),
        "front_wheel": engine(spec.front_wheel),
        # The front fold hinge and the wheel's rest offset from it (body frame):
        # front_wheel == front_pin + front_wheel_from_pin at rest, and a script
        # rotates the offset by the front fold before the body pitch, as it does
        # rear_wheel_from_fold about fold_joint.
        "front_pin": engine(spec.front_pin),
        "front_wheel_from_pin": engine(spec.front_wheel_from_pin),
        "fold_joint": fold,
        "rear_wheel_from_fold": rear_local,
        "rear_wheel_rest": {
            "x": 0.0,
            "y": fold["y"] + rear_local["y"],
            "z": fold["z"] + rear_local["z"],
        },
        "capsule": engine(spec.capsule),
        "pilot": pilot_geometry(spec.pilot) if spec.pilot else None,
        "track_half_width": spec.track_half_width,
    }


def geometry_toml(spec: TrikeSpec | None = None) -> str:
    """:func:`trike_geometry` as a TOML sidecar next to the exported model."""
    geo = trike_geometry(spec)
    lines = [
        "# Generated by ModelGen scripts/generate_trike.py — engine frame (Y up, +Z rear).",
        "# trick_test.rhai's wheel_centers()/CG constants should agree with these.",
        f"wheel_radius = {geo['wheel_radius']:.6f}",
        f"wheel_deg_per_m = {geo['wheel_deg_per_m']:.4f}",
        f"track_half_width = {geo['track_half_width']:.6f}",
    ]
    lines.append(f"hydraulic_stroke = {geo['hydraulic_stroke']:.6f}")
    lines += [
        f'front_end = "{geo["front_end"]}"',
        f"rake_deg = {geo['rake_deg']:.6f}",
        f"trail = {geo['trail']:.6f}",
        f"fork_offset = {geo['fork_offset']:.6f}",
        f"fork_length = {geo['fork_length']:.6f}",
        "# piston_rest and fork_axis are SteerPivot-local (that frame carries the rake).",
        "# front_wheel_from_pin is body-frame at rest: rotate it by the front fold, then the pitch.",
    ]
    for key in ("front_wheel", "front_pin", "front_wheel_from_pin", "fold_joint",
                "rear_wheel_from_fold", "rear_wheel_rest", "capsule",
                "steer_head", "steer_pivot", "steer_axis", "piston_rest", "fork_axis"):
        v = geo[key]
        lines += ["", f"[{key}]", f"x = {v['x']:.6f}", f"y = {v['y']:.6f}", f"z = {v['z']:.6f}"]
    if geo["pilot"]:
        p = geo["pilot"]
        lines += ["", "# The pilot, Pilot-local (the Pilot node rides GimbalRoll at the pod centre).",
                  "# Points are engine frame; the script leans Spine, turns Yoke and arms ik_two_bone.",
                  "[pilot]"]
        for key in ("yoke_ratio", "lean_back_max_deg", "lean_fwd_max_deg", "lean_roll_max_deg",
                    "twist_ratio", "look_ratio", "upper_len", "fore_len"):
            lines.append(f"{key} = {p[key]:.6f}")
        for key in ("hip", "neck", "shoulder", "elbow", "hand", "pole", "yoke_centre", "yoke_axis"):
            v = p[key]
            lines.append(f"{key} = [{v['x']:.6f}, {v['y']:.6f}, {v['z']:.6f}]")
    return "\n".join(lines) + "\n"


RHAI_BEGIN = "// ── BEGIN generated trike geometry (ModelGen scripts/generate_trike.py) ──"
RHAI_END = "// ── END generated trike geometry ──"


def geometry_rhai(spec: TrikeSpec | None = None) -> str:
    """The same numbers as Rhai functions. Script functions cannot see module
    variables, so ``wheel_centers()`` and friends call ``geo_*()`` instead of
    carrying literals; :func:`splice_rhai` keeps the block current in a script."""
    geo = trike_geometry(spec)
    pairs = [
        ("geo_wheel_r", geo["wheel_radius"]),
        ("geo_wheel_deg_per_m", geo["wheel_deg_per_m"]),
        ("geo_front_wheel_y", geo["front_wheel"]["y"]),
        ("geo_front_wheel_z", geo["front_wheel"]["z"]),
        ("geo_front_pin_y", geo["front_pin"]["y"]),
        ("geo_front_pin_z", geo["front_pin"]["z"]),
        ("geo_front_wheel_from_pin_y", geo["front_wheel_from_pin"]["y"]),
        ("geo_front_wheel_from_pin_z", geo["front_wheel_from_pin"]["z"]),
        ("geo_fold_y", geo["fold_joint"]["y"]),
        ("geo_fold_z", geo["fold_joint"]["z"]),
        ("geo_rear_from_fold_y", geo["rear_wheel_from_fold"]["y"]),
        ("geo_rear_from_fold_z", geo["rear_wheel_from_fold"]["z"]),
        ("geo_capsule_y", geo["capsule"]["y"]),
        ("geo_capsule_z", geo["capsule"]["z"]),
        ("geo_piston_rest_y", geo["piston_rest"]["y"]),
        ("geo_piston_rest_z", geo["piston_rest"]["z"]),
        ("geo_fork_axis_y", geo["fork_axis"]["y"]),
        ("geo_fork_axis_z", geo["fork_axis"]["z"]),
        ("geo_hydraulic_stroke", geo["hydraulic_stroke"]),
        ("geo_steer_head_y", geo["steer_head"]["y"]),
        ("geo_steer_head_z", geo["steer_head"]["z"]),
        ("geo_steer_axis_y", geo["steer_axis"]["y"]),
        ("geo_steer_axis_z", geo["steer_axis"]["z"]),
        ("geo_rake_deg", geo["rake_deg"]),
        ("geo_trail", geo["trail"]),
    ]
    if geo["pilot"]:
        p = geo["pilot"]
        pairs += [
            ("pilot_yoke_ratio", p["yoke_ratio"]),
            ("pilot_lean_back_max_deg", p["lean_back_max_deg"]),
            ("pilot_lean_fwd_max_deg", p["lean_fwd_max_deg"]),
            ("pilot_lean_roll_max_deg", p["lean_roll_max_deg"]),
            ("pilot_twist_ratio", p["twist_ratio"]),
            ("pilot_look_ratio", p["look_ratio"]),
        ]
    lines = [RHAI_BEGIN,
             "// Engine frame (Y up, +Z rear). Do not edit; regenerate from the TrikeSpec.",
             "// piston_rest and fork_axis are SteerPivot-local (SteerHead carries the rake).",
             "// front_wheel_from_pin is body-frame at rest: rotate by the front fold, then the pitch.",
             "// Flipped rest law (wheel extended): front fold = -pitch - 2*geo_rake_deg(), steer + 180.",
             "// Pilot (under GimbalRoll): Yoke set_rotation(0, -pilot_yoke_ratio()*steering*lock, 0);",
             "// Spine set_rotation(pitch back+, pilot_twist_ratio()*yoke, -roll right+); Neck yaw pilot_look_ratio()*yoke;",
             "// ElbowR/L carry ik_two_bone (target HandTargetR/L under Yoke, pole PoleR/L, tip HandR/L)."]
    lines += [f"fn {name}() {{ {value:.6f} }}" for name, value in pairs]
    lines.append(RHAI_END)
    return "\n".join(lines) + "\n"


def splice_rhai(path, spec: TrikeSpec | None = None) -> bool:
    """Replace the generated block in a Rhai script (between the markers), or
    insert it after the leading comment header if absent. Returns True if the
    file changed."""
    from pathlib import Path

    path = Path(path)
    # Bytes in, bytes out: the scripts are LF-only and contain box-drawing
    # characters, and text mode on Windows would rewrite every newline as CRLF.
    text = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    block = geometry_rhai(spec).replace("\n", nl)
    if RHAI_BEGIN in text and RHAI_END in text:
        start = text.index(RHAI_BEGIN)
        end = text.index(RHAI_END) + len(RHAI_END)
        if text.startswith(nl, end):
            end += len(nl)
        new = text[:start] + block + text[end:]
    else:
        lines = text.splitlines(keepends=True)
        i = 0
        while i < len(lines) and lines[i].startswith("//"):
            i += 1
        new = "".join(lines[:i]) + nl + block + "".join(lines[i:])
    if new != text:
        path.write_bytes(new.encode("utf-8"))
        return True
    return False
