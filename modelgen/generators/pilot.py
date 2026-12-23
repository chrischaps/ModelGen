"""Pilot — a seated humanoid figure for the driver pod of the Trike.

Not rigged with an armature, but *articulated*: the figure is a small node
hierarchy the engine can pose the way it poses the steering head — a
``set_rotation`` on a pivot node — plus two arms that Flint's two-bone IK
(``ik_two_bone``, ADR 0070) keeps on the yoke whatever the yoke and the torso
do. The model carries every target the solve needs as empties, so the game
script writes only the yoke angle and the torso lean:

    Pilot (empty at the pod centre)
    ├── Seat      hips, legs, feet, the bucket seat, deck and yoke column — never moves
    ├── Spine     trunk + chest, origin at the hip: lean pitch (X), roll (Y), twist (Z)
    │   ├── Neck      helmet + visor, origin at the chest: looks into the turn
    │   ├── ShoulderR shoulder ball + upper arm, origin at the shoulder
    │   │   └── ElbowR elbow ball + forearm + hand ball, origin at the elbow  ← ik_two_bone
    │   │       └── HandR   empty at the hand: the chain tip
    │   ├── PoleR     empty out and down from the elbow: which way it bends
    │   └── ShoulderL > ElbowL > HandL, PoleL (mirror)
    └── YokeMount empty at the column top; rest rotation aligns local Z with the column
        └── Yoke  the bar, origin at the column top: turns about local Z
            ├── HandTargetR empty at the right hand's rest: the IK target
            └── HandTargetL

Every node except YokeMount rests at identity (the SteerHead pattern: the
column tilt lives on a parent so the child turns about a plain local axis).
Joints live in :class:`PilotSpec` in metres, in the pilot's own frame: origin at
the pod centre, Z up, +Y forward. Everything that reads as "forward" (visor,
hands, the yoke they hold) sits in +Y so orientation is legible through the
translucent pod.

Built the way an artist would block a figure: Add > Mesh > Cylinder / UV Sphere
per limb, snapped between joint positions, joined per moving part (Ctrl+J),
origin set to the part's pivot (Set Origin > Origin to 3D Cursor), parented.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import bpy
from mathutils import Quaternion, Vector

from modelgen.ik import solve_two_bone
from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.scene import apply_transforms, ensure_object_mode, parent_to, select_only, set_origin

Vec3 = tuple[float, float, float]

PILOT_MATERIALS: dict[str, MaterialSpec] = {
    # A pale flight suit reads warm through the cool blue pod glass.
    "Suit": MaterialSpec((0.92, 0.86, 0.72, 1.0), roughness=0.7),
    # Same tan as the suit by default; a separate material so a livery can
    # recolour the helmet on its own (the neck mesh mixes helmet + visor).
    "Helmet": MaterialSpec((0.92, 0.86, 0.72, 1.0), roughness=0.45),
    "Visor": MaterialSpec((0.03, 0.03, 0.05, 1.0), roughness=0.15, metallic=0.4),
    "Yoke": MaterialSpec((0.25, 0.25, 0.28, 1.0), roughness=0.4, metallic=0.7),
    "Seat": MaterialSpec((0.10, 0.09, 0.10, 1.0), roughness=0.85),   # padded bucket seat
}

# Node names: the contract with the game script and the tests.
ARTICULATED = ("Spine", "Neck", "ShoulderR", "ElbowR", "ShoulderL", "ElbowL", "Yoke")
PILOT_NODES = ("Seat", "Spine", "Neck", "ShoulderR", "ElbowR", "HandR", "PoleR",
               "ShoulderL", "ElbowL", "HandL", "PoleL", "YokeMount", "Yoke",
               "HandTargetR", "HandTargetL")


@dataclass
class PilotSpec:
    """Joint positions of a seated pilot, in the pod's frame (origin at the pod
    centre, Z up, +Y forward). Defaults fit a 0.57 m pod: a compact figure,
    knees up, hands on a yoke — a stunt driver, not a limousine passenger.
    The arms rest about 70 % extended so the outer hand still reaches the bar
    at full yoke lock with the torso leaned back (see ``lean_back_max_deg``)."""

    seat_radius: float = 0.57   # the pod the figure must fit inside (for checks)

    hip: Vec3 = (0.0, -0.10, -0.22)
    hip_half_width: float = 0.09
    chest: Vec3 = (0.0, -0.06, 0.16)          # top of the torso, where shoulders hang
    torso_radius: float = 0.12
    head: Vec3 = (0.0, -0.02, 0.32)
    head_radius: float = 0.11
    visor_depth: float = 0.035                 # how far the visor stands proud of the helmet
    shoulder_half_width: float = 0.16
    elbow: Vec3 = (0.22, 0.02, -0.04)          # right side; mirrored for the left. Hangs down
    #                                            and out so the arm has slack to reach
    hand: Vec3 = (0.15, 0.25, 0.08)
    knee: Vec3 = (0.10, 0.27, -0.16)
    ankle: Vec3 = (0.10, 0.18, -0.40)
    foot_length: float = 0.12
    limb_radius: float = 0.045
    thigh_radius: float = 0.065
    hand_radius: float = 0.04
    yoke_half_width: float = 0.20              # the bar between the hands
    yoke_radius: float = 0.018
    # The bucket seat under the hips and the deck the pedestal, feet and yoke
    # column stand on (the pod's implicit floor, just under the feet).
    seat_pan: Vec3 = (0.30, 0.34, 0.04)        # width, depth, thickness
    backrest_height: float = 0.28              # lumbar only: clear of the leaning spine
    backrest_tilt_deg: float = 8.0             # top leans back, matching the rest lean
    deck_radius: float = 0.33                  # fits the 0.57 m pod at deck height
    deck_thickness: float = 0.02
    segments: int = 16

    # Articulation limits and couplings the game script reads (``pilot_*()``).
    yoke_ratio: float = 0.5        # yoke angle per degree of steering lock (worst reach 91 %)
    lean_back_max_deg: float = 12.0   # pitch input +1: shoulders back, arms nearly straight
    lean_fwd_max_deg: float = 25.0    # pitch input -1
    lean_roll_max_deg: float = 15.0   # full steering at speed: lean into the turn
    twist_ratio: float = 0.35      # torso yaw per degree of yoke: shoulders follow the bar
    look_ratio: float = 0.5        # head yaw per degree of yoke: look into the turn
    pole_offset: float = 0.2       # how far out/down from the elbow the IK pole sits

    materials: dict[str, MaterialSpec] = field(default_factory=lambda: dict(PILOT_MATERIALS))

    def mirrored(self, p: Vec3) -> Vec3:
        return (-p[0], p[1], p[2])

    @property
    def yoke_stem_foot(self) -> Vec3:
        """Where the yoke column meets the pod floor, below and ahead of the knees."""
        return (0.0, self.hand[1] + 0.06, self.deck_top)

    @property
    def deck_top(self) -> float:
        """Height of the deck surface: just under the soles of the feet."""
        return self.ankle[2] - 0.01 - self.limb_radius * 0.6

    @property
    def seat_pan_centre(self) -> Vec3:
        """The pan tucks under the pelvis ball and reaches forward under the thighs."""
        return (0.0, self.hip[1] - 0.01, self.hip[2] - self.torso_radius * 0.95 - self.seat_pan[2] * 0.25)

    @property
    def yoke_centre(self) -> Vec3:
        """The bar's midpoint: the column top and the yoke's pivot."""
        return (0.0, self.hand[1], self.hand[2])

    @property
    def yoke_axis(self) -> Vec3:
        """Unit vector up the column (foot → bar): the yoke turns about it."""
        v = (Vector(self.yoke_centre) - Vector(self.yoke_stem_foot)).normalized()
        return (v.x, v.y, v.z)

    @property
    def shoulder(self) -> Vec3:
        """Right shoulder joint (mirror for the left)."""
        return (self.shoulder_half_width, self.chest[1], self.chest[2])

    @property
    def neck(self) -> Vec3:
        """The head's pivot: the top of the trunk."""
        return self.chest

    @property
    def upper_len(self) -> float:
        return (Vector(self.elbow) - Vector(self.shoulder)).length

    @property
    def fore_len(self) -> float:
        return (Vector(self.hand) - Vector(self.elbow)).length

    @property
    def pole(self) -> Vec3:
        """The IK pole for the right arm: pushed out of the elbow, away from the
        shoulder→hand line, so the elbow keeps hanging out and down."""
        s, e, h = Vector(self.shoulder), Vector(self.elbow), Vector(self.hand)
        away = (e - (s + h) / 2.0).normalized()
        p = e + away * self.pole_offset
        return (p.x, p.y, p.z)


def pilot_spec(**overrides) -> PilotSpec:
    return PilotSpec(**overrides)


# --- Blocks -------------------------------------------------------------------


def _part(obj, material: str, spec: PilotSpec):
    obj.data.materials.append(make_material_from_spec(material, spec.materials[material]))
    return obj


def _limb(a: Vec3, b: Vec3, radius: float, spec: PilotSpec, material="Suit"):
    """A cylinder whose axis runs from joint ``a`` to joint ``b`` — Add > Mesh >
    Cylinder at the midpoint, then rotate its Z axis onto the bone direction."""
    a, b = Vector(a), Vector(b)
    axis = b - a
    rot = axis.to_track_quat("Z", "Y").to_euler()
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=spec.segments, radius=radius, depth=axis.length,
        location=(a + b) / 2.0, rotation=rot,
    )
    return _part(bpy.context.active_object, material, spec)


def _ball(center: Vec3, radius: float, spec: PilotSpec, material="Suit", *, rings=None):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=spec.segments, ring_count=rings or spec.segments // 2,
        radius=radius, location=center,
    )
    return _part(bpy.context.active_object, material, spec)


def _box(center: Vec3, size: Vec3, spec: PilotSpec, material="Suit"):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center, scale=size)
    return _part(bpy.context.active_object, material, spec)


def _join(parts: list, name: str, origin: Vec3):
    """Ctrl+J the parts into one object called ``name`` with its origin on
    ``origin`` (the pivot the engine will rotate it about)."""
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    # Join keeps the active part's rotation/scale; bake them so the node rests
    # at identity, then put the origin on the pivot.
    apply_transforms(obj)
    set_origin(obj, origin)
    return obj


def _empty(name: str, location: Vec3, rotation=(0.0, 0.0, 0.0)):
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.empty_display_size = 0.05
    return obj


# --- The figure ----------------------------------------------------------------


def build_pilot(spec: PilotSpec | None = None, name: str = "Pilot", location: Vec3 = (0.0, 0.0, 0.0)):
    """Block out the seated pilot and return its root empty at ``location``
    (its origin is the pod centre, so parent it straight to the gimbal)."""
    spec = spec or PilotSpec()
    ensure_object_mode()
    s = spec

    # -- Seat: pelvis, legs, feet and the yoke column (static) --------------
    hip_r = (s.hip_half_width, s.hip[1], s.hip[2])
    seat = [_ball(s.hip, s.torso_radius * 0.95, s)]
    for side in (1.0, -1.0):
        m = (lambda p: p) if side > 0 else s.mirrored
        seat.append(_limb(m(hip_r), m(s.knee), s.thigh_radius, s))
        seat.append(_ball(m(s.knee), s.thigh_radius * 0.9, s))
        seat.append(_limb(m(s.knee), m(s.ankle), s.limb_radius * 1.1, s))
        foot = (m(s.ankle)[0], s.ankle[1] + s.foot_length * 0.35, s.ankle[2] - 0.01)
        seat.append(_box(foot, (s.limb_radius * 2.2, s.foot_length, s.limb_radius * 1.2), s))
    seat.append(_limb(s.yoke_centre, s.yoke_stem_foot, s.yoke_radius * 1.4, s, "Yoke"))
    # The bucket seat: a pan under the hips, a tilted lumbar backrest behind the
    # spine (set back so the max lean-back doesn't sink into it), a stubby
    # pedestal, and the deck it all stands on.
    pan = s.seat_pan_centre
    seat.append(_box(pan, s.seat_pan, s, "Seat"))
    back_y = pan[1] - s.seat_pan[1] * 0.5 + s.seat_pan[2] * 0.5   # rises off the pan's back edge
    tilt = math.radians(s.backrest_tilt_deg)
    back = (0.0, back_y - math.sin(tilt) * s.backrest_height * 0.5, pan[2] + math.cos(tilt) * s.backrest_height * 0.5)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=back, rotation=(tilt, 0.0, 0.0),
                                    scale=(s.seat_pan[0], s.seat_pan[2], s.backrest_height))
    seat.append(_part(bpy.context.active_object, "Seat", s))
    seat.append(_limb((pan[0], pan[1], pan[2]), (pan[0], pan[1], s.deck_top), s.torso_radius * 0.45, s, "Yoke"))
    bpy.ops.mesh.primitive_cylinder_add(vertices=s.segments * 2, radius=s.deck_radius, depth=s.deck_thickness,
                                        location=(0.0, 0.0, s.deck_top - s.deck_thickness * 0.5))
    seat.append(_part(bpy.context.active_object, "Yoke", s))
    seat = _join(seat, "Seat", (0.0, 0.0, 0.0))

    # -- Spine: trunk leaning back a touch, chest ball at the shoulders ------
    spine = _join([_limb(s.hip, s.chest, s.torso_radius, s), _ball(s.chest, s.torso_radius, s)],
                  "Spine", s.hip)

    # -- Neck: helmet + visor. The visor is a flattened dome pushed forward of
    # the helmet, the single most legible "this way is forward" cue on the figure.
    helmet = _ball(s.head, s.head_radius, s, "Helmet")
    visor = _ball((s.head[0], s.head[1] + s.visor_depth, s.head[2] - 0.01), s.head_radius * 1.02, s, "Visor")
    select_only(visor)
    bpy.ops.transform.resize(value=(1.0, 0.75, 0.5))
    neck = _join([helmet, visor], "Neck", s.neck)

    # -- Arms: shoulder + upper arm, then elbow + forearm + hand, per side ---
    arms = {}
    for suffix, side in (("R", 1.0), ("L", -1.0)):
        m = (lambda p: p) if side > 0 else s.mirrored
        shoulder = _join([_ball(m(s.shoulder), s.limb_radius * 1.3, s),
                          _limb(m(s.shoulder), m(s.elbow), s.limb_radius, s)],
                         f"Shoulder{suffix}", m(s.shoulder))
        elbow = _join([_ball(m(s.elbow), s.limb_radius, s),
                       _limb(m(s.elbow), m(s.hand), s.limb_radius * 0.9, s),
                       _ball(m(s.hand), s.hand_radius, s)],
                      f"Elbow{suffix}", m(s.elbow))
        hand = _empty(f"Hand{suffix}", m(s.hand))
        pole = _empty(f"Pole{suffix}", m(s.pole))
        arms[suffix] = (shoulder, elbow, hand, pole)

    # -- Yoke: the bar on a mount whose local Z is the column axis ------------
    tilt = Vector(s.yoke_axis).to_track_quat("Z", "Y").to_euler()
    mount = _empty("YokeMount", s.yoke_centre, tilt)
    yoke_l = (-s.yoke_half_width, s.hand[1], s.hand[2])
    yoke_r = (s.yoke_half_width, s.hand[1], s.hand[2])
    yoke = _join([_limb(yoke_l, yoke_r, s.yoke_radius, s, "Yoke")], "Yoke", s.yoke_centre)
    targets = [_empty("HandTargetR", s.hand), _empty("HandTargetL", s.mirrored(s.hand))]

    # -- Hierarchy (parents before their children) ----------------------------
    root = _empty(name, (0.0, 0.0, 0.0))
    root.empty_display_size = 0.1
    for child in (seat, spine, mount):
        parent_to(child, root)
    parent_to(neck, spine)
    for shoulder, elbow, hand, pole in arms.values():
        parent_to(shoulder, spine)
        parent_to(elbow, shoulder)
        parent_to(hand, elbow)
        parent_to(pole, spine)
    parent_to(yoke, mount)
    for t in targets:
        parent_to(t, yoke)
    # Parenting keeps world transforms, which leaves the yoke and its targets
    # with the mount's inverse tilt as a local rotation. The bar lies along the
    # tilt axis, so zeroing that rotation changes nothing visible and gives the
    # engine a yoke that rests at identity and turns about a plain local axis.
    for o in (yoke, *targets):
        o.rotation_euler = (0.0, 0.0, 0.0)
        o.rotation_quaternion = Quaternion()
    for o in root.children_recursive:
        o.matrix_parent_inverse.identity()  # parenting under the tilted mount leaves 1e-8 noise
    # Quaternion mode on what the engine (and pose_pilot) rotates: no Euler
    # order to get wrong, and the exporter reads the matrix either way.
    for child in root.children_recursive:
        if child.name in ARTICULATED:
            child.rotation_mode = "QUATERNION"

    root.location = location
    bpy.context.view_layer.update()
    return root


# --- Posing (previews and tests; the engine does this at runtime) -----------


def pose_pilot(root, spec: PilotSpec | None = None, *, steer_deg: float = 0.0,
               lean_pitch_deg: float = 0.0, lean_roll_deg: float = 0.0):
    """Pose the pilot the way ``trick_test.rhai`` plus Flint's ``ik_two_bone``
    do: the yoke turns ``yoke_ratio`` of the steering lock about its column, the
    spine leans (pitch: back positive; roll: right positive) and twists with the
    yoke, the head looks into the turn, then each arm is solved so its hand sits
    on its target. ``steer_deg`` is counter-clockwise-positive seen from above
    (a left turn), the same sign :func:`modelgen.generators.trike.pose_trike`
    uses for SteerPivot. All zeros restores the rest pose."""
    spec = spec or PilotSpec()
    nodes = {o.name: o for o in root.children_recursive}
    for name in PILOT_NODES:
        if name not in nodes:
            raise ValueError(f"{root.name} has no {name} to pose")
    yoke = spec.yoke_ratio * steer_deg
    pitch, roll = math.radians(lean_pitch_deg), math.radians(lean_roll_deg)
    twist = math.radians(spec.twist_ratio * yoke)
    look = math.radians(spec.look_ratio * yoke)

    # Pivots. Blender XYZ Euler composes Rz·Ry·Rx like the engine's set_rotation;
    # the engine's roll axis (+Z, rearward) is Blender's -Y, so it writes -roll.
    nodes["Yoke"].rotation_quaternion = Quaternion((0.0, 0.0, 1.0), math.radians(yoke))
    nodes["Spine"].rotation_quaternion = _euler_xyz(pitch, roll, twist)
    nodes["Neck"].rotation_quaternion = _euler_xyz(0.0, -0.5 * roll, look)
    for suffix in ("R", "L"):
        nodes[f"Shoulder{suffix}"].rotation_quaternion = Quaternion()
        nodes[f"Elbow{suffix}"].rotation_quaternion = Quaternion()
    bpy.context.view_layer.update()

    for suffix in ("R", "L"):
        _aim_arm(nodes[f"Shoulder{suffix}"], nodes[f"Elbow{suffix}"], nodes[f"Hand{suffix}"],
                 nodes[f"HandTarget{suffix}"], nodes[f"Pole{suffix}"])
    bpy.context.view_layer.update()


def _euler_xyz(x: float, y: float, z: float) -> Quaternion:
    """Rz · Ry · Rx as a quaternion (radians)."""
    return (Quaternion((0.0, 0.0, 1.0), z) @ Quaternion((0.0, 1.0, 0.0), y)
            @ Quaternion((1.0, 0.0, 0.0), x))


def _aim_arm(shoulder, elbow, hand, target, pole) -> None:
    """The engine's ``IkPass`` step for one arm, on Blender objects whose rest
    rotations are identity: solve, then aim each bone with the shortest
    rotation from its rest direction."""
    root_q = shoulder.parent.matrix_world.to_quaternion()
    s = shoulder.matrix_world.translation
    sol = solve_two_bone(s, target.matrix_world.translation, pole.matrix_world.translation,
                         elbow.location.length, hand.location.length)
    if sol is None:
        return
    mid, tip = sol
    e_dir, f_dir = (mid - s).normalized(), (tip - mid).normalized()
    upper_rest_w = root_q
    cur_up = upper_rest_w @ elbow.location.normalized()
    upper_w = cur_up.rotation_difference(e_dir) @ upper_rest_w
    fore_rest_w = upper_w
    cur_fore = fore_rest_w @ hand.location.normalized()
    fore_w = cur_fore.rotation_difference(f_dir) @ fore_rest_w
    shoulder.rotation_quaternion = root_q.conjugated() @ upper_w
    elbow.rotation_quaternion = upper_w.conjugated() @ fore_w


# --- Data the game script needs ------------------------------------------------


def pilot_geometry(spec: PilotSpec | None = None) -> dict:
    """The pilot's articulation numbers in the engine frame (Y up, +Z rear),
    pilot-local. Joint positions are for the sidecar; the ratios and limits are
    what ``trick_test.rhai`` reads as ``pilot_*()``."""
    s = spec or PilotSpec()

    def engine(v: Vec3) -> dict:
        x, y, z = v
        return {"x": x + 0.0, "y": z + 0.0, "z": (-y) + 0.0}

    return {
        "hip": engine(s.hip),
        "neck": engine(s.neck),
        "shoulder": engine(s.shoulder),
        "elbow": engine(s.elbow),
        "hand": engine(s.hand),
        "pole": engine(s.pole),
        "yoke_centre": engine(s.yoke_centre),
        "yoke_axis": engine(s.yoke_axis),
        "upper_len": s.upper_len,
        "fore_len": s.fore_len,
        "yoke_ratio": s.yoke_ratio,
        "lean_back_max_deg": s.lean_back_max_deg,
        "lean_fwd_max_deg": s.lean_fwd_max_deg,
        "lean_roll_max_deg": s.lean_roll_max_deg,
        "twist_ratio": s.twist_ratio,
        "look_ratio": s.look_ratio,
    }


def pilot_reach(spec: PilotSpec | None = None) -> float:
    """Farthest any joint (plus its radius) sits from the pod centre — must stay
    under ``seat_radius`` or the pilot pokes through the glass."""
    s = spec or PilotSpec()
    samples = [
        (s.head, s.head_radius), (s.chest, s.torso_radius), (s.hip, s.torso_radius),
        (s.elbow, s.limb_radius), (s.hand, s.hand_radius), (s.knee, s.thigh_radius),
        (s.ankle, s.limb_radius * 1.2), ((s.ankle[0], s.ankle[1] + s.foot_length * 0.85, s.ankle[2]), s.limb_radius),
        (s.yoke_stem_foot, s.yoke_radius * 1.4), ((s.yoke_half_width, s.hand[1], s.hand[2]), s.yoke_radius),
    ]
    return max(Vector(p).length + r for p, r in samples)
