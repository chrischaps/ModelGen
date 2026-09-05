"""Pilot — a seated humanoid figure for the driver pod of the Trike.

Not rigged, not animated: a static visual that says *someone is in there*, and
that the gimbal chain is doing its job — the pod may tumble with the vehicle,
but the pilot's shoulders stay level and their visor keeps pointing forward.
Everything that reads as "forward" (visor, hands, the yoke they hold) sits in
+Y so the orientation is legible from any angle, even through a translucent
pod.

Built the way an artist would block a figure: Add > Mesh > Cylinder / UV Sphere
per limb, snapped between joint positions, joined into one object (Ctrl+J) so
the engine sees a single ``Pilot`` node. Joints live in :class:`PilotSpec` in
metres, in the pilot's own frame: origin at the pod centre, Z up, +Y forward.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import bpy
from mathutils import Vector

from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.scene import apply_transforms, ensure_object_mode, select_only

Vec3 = tuple[float, float, float]

PILOT_MATERIALS: dict[str, MaterialSpec] = {
    # A pale flight suit reads warm through the cool blue pod glass.
    "Suit": MaterialSpec((0.92, 0.86, 0.72, 1.0), roughness=0.7),
    "Visor": MaterialSpec((0.03, 0.03, 0.05, 1.0), roughness=0.15, metallic=0.4),
    "Yoke": MaterialSpec((0.25, 0.25, 0.28, 1.0), roughness=0.4, metallic=0.7),
}


@dataclass
class PilotSpec:
    """Joint positions of a seated pilot, in the pod's frame (origin at the pod
    centre, Z up, +Y forward). Defaults fit a 0.57 m pod: a compact figure,
    knees up, hands on a yoke — a stunt driver, not a limousine passenger."""

    seat_radius: float = 0.57   # the pod the figure must fit inside (for checks)

    hip: Vec3 = (0.0, -0.10, -0.22)
    hip_half_width: float = 0.09
    chest: Vec3 = (0.0, -0.06, 0.16)          # top of the torso, where shoulders hang
    torso_radius: float = 0.12
    head: Vec3 = (0.0, -0.02, 0.32)
    head_radius: float = 0.11
    visor_depth: float = 0.035                 # how far the visor stands proud of the helmet
    shoulder_half_width: float = 0.16
    elbow: Vec3 = (0.19, 0.12, 0.02)           # right side; mirrored for the left
    hand: Vec3 = (0.15, 0.30, 0.08)
    knee: Vec3 = (0.10, 0.27, -0.16)
    ankle: Vec3 = (0.10, 0.18, -0.40)
    foot_length: float = 0.12
    limb_radius: float = 0.045
    thigh_radius: float = 0.065
    hand_radius: float = 0.04
    yoke_half_width: float = 0.20              # the bar between the hands
    yoke_radius: float = 0.018
    segments: int = 16

    materials: dict[str, MaterialSpec] = field(default_factory=lambda: dict(PILOT_MATERIALS))

    def mirrored(self, p: Vec3) -> Vec3:
        return (-p[0], p[1], p[2])

    @property
    def yoke_stem_foot(self) -> Vec3:
        """Where the yoke column meets the pod floor, below and ahead of the knees."""
        return (0.0, self.hand[1] + 0.06, self.ankle[2])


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


# --- The figure ----------------------------------------------------------------


def build_pilot(spec: PilotSpec | None = None, name: str = "Pilot", location: Vec3 = (0.0, 0.0, 0.0)):
    """Block out the seated pilot and return it as one mesh object at ``location``
    (its origin is the pod centre, so parent it straight to the gimbal)."""
    spec = spec or PilotSpec()
    ensure_object_mode()
    s = spec
    parts = []

    # Torso: pelvis ball, a trunk leaning back a touch, a chest ball at the shoulders.
    hip_r = (s.hip_half_width, s.hip[1], s.hip[2])
    parts.append(_ball(s.hip, s.torso_radius * 0.95, s))
    parts.append(_limb(s.hip, s.chest, s.torso_radius, s))
    parts.append(_ball(s.chest, s.torso_radius, s))
    # Head + visor: the visor is a flattened dome pushed forward of the helmet,
    # the single most legible "this way is forward" cue on the figure.
    parts.append(_ball(s.head, s.head_radius, s))
    # A slightly-wider ball pushed forward and squashed: it wraps the face as a
    # dark band and stands ``visor_depth`` proud of the helmet's front.
    visor = _ball((s.head[0], s.head[1] + s.visor_depth, s.head[2] - 0.01), s.head_radius * 1.02, s, "Visor")
    select_only(visor)
    bpy.ops.transform.resize(value=(1.0, 0.75, 0.5))
    parts.append(visor)

    # Limbs, right side then mirrored to the left.
    shoulder_r = (s.shoulder_half_width, s.chest[1], s.chest[2])
    for side in (1.0, -1.0):
        m = (lambda p: p) if side > 0 else s.mirrored
        parts.append(_ball(m(shoulder_r), s.limb_radius * 1.3, s))
        parts.append(_limb(m(shoulder_r), m(s.elbow), s.limb_radius, s))
        parts.append(_ball(m(s.elbow), s.limb_radius, s))
        parts.append(_limb(m(s.elbow), m(s.hand), s.limb_radius * 0.9, s))
        parts.append(_ball(m(s.hand), s.hand_radius, s))
        parts.append(_limb(m(hip_r), m(s.knee), s.thigh_radius, s))
        parts.append(_ball(m(s.knee), s.thigh_radius * 0.9, s))
        parts.append(_limb(m(s.knee), m(s.ankle), s.limb_radius * 1.1, s))
        foot = (m(s.ankle)[0], s.ankle[1] + s.foot_length * 0.35, s.ankle[2] - 0.01)
        parts.append(_box(foot, (s.limb_radius * 2.2, s.foot_length, s.limb_radius * 1.2), s))

    # The yoke: a bar between the hands on a column down to the floor.
    yoke_l = (-s.yoke_half_width, s.hand[1], s.hand[2])
    yoke_r = (s.yoke_half_width, s.hand[1], s.hand[2])
    parts.append(_limb(yoke_l, yoke_r, s.yoke_radius, s, "Yoke"))
    parts.append(_limb((0.0, s.hand[1], s.hand[2]), s.yoke_stem_foot, s.yoke_radius * 1.4, s, "Yoke"))

    # Ctrl+J into one object so the engine gets a single node.
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    pilot = bpy.context.active_object
    pilot.name = name
    pilot.data.name = name
    # Join leaves the origin on the first part (the pelvis); bake the world
    # placement into the mesh so the origin is the pod centre, then seat the
    # whole figure at ``location``.
    apply_transforms(pilot, location=True)
    pilot.location = location
    return pilot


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
