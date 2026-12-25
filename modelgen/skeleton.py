"""Skeleton - joints, poses and skinning, written so that a pose means one thing.

A pose gives each bone a rotation **in the rest pose's own axes, relative to its
parent**. X is still "about the axis across the body" wherever the arm has gone,
bone rolls do not matter, and the left side is the right side with X negated. From
that, everything else is short:

* a **helper** joint is a fraction of another bone's rotation. Linear skinning
  loses volume where two bones' matrices are averaged across a wide angle; a joint
  that turns half as far sits between them and halves the angle (Kavan, Collins and
  O'Sullivan, *Automatic Linearization of Nonlinear Skinning*, 2009);
* skinning is one sum, so a deformation can be measured in numpy with no scene open
  (:mod:`modelgen.flex`).

Helpers are posed here and written into every clip as ordinary keys. Flint has no
driven joints, so a pose made at run time (IK, a script) leaves them where the clip
put them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MIRROR = np.diag([-1.0, 1.0, 1.0])


def turn(axis, degrees: float) -> np.ndarray:
    """A rotation matrix: ``degrees`` about ``axis`` ("x", "y", "z" or a vector)."""
    v = np.eye(3)["xyz".index(axis)] if isinstance(axis, str) else np.asarray(axis, float)
    v = v / np.linalg.norm(v)
    a = math.radians(degrees)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def aim(rest, target) -> np.ndarray:
    """The shortest rotation that takes direction ``rest`` onto ``target``."""
    a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (rest, target))
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.eye(3) if a @ b > 0 else turn(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]), 180)
    return turn(axis, math.degrees(math.atan2(s, a @ b)))


def partly(rotation: np.ndarray, share: float) -> np.ndarray:
    """``share`` of a rotation, about the same axis."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rotation) - 1) / 2)))
    if angle < 1e-7:
        return np.eye(3)
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if np.linalg.norm(axis) < 1e-7:   # half a turn: the axis is in the symmetric part
        axis = np.linalg.eigh(rotation + rotation.T)[1][:, -1]
    return turn(axis, math.degrees(angle) * share)


def swing_of(rotation: np.ndarray, axis) -> np.ndarray:
    """The rotation without its twist about ``axis``: where the bone points, not how it is rolled."""
    return aim(axis, rotation @ np.asarray(axis, float))


@dataclass(frozen=True)
class Bone:
    name: str
    parent: str | None
    head: tuple[float, float, float]
    tail: tuple[float, float, float]
    follow: tuple[str, str, float] | None = None      # helpers: (kind, bone, share); kind: part, swing, twist
    deform: bool = True

    @property
    def direction(self) -> np.ndarray:
        d = np.subtract(self.tail, self.head)
        return d / np.linalg.norm(d)


@dataclass
class Move:
    """What one bone does in a pose, relative to its parent."""

    rotate: np.ndarray = field(default_factory=lambda: np.eye(3))
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))     # along the rest pose's axes


Pose = dict[str, Move]


def mirrored(pose: Pose) -> Pose:
    """The same pose with left and right exchanged."""
    out = {}
    for name, move in pose.items():
        side = name[-2:]
        other = name[:-2] + {".R": ".L", ".L": ".R"}[side] if side in (".R", ".L") else name
        out[other] = Move(MIRROR @ move.rotate @ MIRROR, MIRROR @ move.shift, move.scale.copy())
    return out


@dataclass
class Skeleton:
    bones: list[Bone]

    def __post_init__(self):
        self.index = {b.name: i for i, b in enumerate(self.bones)}
        for b in self.bones:
            if b.parent is not None and self.index.get(b.parent, len(self.bones)) >= self.index[b.name]:
                raise ValueError(f"{b.name} must come after its parent {b.parent}")

    def __getitem__(self, name: str) -> Bone:
        return self.bones[self.index[name]]

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.bones]

    def complete(self, pose: Pose) -> Pose:
        """``pose`` with every helper worked out."""
        out = dict(pose)
        for b in self.bones:
            if b.follow is None:
                continue
            kind, leader, share = b.follow
            r = pose[leader].rotate if leader in pose else np.eye(3)
            if kind == "part":
                r = partly(r, share)
            elif kind == "swing":
                r = partly(swing_of(r, self[leader].direction), share)
            elif kind == "twist":            # of a child, about this helper's own line
                r = partly(swing_of(r, b.direction).T @ r, share)
            else:
                raise ValueError(f"{b.name}: unknown helper kind {kind!r}")
            own = pose.get(b.name) or Move()             # what a helper does of its own comes on top: a corner of the mouth
            out[b.name] = Move(r @ own.rotate, own.shift, own.scale)
        return out

    def matrices(self, pose: Pose) -> np.ndarray:
        """Each bone's skin matrix (rest space to posed space), helpers included."""
        pose = self.complete(pose)
        out = np.empty((len(self.bones), 4, 4))
        for i, b in enumerate(self.bones):
            move = pose.get(b.name) or Move()
            head = np.asarray(b.head, float)
            local = np.eye(4)
            local[:3, :3] = move.rotate @ np.diag(move.scale)
            local[:3, 3] = head + move.shift - local[:3, :3] @ head
            out[i] = local if b.parent is None else out[self.index[b.parent]] @ local
        return out

    def at(self, pose: Pose, bone: str, point) -> np.ndarray:
        """Where a point fixed to ``bone`` goes."""
        return (self.matrices(pose)[self.index[bone]] @ np.append(np.asarray(point, float), 1.0))[:3]


def deform(points: np.ndarray, weights: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """Linear blend skinning: what the engine's vertex shader does."""
    h = np.c_[points, np.ones(len(points))]
    return np.einsum("vb,bij,vj->vi", weights, matrices[:, :3], h)


# --- Into Blender -------------------------------------------------------------------


def build_armature(skeleton: Skeleton, name: str):
    """The armature object, bones joined where a head sits on its parent's tail."""
    import bpy

    from modelgen.scene import ensure_object_mode

    ensure_object_mode()
    data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")          # edit bones exist only in this mode
    for b in skeleton.bones:
        eb = data.edit_bones.new(b.name)
        eb.head, eb.tail = b.head, b.tail
        if b.parent:
            eb.parent = data.edit_bones[b.parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in skeleton.bones:
        data.bones[b.name].use_deform = b.deform
        arm.pose.bones[b.name].rotation_mode = "QUATERNION"
    return arm


def show_pose(arm, skeleton: Skeleton, pose: Pose) -> None:
    """Put the armature in ``pose``."""
    from mathutils import Matrix

    pose = skeleton.complete(pose)
    for b in skeleton.bones:
        pb = arm.pose.bones[b.name]
        move = pose.get(b.name) or Move()
        rest = np.array(arm.data.bones[b.name].matrix_local.to_3x3())
        local = np.eye(4)
        local[:3, :3] = rest.T @ move.rotate @ np.diag(move.scale) @ rest
        local[:3, 3] = rest.T @ move.shift
        pb.matrix_basis = Matrix(local.tolist())


def key_clip(arm, skeleton: Skeleton, name: str, pose_at, *, seconds: float, fps: int = 30, every: int = 2, bones=None):
    """Key ``pose_at(phase)``, phase 0..1, as a looping action and return it. Every
    bone is keyed, helpers too, because the engine has nothing that would move them,
    but only the channels some pose uses. Quaternions keep one sign so no viewer goes
    the long way round. ``bones`` limits the keys to some bones."""
    import bpy

    from modelgen.animation import action_fcurves, new_action

    new_action(arm)
    frames = max(2, round(seconds * fps))
    bpy.context.scene.render.fps = fps
    marks = sorted({*range(0, frames, every), frames})
    before: dict[str, object] = {}
    poses = [pose_at((frame % frames) / frames) for frame in marks]
    keyed = [b for b in skeleton.bones if bones is None or b.name in bones]
    moves = {b.name for b in keyed if any(b.name in p and np.abs(p[b.name].shift).max() > 1e-7 for p in poses)}
    swells = {b.name for b in keyed if any(b.name in p and np.abs(p[b.name].scale - 1).max() > 1e-6 for p in poses)}
    for frame, pose in zip(marks, poses):
        show_pose(arm, skeleton, pose)
        for b in keyed:
            pb = arm.pose.bones[b.name]
            q = pb.rotation_quaternion
            if b.name in before and before[b.name].dot(q) < 0:
                q.negate()
                pb.rotation_quaternion = q
            before[b.name] = pb.rotation_quaternion.copy()
            pb.keyframe_insert("rotation_quaternion", frame=frame)
            if b.name in moves:
                pb.keyframe_insert("location", frame=frame)
            if b.name in swells:
                pb.keyframe_insert("scale", frame=frame)
    action = arm.animation_data.action
    action.name = name
    for curve in action_fcurves(action):
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
    return action
