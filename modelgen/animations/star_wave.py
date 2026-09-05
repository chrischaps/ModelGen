"""Star wave - the star inside starthing's head says hello.

One arm lifts and waves (one beat every ``beat_frames``, half a second at 24 fps,
so two beats in the default 24-frame clip), the other arm gives a small
counter-sway so the star reads as a whole body shifting its weight, not a single
hinge. Keys only the star bones, so it layers over any body clip via
:func:`modelgen.animation.push_down`.
"""

from __future__ import annotations

import math

from modelgen.animation import (
    key_sampled_loop,
    make_cyclic,
    name_action,
    new_action,
    rotate_bone,
    set_playback,
    use_euler_rotation,
)
from modelgen.animations.star_bones import StarBones

# Sign conventions, probed on starthing's rig (star arm along ±X, parent ``head``):
#   X+ → lifts the tip (both sides; Symmetrize mirrors it).
#   Y  → twists along the arm (no visible motion on a point).
#   Z+ → swings the tip forward (+Y) on .R but backward on .L (Z is not mirrored).


def _wave(phase: float, cycles: float = 1.0, offset: float = 0.0) -> float:
    return math.sin(math.tau * (cycles * phase + offset))


def _check(frames: int, samples: int, intensity: float) -> None:
    if frames < 4:
        raise ValueError("frames must be >= 4")
    if samples < 3:
        raise ValueError("samples must be >= 3")
    if intensity < 0:
        raise ValueError("intensity must be >= 0")


def _prepare(arm, bones: StarBones):
    bones = bones.present(arm)
    if not bones.all():
        raise ValueError(f"{arm.name} has no star bones")
    use_euler_rotation(arm, bones.all())
    new_action(arm)  # never key into a body clip already on the armature
    return bones


def build_star_wave(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 24,
    fps: int = 24,
    samples: int | None = None,
    intensity: float = 1.0,
    beat_frames: int = 12,
    side: str = "R",
    name: str = "StarWave",
    set_scene_range: bool = False,
):
    """Key a looping wave on the star's ``side`` arm and return the action.

    The tempo is fixed by ``beat_frames``, so a longer ``frames`` (e.g. matched to
    a body clip) adds beats rather than slowing the wave. ``samples`` defaults to
    six per beat. ``set_scene_range`` defaults to False: the body clip owns the
    timeline."""
    if beat_frames < 1:
        raise ValueError("beat_frames must be >= 1")
    beats = max(1, round(frames / beat_frames))
    if samples is None:
        samples = 6 * beats
    _check(frames, samples, intensity)
    side = side.upper()
    if side not in ("R", "L"):
        raise ValueError("side must be 'R' or 'L'")
    bones = _prepare(arm, bones)
    waving, other = bones.arm(side), bones.arm("L" if side == "R" else "R")
    start, end = 1, frames + 1

    def pose_at(phase: float) -> None:
        k = intensity
        # Raise the arm and wave it: a lift held through the cycle plus the beats.
        if waving:
            rotate_bone(arm, waving, "X", 35.0 * k + 30.0 * k * _wave(phase, beats))
        # The other arm dips a little against the wave: weight shifting.
        if other:
            rotate_bone(arm, other, "X", -8.0 * k - 6.0 * k * _wave(phase, beats, 0.5))

    key_sampled_loop(arm, start, end, samples, pose_at, bones=bones.all())
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action
