"""Star breathing idle — the star, at rest, breathing.

The star's own version of :mod:`modelgen.animations.breathing_idle`. The arms
rest a little below straight-out — dropped and the elbows softened, a star at
ease rather than one holding a pose — and on the inhale its body swells a touch and rises, tipping back a hair as the chest
would; the arms float up with it and settle on the exhale, the elbows easing
open. Like the body idle the inhale is quicker than the exhale, so the peak
sits before the midpoint of the cycle. Keys only the star bones, so it layers
over any body clip — most naturally the body's own breathing idle, given the
same ``frames`` so the two breaths close on the same frame.
"""

from __future__ import annotations

import math

from modelgen.animation import key_sampled_loop, make_cyclic, name_action, rotate_bone, scale_bone, set_playback, translate_bone
from modelgen.animations.star_bones import StarBones
from modelgen.animations.star_wave import _check, _prepare

# Z is not mirrored: +Z swings .R forward, .L needs -Z. X+ lifts both tips.
_SIDES = (("right", 1.0), ("left", -1.0))


def _breath(phase: float, inhale_fraction: float) -> float:
    """0 at rest → 1 at the inhale peak → 0, with the peak at ``inhale_fraction``
    and a smooth ease either side."""
    if phase < inhale_fraction:
        t = phase / inhale_fraction
    else:
        t = 1.0 - (phase - inhale_fraction) / (1.0 - inhale_fraction)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def build_star_breathing_idle(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 96,
    fps: int = 24,
    samples: int = 12,
    depth: float = 1.0,
    inhale_fraction: float = 0.42,
    relax: float = 15.0,
    name: str = "StarBreathingIdle",
    set_scene_range: bool = False,
):
    """Key a looping breath on the star and return the action.

    ``frames`` is one full breath (96 @ 24 fps = a relaxed 4 s); ``depth`` scales
    every offset (1.0 is subtle — an idle should never shout). ``relax`` is how far
    (degrees) the arms settle below straight-out; 0 keeps the T-pose."""
    _check(frames, samples, depth)
    if not 0.0 < inhale_fraction < 1.0:
        raise ValueError("inhale_fraction must be between 0 and 1")
    if relax < 0:
        raise ValueError("relax must be >= 0")
    bones = _prepare(arm, bones)
    start, end = 1, frames + 1
    body_len = arm.pose.bones[bones.body].length if bones.body else 0.0

    def pose_at(phase: float) -> None:
        b = depth * _breath(phase, inhale_fraction)
        if bones.body:
            # The body swells (scale along and across), rises a little, and tips
            # back: +X on the star bone tilts its top backward.
            scale_bone(arm, bones.body, (1.0 + 0.02 * b, 1.0 + 0.03 * b, 1.0 + 0.02 * b))
            translate_bone(arm, bones.body, (0.0, 0.015 * body_len * b, 0.0))
            rotate_bone(arm, bones.body, "X", 1.5 * b)
        for role, fwd in _SIDES:
            upper, fore = getattr(bones, role), getattr(bones, role + "_fore")
            if upper:
                # Held: arms settle below straight-out. Breath: they float up with it.
                rotate_bone(arm, upper, "X", -relax + 4.0 * b)
            if fore:
                # Held: elbows softened forward, points drooping a touch further.
                # Breath: elbows ease open, points droop as the arms lift.
                rotate_bone(arm, fore, "Z", fwd * (0.4 * relax + 3.0 * b))
                rotate_bone(arm, fore, "X", -0.5 * relax - 2.0 * b)

    key_sampled_loop(arm, start, end, samples, pose_at, bones=bones.all())
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action
