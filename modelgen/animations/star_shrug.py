"""Star shrug — "don't look at me".

Both star arms rise together, hold a beat at the top, then settle; a faint
after-wobble on the way down keeps it from reading as a metronome. Keys only
the star bones so it layers over any body clip.
"""

from __future__ import annotations

import math

from modelgen.animation import key_sampled_loop, make_cyclic, name_action, rotate_bone, set_playback
from modelgen.animations.star_bones import StarBones
from modelgen.animations.star_wave import _check, _prepare


def _plateau(phase: float, rise: float = 0.25, hold: float = 0.25, fall: float = 0.3) -> float:
    """0 → 1 (ease in) → hold → 0 (ease out) → rest for the remainder."""
    if phase < rise:
        t = phase / rise
    elif phase < rise + hold:
        return 1.0
    elif phase < rise + hold + fall:
        t = 1.0 - (phase - rise - hold) / fall
    else:
        return 0.0
    return 0.5 - 0.5 * math.cos(math.pi * t)  # smoothstep-ish


def build_star_shrug(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 60,
    fps: int = 24,
    samples: int = 12,
    intensity: float = 1.0,
    name: str = "StarShrug",
    set_scene_range: bool = False,
):
    """Key a looping shrug on both star arms and return the action."""
    _check(frames, samples, intensity)
    bones = _prepare(arm, bones)
    start, end = 1, frames + 1

    def pose_at(phase: float) -> None:
        lift = 40.0 * intensity * _plateau(phase)
        # A little settle after the drop, damped to zero before the loop point.
        settle = 4.0 * intensity * math.sin(math.tau * 2 * phase) * max(0.0, 1.0 - phase / 0.95) * (phase > 0.8)
        for n in bones.all():
            rotate_bone(arm, n, "X", lift + settle)

    key_sampled_loop(arm, start, end, samples, pose_at, bones=bones.all())
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action
