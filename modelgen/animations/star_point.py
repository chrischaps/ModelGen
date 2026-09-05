"""Star point — "over there!"

One star arm holds out forward (swung about Z toward +Y, the way starthing
faces) with a small insistent jab; the other tucks down. A held pose with drift,
like the flying loop. Keys only the star bones so it layers over any body clip.
"""

from __future__ import annotations

from modelgen.animation import key_sampled_loop, make_cyclic, name_action, rotate_bone, set_playback
from modelgen.animations.star_bones import StarBones
from modelgen.animations.star_wave import _check, _prepare, _wave


def build_star_point(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 48,
    fps: int = 24,
    samples: int = 8,
    intensity: float = 1.0,
    side: str = "R",
    name: str = "StarPoint",
    set_scene_range: bool = False,
):
    """Key a looping point with the star's ``side`` arm and return the action."""
    _check(frames, samples, intensity)
    side = side.upper()
    if side not in ("R", "L"):
        raise ValueError("side must be 'R' or 'L'")
    bones = _prepare(arm, bones)
    pointing, other = bones.arm(side), bones.arm("L" if side == "R" else "R")
    # Z is not mirrored: +Z swings .R forward, .L backward.
    forward = 1.0 if side == "R" else -1.0
    start, end = 1, frames + 1

    def pose_at(phase: float) -> None:
        k = intensity
        if pointing:
            rotate_bone(arm, pointing, "Z", forward * 70.0)  # out front
            rotate_bone(arm, pointing, "X", 10.0 + 6.0 * k * _wave(phase, 2))  # the jab
        if other:
            rotate_bone(arm, other, "X", -20.0 - 3.0 * k * _wave(phase, 1, 0.25))  # tucked

    key_sampled_loop(arm, start, end, samples, pose_at, bones=bones.all())
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action
