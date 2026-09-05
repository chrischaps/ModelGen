"""Star cower — the star hides its eyes.

Two clips share one pose:

* :func:`build_star_cower` — the **loop**: arms held across the face over the
  eye, trembling there. Small, quick, out-of-phase shivers on two axes so the
  two arms never shake in unison (that would read as a mechanical buzz, not
  fear), with a slow breath-like squeeze underneath. The arms never leave the
  eyes.
* :func:`build_star_cower_in` — the **transition**: a one-shot from rest to the
  loop's first frame (or back, with ``reverse=True``), so an engine can chain
  idle → cower-in → cower loop → cower-out.

Both key only the star bones, so they layer over any body clip — e.g. the
Superman hover, for a star that would rather not be flying.
"""

from __future__ import annotations

import math

from modelgen.animation import key_sampled_loop, make_cyclic, name_action, rotate_bone, set_playback
from modelgen.animations.star_bones import StarBones
from modelgen.animations.star_wave import _check, _prepare, _wave

# Z is not mirrored: +Z swings .R forward, .L needs -Z. X+ lifts both tips.
_SIDES = (("right", 1.0, 0.0), ("left", -1.0, 0.37))  # (role, forward sign, tremble phase offset)


# Probed on starthing: upper swing 22° + forearm bend 100° lands each point ~7 mm
# off the midline and ~6 cm in front of the eye — elbows out, hands not crossing.
ELBOWS_OUT = 22.0
BEND = 100.0

# The tremble, in Hz. Each component is rounded to a whole number of cycles per
# loop so the clip closes seamlessly at any length; three unrelated rates keep
# it from settling into a visible beat.
TREMBLE_HZ = (3.0, 4.5, 3.5)


def _cycles(hz: float, seconds: float) -> int:
    return max(1, round(hz * seconds))


def _cower_angles(
    phase: float, k: float, cover: float, jointed: bool, seconds: float = 2.0
) -> dict[str, tuple[float, float]]:
    """Per bone role → (Z swing, X lift) in degrees for the cower pose at ``phase``
    of a loop ``seconds`` long.

    With elbows (``jointed``) the upper arm opens only ``ELBOWS_OUT`` and the
    forearm folds ``BEND`` across the face — the classic hands-over-eyes. Without
    them the single bone swings the full ``cover`` instead."""
    c1, c2, c3 = (_cycles(hz, seconds) for hz in TREMBLE_HZ)
    squeeze = 3.0 * _wave(phase, 1)  # a slow clench, whole-cycle so the loop closes
    out = {}
    for role, fwd, off in _SIDES:
        shiver_x = 2.5 * k * _wave(phase, c1, off) + 1.2 * k * _wave(phase, c2, off + 0.21)
        shiver_z = 2.0 * k * _wave(phase, c3, off + 0.5)
        if jointed:
            out[role] = (fwd * (ELBOWS_OUT + 0.5 * squeeze), 10.0 + 0.5 * shiver_x)
            out[role + "_fore"] = (fwd * (BEND + squeeze + shiver_z), shiver_x)
        else:
            out[role] = (fwd * (cover + squeeze + shiver_z), 12.0 + shiver_x)
    return out


def _apply(arm, bones: StarBones, angles, scale: float = 1.0) -> None:
    for role, (z, x) in angles.items():
        bone = getattr(bones, role)
        if bone:
            rotate_bone(arm, bone, "Z", z * scale)
            rotate_bone(arm, bone, "X", x * scale)


def _jointed(bones: StarBones) -> bool:
    return bool(bones.right_fore or bones.left_fore)


def build_star_cower(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 48,
    fps: int = 24,
    samples: int | None = None,
    intensity: float = 1.0,
    cover: float = 78.0,
    name: str = "StarCower",
    set_scene_range: bool = False,
):
    """Key the looping eye-covering tremble on both star arms and return the action.

    ``cover`` is how far forward a one-bone arm swings (degrees; ignored when the
    rig has star elbows — see ``ELBOWS_OUT`` / ``BEND``); ``intensity`` scales
    the tremble only. ``samples`` defaults to one key per frame: a tremble needs
    keys on every beat or the Bezier in-betweens smooth it away. Give ``frames``
    the body clip's length when layering, so the two loops close together; the
    tremble keeps its speed (``TREMBLE_HZ``) whatever the length."""
    samples = frames + 1 if samples is None else samples
    _check(frames, samples, intensity)
    bones = _prepare(arm, bones)
    start, end = 1, frames + 1
    seconds = frames / fps

    jointed = _jointed(bones)

    def pose_at(phase: float) -> None:
        _apply(arm, bones, _cower_angles(phase, intensity, cover, jointed, seconds))

    key_sampled_loop(arm, start, end, samples, pose_at, bones=bones.all())
    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action


def build_star_cower_in(
    arm,
    bones: StarBones = StarBones(),
    *,
    frames: int = 12,
    fps: int = 24,
    samples: int = 5,
    intensity: float = 1.0,
    cover: float = 78.0,
    reverse: bool = False,
    name: str | None = None,
    set_scene_range: bool = False,
):
    """Key a one-shot transition from rest into the cower pose (hands flying up to
    the eyes with an ease-out) and return the action. Its last frame equals
    frame 1 of :func:`build_star_cower` built with the same ``intensity`` and
    ``cover``, so the loop can follow without a pop. ``reverse=True`` keys the
    way back out (``StarCowerOut``). Not cyclic."""
    _check(frames, samples, intensity)
    bones = _prepare(arm, bones)
    start, end = 1, frames + 1
    target = _cower_angles(0.0, intensity, cover, _jointed(bones))  # the loop's first frame

    def ease(t: float) -> float:  # fast start, soft landing — a flinch, not a wave
        return math.sin(0.5 * math.pi * t)

    def pose_at(t: float) -> None:
        amount = ease(1.0 - t) if reverse else ease(t)
        _apply(arm, bones, target, amount)

    key_sampled_loop(arm, start, end, samples, pose_at, wrap=False, bones=bones.all())
    action = name_action(arm, name or ("StarCowerOut" if reverse else "StarCowerIn"))
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action
