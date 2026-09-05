"""Breathing idle — the first clip every character gets.

Built as an animator would: drop the arms from the T-pose to hang at the sides
(the held *stance*), key it, scrub forward, lift the chest and shoulders for the
inhale and key it, scrub to the end and key the stance again, then loop the clip
with a Cycles modifier. An inhale is quicker than the exhale, so
the peak sits before the midpoint of the cycle.

The clip is independent of the modelling and rigging code: it takes an armature and
a :class:`BreathingBones` map of *roles* to bone names (defaults match
``modelgen.rigging.HUMANOID_BONES``). Roles whose bone is missing are skipped, so a
torso-only rig still breathes.
"""

from __future__ import annotations

from dataclasses import dataclass

from modelgen.animation import (
    go_to_frame,
    key_whole_character,
    make_cyclic,
    name_action,
    rest_pose,
    rotate_bone,
    scale_bone,
    set_playback,
    translate_bone,
    use_euler_rotation,
)


@dataclass(frozen=True)
class BreathingBones:
    """Which bone plays which role. ``None`` skips the role."""

    hips: str | None = "hips"
    spine: str | None = "spine"
    chest: str | None = "chest"
    neck: str | None = "neck"
    head: str | None = "head"
    shoulders: tuple[str, ...] = ("shoulder.R", "shoulder.L")
    upper_arms: tuple[str, ...] = ("upper_arm.R", "upper_arm.L")
    forearms: tuple[str, ...] = ("forearm.R", "forearm.L")

    def present(self, arm) -> "BreathingBones":
        """Drop any role whose bone is not on ``arm``."""
        names = {b.name for b in arm.data.bones}

        def keep(n):
            return n if n in names else None

        return BreathingBones(
            hips=keep(self.hips), spine=keep(self.spine), chest=keep(self.chest),
            neck=keep(self.neck), head=keep(self.head),
            shoulders=tuple(s for s in self.shoulders if s in names),
            upper_arms=tuple(s for s in self.upper_arms if s in names),
            forearms=tuple(s for s in self.forearms if s in names),
        )

    def all(self) -> list[str]:
        single = [n for n in (self.hips, self.spine, self.chest, self.neck, self.head) if n]
        return single + list(self.shoulders) + list(self.upper_arms) + list(self.forearms)


def build_breathing_idle(
    arm,
    bones: BreathingBones = BreathingBones(),
    *,
    frames: int = 96,
    fps: int = 24,
    depth: float = 1.0,
    inhale_fraction: float = 0.42,
    arm_hang: float = 90.0,
    elbow_bend: float = 8.0,
    name: str = "BreathingIdle",
    set_scene_range: bool = True,
):
    """Animate a looping breath on ``arm`` and return the action.

    ``frames`` is one full breath (96 @ 24 fps = a relaxed 4 s), ``depth`` scales
    every offset (1.0 is subtle — an idle should never shout), ``inhale_fraction``
    places the inhale peak within the cycle. ``arm_hang`` is how far (degrees) the
    arms drop from the T-pose toward the sides — 90 hangs them, 0 keeps the T-pose —
    and ``elbow_bend`` softens the elbows so the arms do not hang ramrod straight.
    """
    if frames < 3:
        raise ValueError("frames must be >= 3 (rest, inhale, rest)")
    if not 0.0 < inhale_fraction < 1.0:
        raise ValueError("inhale_fraction must be between 0 and 1")
    if depth < 0:
        raise ValueError("depth must be >= 0")
    bones = bones.present(arm)
    if not bones.all():
        raise ValueError(f"{arm.name} has none of the bones the breathing idle uses")

    start, end = 1, frames + 1  # frame `end` repeats frame `start`: a seamless loop
    peak = start + round((end - start) * inhale_fraction)
    use_euler_rotation(arm, bones.all())

    # Always scrub first, then pose, then key: changing frame re-evaluates the
    # action and would overwrite a pose that had not been keyed yet.
    # 1. Frame 1 — key the stance (the exhaled, settled body, arms at the sides).
    go_to_frame(start)
    rest_pose(arm)
    _pose_stance(arm, bones, arm_hang, elbow_bend)
    key_whole_character(arm)

    # 2. Inhale peak — pose the breath on top of the stance and key it.
    go_to_frame(peak)
    rest_pose(arm)
    _pose_stance(arm, bones, arm_hang, elbow_bend)
    _pose_inhale(arm, bones, depth)
    key_whole_character(arm)

    # 3. Last frame — back to the stance; identical to frame 1 so the loop is seamless.
    go_to_frame(end)
    rest_pose(arm)
    _pose_stance(arm, bones, arm_hang, elbow_bend)
    key_whole_character(arm)

    action = name_action(arm, name)
    make_cyclic(action)
    if set_scene_range:
        set_playback(start, end - 1, fps)
    return action


def _pose_stance(arm, bones: BreathingBones, arm_hang: float, elbow_bend: float) -> None:
    """The held part of the idle: arms dropped from the T-pose to hang at the sides,
    elbows softened. Sign conventions (probed on the symmetrized humanoid rig):
    upper_arm X- drops the arm on both sides; forearm Z+ bends .R's elbow forward,
    .L needs Z- (Z is not mirrored)."""
    for up in bones.upper_arms:
        if abs(arm_hang) > 1e-9:
            rotate_bone(arm, up, "X", -arm_hang)
    for fore in bones.forearms:
        if abs(elbow_bend) > 1e-9:
            sign = -1.0 if fore.endswith(".L") else 1.0
            rotate_bone(arm, fore, "Z", sign * elbow_bend)


def _pose_inhale(arm, bones: BreathingBones, depth: float) -> None:
    """The inhale, as an animator would block it: the chest lifts and opens, the
    spine straightens a touch, the shoulders rise, the head counters to stay level,
    and the whole body floats up a hair on the hips."""
    d = depth
    # Sign conventions (checked on the symmetrized humanoid rig): +X on a spine bone
    # leans it back; +X on a shoulder bone lifts its tip on both sides, since
    # Symmetrize mirrors bone rolls.
    if bones.hips:
        translate_bone(arm, bones.hips, (0.0, 0.006 * d, 0.0))  # bone-local Y = up the spine
    if bones.spine:
        rotate_bone(arm, bones.spine, "X", 1.2 * d)  # straighten (lean back)
    if bones.chest:
        rotate_bone(arm, bones.chest, "X", 2.5 * d)  # lift and open
        scale_bone(arm, bones.chest, (1.0 + 0.03 * d, 1.0, 1.0 + 0.04 * d))  # swell
    if bones.neck:
        rotate_bone(arm, bones.neck, "X", -2.0 * d)  # counter: keep the gaze level
    if bones.head:
        rotate_bone(arm, bones.head, "X", -1.0 * d)
    for s in bones.shoulders:
        rotate_bone(arm, s, "X", 3.0 * d)  # shoulders rise
    for up in bones.upper_arms:
        rotate_bone(arm, up, "X", 1.5 * d)  # hanging arms drift out a hair with the ribs
