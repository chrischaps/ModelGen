"""Animation — the animator's toolkit, independent of how the rig was built.

An animator works in Pose mode: scrub to a frame, select some bones, rotate them
(``R X 5``), press ``I`` to key, repeat; then loop the clip. These helpers wrap
exactly those steps so an animation module reads like that session. Nothing here
knows about meshes or how bones were created; only bone *names* matter.

Project policy: prefer ``bpy.ops`` (see CLAUDE.md). The few places that touch
data directly (action renaming, F-Curve modifiers) have no headless-safe operator
equivalent — those ops need a Graph Editor / Dope Sheet region — and say so.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import bpy

from modelgen.scene import ensure_object_mode, select_only


def _screen_context():
    """Keying operators poll for an editor area, which a headless run lacks, yet the
    background process still owns one window with a screen. Borrow its first area so
    ``bpy.ops.anim.*`` behave exactly as if ``I`` were pressed in the viewport."""
    win = bpy.context.window_manager.windows[0]
    area = win.screen.areas[0]
    return bpy.context.temp_override(
        window=win, screen=win.screen, area=area, region=area.regions[-1]
    )


# --- Mode / selection -----------------------------------------------------


def enter_pose_mode(arm) -> None:
    """Make ``arm`` active and switch to Pose mode."""
    if bpy.context.view_layer.objects.active is not arm or arm.mode != "POSE":
        ensure_object_mode()
        select_only(arm)
        bpy.ops.object.mode_set(mode="POSE")


def select_bones(arm, names) -> None:
    """Select exactly ``names`` (the last one becomes the active bone)."""
    enter_pose_mode(arm)
    bpy.ops.pose.select_all(action="DESELECT")
    for n in names:
        if n not in arm.data.bones:
            raise KeyError(f"{arm.name} has no bone {n!r}")
        # Select > Select Pattern: the headless stand-in for clicking the bone.
        bpy.ops.object.select_pattern(pattern=n, case_sensitive=True, extend=True)
    arm.data.bones.active = arm.data.bones[names[-1]] if names else None


def select_all_bones(arm) -> None:
    enter_pose_mode(arm)
    bpy.ops.pose.select_all(action="SELECT")


# --- Timeline --------------------------------------------------------------


def go_to_frame(frame: int) -> None:
    bpy.context.scene.frame_set(int(frame))


def set_playback(start: int, end: int, fps: int | None = None) -> None:
    """Set the scene's frame range (and optionally fps) to match the clip."""
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = int(start), int(end)
    if fps is not None:
        scene.render.fps = int(fps)


def use_euler_rotation(arm, names, mode: str = "XYZ") -> None:
    """Animators prefer Euler curves they can read in the Graph Editor."""
    for n in names:
        arm.pose.bones[n].rotation_mode = mode


# --- Posing (what the animator does with the mouse) -----------------------


def rest_pose(arm) -> None:
    """Alt+G / Alt+R / Alt+S on every bone: back to the rest pose."""
    select_all_bones(arm)
    bpy.ops.pose.transforms_clear()


def rotate_bone(arm, name: str, axis: str, degrees: float) -> None:
    """``R`` then ``X``/``Y``/``Z`` twice: rotate one bone about its own local axis."""
    axis = axis.upper()
    select_bones(arm, [name])
    bpy.ops.transform.rotate(
        value=math.radians(degrees),
        orient_axis=axis,
        orient_type="LOCAL",
        constraint_axis=tuple(a == axis for a in "XYZ"),
    )


def translate_bone(arm, name: str, offset) -> None:
    """``G`` in local space: nudge one bone by ``offset`` along its own axes."""
    select_bones(arm, [name])
    bpy.ops.transform.translate(value=tuple(offset), orient_type="LOCAL")


def scale_bone(arm, name: str, factor) -> None:
    """``S``: scale one bone (e.g. a chest swelling on an inhale)."""
    if isinstance(factor, (int, float)):
        factor = (factor, factor, factor)
    select_bones(arm, [name])
    bpy.ops.transform.resize(value=tuple(factor), orient_type="LOCAL")


# --- Keying ----------------------------------------------------------------


def key_whole_character(
    arm, interpolation: str = "BEZIER", bones: Iterable[str] | None = None
) -> None:
    """Press ``I`` with the *Whole Character* keying set: key loc/rot/scale of every
    bone at the current frame, so the pose is captured completely and the clip
    loops without stray bones drifting.

    With ``bones`` given, press ``I`` with only those bones selected (the
    *LocRotScale* keying set) instead — the way an animator keys an overlay clip
    that must leave every other bone to the layer underneath."""
    # "New keyframe" interpolation is a user preference in Blender; set it the way
    # an animator would in Preferences > Animation before keying.
    bpy.context.preferences.edit.keyframe_new_interpolation_type = interpolation
    if bones is None:
        select_all_bones(arm)
        keying_set = "WholeCharacter"
    else:
        select_bones(arm, list(bones))
        keying_set = "LocRotScale"
    with _screen_context():
        bpy.ops.anim.keyframe_insert_by_name(type=keying_set)


# --- The clip --------------------------------------------------------------


def current_action(arm):
    ad = arm.animation_data
    return ad.action if ad else None


def new_action(arm) -> None:
    """Unlink the current action so the next key lands in a fresh one (the Dope
    Sheet's *New Action* button; ``bpy.ops.action.new`` needs a Dope Sheet region,
    which a headless run has none of, so this is a direct data write)."""
    if arm.animation_data is not None:
        arm.animation_data.action = None


def name_action(arm, name: str):
    """Rename the action the keys landed in (the Dope Sheet's name field — no
    headless operator renames an action, so this is a direct data write)."""
    action = current_action(arm)
    if action is None:
        raise RuntimeError(f"{arm.name} has no action yet; key something first")
    action.name = name
    return action


def remove_bone_channels(action, names: Iterable[str]) -> int:
    """Dope Sheet > select the channels of ``names`` > ``X``: drop every F-Curve of
    those bones from ``action`` (``anim.channels_delete`` needs a Dope Sheet
    region, so the curves are removed via data). A body clip keyed with *Whole
    Character* uses this to hand bones over to an overlay layer. Returns how
    many curves were removed."""
    paths = {f'pose.bones["{n}"]' for n in names}
    removed = 0
    for fc in list(action_fcurves(action)):
        if any(fc.data_path.startswith(p + ".") for p in paths):
            _owner_of(action, fc).remove(fc)
            removed += 1
    return removed


def _owner_of(action, fc):
    """The F-Curve collection ``fc`` lives in (slotted channelbag or legacy)."""
    if fc in list(getattr(action, "fcurves", []) or []):
        return action.fcurves
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                if fc in list(bag.fcurves):
                    return bag.fcurves
    raise LookupError("F-Curve not found on action")


def action_fcurves(action):
    """All F-Curves of ``action``, across slotted (4.4+) and legacy layouts."""
    curves = list(getattr(action, "fcurves", []) or [])
    if curves:
        return curves
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                curves.extend(bag.fcurves)
    return curves


def make_cyclic(action, *, smooth_loop: bool = True, offset_bones: Iterable[str] = ()) -> int:
    """Loop the clip forever: a *Cycles* F-Modifier on every curve (Graph Editor >
    Channel > Add F-Curve Modifier). ``graph.fmodifier_add`` needs a Graph Editor
    region, which a headless run has none of, so modifiers are added via data.

    The *location* curves of ``offset_bones`` (typically the root) repeat *with
    offset* — each cycle picks up where the last left off, so root motion keeps
    travelling — and get linear keys so the speed is constant.
    Returns the number of curves made cyclic."""
    offset_paths = {f'pose.bones["{name}"].location' for name in offset_bones}
    curves = action_fcurves(action)
    for fc in curves:
        if not any(m.type == "CYCLES" for m in fc.modifiers):
            fc.modifiers.new("CYCLES")
        if fc.data_path in offset_paths:
            for mod in fc.modifiers:
                if mod.type == "CYCLES":
                    mod.mode_before = mod.mode_after = "REPEAT_OFFSET"
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
        elif smooth_loop:
            # Cycle-aware handles: the first/last keys blend through the loop point.
            fc.auto_smoothing = "CONT_ACCEL"
            for kp in fc.keyframe_points:
                kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()
    return len(curves)


# --- Layering (the NLA editor) --------------------------------------------


def push_down(
    arm, action=None, *, track_name: str | None = None, blend: str = "REPLACE", start: int | None = None
):
    """The NLA editor's *Push Down*: move ``action`` (default: the current one) into
    a strip on a new track above any existing tracks, and unlink it so the next
    keys start a fresh action. ``bpy.ops.nla.action_pushdown`` needs an NLA editor
    region, so tracks and strips are created via data.

    ``blend`` is the strip's blend type: ``REPLACE`` keeps the clip a separate
    layer (only the channels it keys override the tracks below); ``COMBINE`` adds
    its motion on top. The strip keeps the action's own length so Cycles
    modifiers (and root-motion REPEAT_OFFSET) keep running past it.
    Returns the strip."""
    action = action or current_action(arm)
    if action is None:
        raise RuntimeError(f"{arm.name} has no action to push down")
    ad = arm.animation_data_create()
    track = ad.nla_tracks.new()
    track.name = track_name or action.name
    first = int(start if start is not None else action.frame_range[0])
    strip = track.strips.new(action.name, first, action)
    slots = getattr(action, "slots", None)
    if slots:
        strip.action_slot = slots[0]
    strip.blend_type = blend
    strip.influence = 1.0  # strips.new() leaves it at 0: the strip would do nothing
    strip.use_sync_length = False
    ad.action = None
    return strip


def layer_actions(arm, base, *layers, blend: str = "COMBINE"):
    """Stack ``base`` (REPLACE) and then each of ``layers`` (``blend``) as NLA
    tracks, bottom to top. Returns the strips in that order."""
    strips = [push_down(arm, base, blend="REPLACE")]
    strips += [push_down(arm, layer, blend=blend) for layer in layers]
    return strips


def build_clip_set(arm, builders, *, layered: bool = True, hand_over: Iterable[str] = ()):
    """Key several clips on one armature. ``builders`` is ``[(label, callable)]``;
    each callable keys a clip on a fresh action and returns it. With ``layered``
    every clip is pushed down to its own NLA track so they coexist in the file
    (export them as separate animations with ``animation_mode="ACTIONS",
    sampled=False``); otherwise the single clip stays the active action.
    ``hand_over`` bones have their channels removed from every clip — they
    belong to an overlay layer. Returns ``[(label, action)]``."""
    hand_over = list(hand_over)
    clips = []
    for label, build in builders:
        new_action(arm)
        action = build()
        if hand_over:
            remove_bone_channels(action, hand_over)
        if layered:
            push_down(arm, action, blend="REPLACE")
        clips.append((label, action))
    return clips


# --- Blocking a cycle ------------------------------------------------------


def key_sampled_loop(
    arm,
    start: int,
    end: int,
    samples: int,
    pose_at,
    *,
    wrap: bool = True,
    bones: Iterable[str] | None = None,
) -> list[int]:
    """Block a cycle the way an animator does on twos/fours: visit ``samples``
    evenly spaced frames from ``start`` to ``end`` (inclusive — frame ``end`` is the
    loop point and repeats frame ``start``), and at each one scrub, clear to rest,
    call ``pose_at(phase)`` (``phase`` runs 0 → 1 across the cycle) and press ``I``.
    Bezier keys plus :func:`make_cyclic`'s smoothing fill in the in-betweens.
    With ``wrap=False`` the last sample is posed at ``phase == 1.0`` rather than
    ``0.0`` so a travelling clip (root motion) can key where the cycle *ends*;
    ``pose_at`` is then responsible for wrapping its cyclic parts itself.
    ``bones`` restricts keying to those bones (an overlay clip); see
    :func:`key_whole_character`. Returns the frames that were keyed."""
    bones = list(bones) if bones is not None else None
    if samples < 3:
        raise ValueError("samples must be >= 3 (start, at least one pose, end)")
    if end <= start:
        raise ValueError("end must be after start")
    span = end - start
    frames = sorted({start + round(span * i / (samples - 1)) for i in range(samples)})
    for frame in frames:
        phase = (frame - start) / span
        # Scrub, then pose, then key: changing frame re-evaluates the action and
        # would wipe a pose that had not been keyed yet.
        go_to_frame(frame)
        rest_pose(arm)
        pose_at(phase % 1.0 if wrap else phase)  # wrapped: frame `end` == frame `start`
        key_whole_character(arm, bones=bones)
    return frames
