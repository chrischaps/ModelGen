"""Feeling - what a face does when somebody is happy, sad, angry, afraid or surprised.

Flint has no morph targets, so a feeling is a pose of the joints in a face: the corners of the mouth, two
lips, two cheeks, the brows, the lids and the jaw. Each is said the way an animator says it ("corners up and
out, cheeks up into the lids") and in measures of the face it is on: a mouth's corner goes by shares of the
mouth's width, a brow and a cheek by shares of the eye, a lid by shares of its opening. So one short table works for
anybody the controls can make.

    pose = feel(skeleton, "afraid")             # or feel(skeleton, "afraid", 0.4), or feel(skeleton, dict(smile=0.2))

:func:`shut` blinks over a feeling. As clips they key the face and nothing else, so that a game can lay
one over a walk (``modelgen.animations.keeper_clips``).
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.acting import merge
from modelgen.skeleton import Move, Pose, Skeleton, partly, turn

BONES = ("jaw", "lip_up", "lip_low", *(f"{b}{t}" for b in ("eye", "lid", "lid_low", "brow", "cheek", "corner") for t in (".R", ".L")))

# What each word means, and its measure:
#   smile, wide     corners up; corners out along the teeth (below 0: in)          half the mouth's width
#   upper, lower    the lips up; pout: both lips forward                           half the mouth's width
#   jaw             open                                                           degrees
#   cheek           up into the eye                                                the eyeball
#   raise_, knit    brows up; brows together                                       the eyeball
#   worry           inner ends of the brows up, outer ends down (below 0: a frown) degrees
#   lid, under      upper lid up; lower lid up                                     the opening of the eye, or an ordinary one if that is more
#   down            where the eyes look                                            degrees
FEELINGS: dict[str, dict[str, float]] = {
    "happy": dict(smile=0.38, wide=0.18, upper=0.05, jaw=4.0, cheek=0.20, raise_=0.16, under=0.32),
    "sad": dict(smile=-0.30, wide=-0.04, upper=0.02, lower=0.10, pout=0.05, raise_=0.05, knit=0.13, worry=17.0, lid=-0.34, under=0.06, down=10.0),
    "angry": dict(smile=-0.20, wide=-0.10, upper=0.04, lower=0.12, pout=0.04, cheek=0.06, raise_=-0.20, knit=0.13, worry=-15.0, lid=-0.08, under=0.22),
    "afraid": dict(smile=-0.20, wide=0.24, lower=-0.10, jaw=7.0, raise_=0.32, knit=0.14, worry=13.0, lid=0.32, under=0.10),
    "surprised": dict(smile=-0.02, wide=-0.20, pout=0.06, jaw=15.0, raise_=0.62, lid=0.40, under=-0.06),
}


def _climb(bone) -> float:
    """Degrees above level that a lid's edge stands at rest, seen from the middle of its eye."""
    d = bone.direction
    return math.degrees(math.atan2(d[2], d[1]))


def feel(skeleton: Skeleton, how: str | dict[str, float], much: float = 1.0) -> Pose:
    """A face that feels ``how``: a name from :data:`FEELINGS`, or some of its words. ``much`` is how strongly."""
    h = {k: v * much for k, v in (FEELINGS[how] if isinstance(how, str) else how).items()}
    unknown = set(h) - {k for f in FEELINGS.values() for k in f}
    if unknown:
        raise KeyError(f"no part of a feeling called {', '.join(sorted(unknown))}")
    g = lambda word: h.get(word, 0.0)                                                # noqa: E731
    s = skeleton
    middle = np.asarray(s["lip_up"].tail)
    half = abs(s["corner.R"].tail[0] - s["corner.L"].tail[0]) / 2
    pose = {"jaw": Move(turn("x", -g("jaw"))), "lip_up": Move(shift=half * np.array([0.0, g("pout"), g("upper")])),
            "lip_low": Move(shift=half * np.array([0.0, g("pout"), g("lower")]))}
    for tag, side in ((".R", 1), (".L", -1)):
        lid, low, eye = s["lid" + tag], s["lid_low" + tag], np.asarray(s["eye" + tag].head)
        ball = float(np.linalg.norm(np.subtract(lid.tail, eye)))
        opening = _climb(lid) - _climb(low)
        wider = max(opening, 38.0)                                             # fear shows the white of an eye, however narrow
        corner, cheek, brow = np.asarray(s["corner" + tag].tail), s["cheek" + tag], s["brow" + tag]
        # Lips lie on a barrel of teeth: a corner pulled aside goes back round it, and one pulled up makes for the cheekbone.
        aside = np.array([corner[0] - middle[0], 1.4 * min(0.0, corner[1] - middle[1]), 0.0])
        aside /= np.linalg.norm(aside)
        rise = np.subtract(cheek.head, corner)
        rise = rise / np.linalg.norm(rise) if g("smile") > 0 else np.array([0.12 * side, -0.10, 1.0])
        pose["corner" + tag] = Move(shift=half * (g("smile") * rise + g("wide") * aside))
        pose["cheek" + tag] = Move(shift=ball * g("cheek") * (cheek.direction + (0, 0.35, 0)))
        lift = min(ball * g("raise_"), 0.65 * float(np.linalg.norm(np.subtract(brow.tail, brow.head))))                # and no further than there is room
        pose["brow" + tag] = Move(turn("y", side * g("worry")), lift * brow.direction + ball * g("knit") * np.array([-side, 0.15, 0.0]))
        pose["lid" + tag] = Move(turn("x", wider * g("lid")))
        pose["lid_low" + tag] = Move(turn("x", opening * g("under")))
        pose["eye" + tag] = Move(turn("x", -g("down")))
    return pose


def shut(skeleton: Skeleton, pose: Pose, much: float) -> Pose:
    """``pose`` with the eyes closed by ``much`` (0..1). However wide they were, they meet where they always do."""
    from modelgen.animations.keeper_clips import blink

    lids = [f"{lid}{tag}" for lid in ("lid", "lid_low") for tag in (".R", ".L")]
    let_go = {b: Move(partly(pose[b].rotate, 1 - much), pose[b].shift * (1 - much)) for b in lids if b in pose}
    return merge({**pose, **let_go}, blink(skeleton, much))
