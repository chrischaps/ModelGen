"""Sculpt - shaping a face by hand, and finding others like it.

* **Pulling.** Take hold of a point of the face and drag it: :func:`pull` works out which controls
  move that point that way and moves those. So the hand and the sliders are one thing, and
  whatever is dragged can still be read, locked and typed. It is inverse kinematics with sliders
  for joints. How far each control carries each point is measured once, on the plain head
  (:class:`Grips`): everybody has the same mesh plan, so it serves them all, and what it gets
  slightly wrong for one face is put right by measuring where the point went.
* **Relatives.** :func:`like` makes somebody who could be family.
* **Easing.** :func:`eased` takes a face that folds back towards the ordinary until it is sound.

What is ``locked`` none of them touch. Numpy only.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from modelgen.face import BROAD, CONTROLS, FINE, Face
from modelgen.form import Form
from modelgen.head import CHIN, FORWARD_BY, Head, head_of

STEP = 0.6              # how far each control is moved, both ways, to see what it does
SOFT = 0.0012           # metres: below this a control is thought too weak to be worth moving far
HANDFUL = 4             # controls one pull may move
ASKEW = 0.45            # what makes a face lopsided is chosen only when nothing else will do
LOCAL = 0.05            # a control felt over more of the head than this gives way to one that belongs to the spot
AMPLE = 0.004           # metres for a whole unit: a control that carries a point this far is strong enough, and more earns nothing


# --- What each control carries ------------------------------------------------------------------


def _handles(face: Face) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    """Every point of a head one could take hold of, with beard and cap, measured from between the eyes."""
    from modelgen.generators import keeper as K

    form, head = Form("handles"), Head(face)
    head.lay(form, 0)
    head.brows(form, 0)
    K._moustache(form, 0, head)
    K._beard(form, 0, head)
    K._cap(form, 1, head)
    names, points = [], []
    for part, grid in form.grids.items():
        for (i, j), v in np.ndenumerate(grid.ids):
            names.append((part, i, j))
            points.append(form.points[v])
    return names, np.array(points) - (0.0, FORWARD_BY, CHIN + head.long)


def _moves(name: str) -> np.ndarray:
    """How far one control carries each handle, in metres for one whole unit."""
    less, more = (_handles(Face.of({name: s * STEP}))[1] for s in (-1, 1))
    return (more - less) / (2 * STEP)


@dataclass
class Grips:
    """``moves[c, k]`` is how far control ``names[c]`` carries handle ``k``, and ``share[c, k]`` how
    much of that control's whole effect is felt there (1 where it does most)."""

    names: tuple[str, ...]
    handles: dict[tuple[str, int, int], int]
    moves: np.ndarray

    def __post_init__(self):
        size = np.linalg.norm(self.moves, axis=2)
        self.share = size / np.maximum(size.max(axis=1, keepdims=True), 1e-9)
        self.own = (LOCAL / np.maximum(self.share.mean(axis=1), LOCAL)) ** 0.8

    @classmethod
    def measure(cls, names: Iterable[str] = FINE, run=map) -> "Grips":
        """``run`` is ``map``, or a pool's: it is two heads for every control."""
        names = tuple(names)
        keys, _ = _handles(Face())
        return cls(names, {k: i for i, k in enumerate(keys)}, np.array(list(run(_moves, names))))

    @classmethod
    def kept(cls, folder: str | Path, run=map) -> "Grips":
        """Measured once for each version of the code that shapes a head."""
        here = Path(__file__).parent
        code = b"".join((here / f).read_bytes() for f in ("sculpt.py", "head.py", "face.py", "form.py", "generators/keeper.py"))
        path = Path(folder) / f"grips-{hashlib.sha256(code).hexdigest()[:16]}.npy"
        keys, _ = _handles(Face())
        if path.exists():
            moves = np.load(path)
            if moves.shape == (len(FINE), len(keys), 3):
                return cls(FINE, {k: i for i, k in enumerate(keys)}, moves.astype(float))
        grips = cls.measure(run=run)
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in path.parent.glob("grips-*.npy"):
            old.unlink()
        np.save(path, grips.moves.astype(np.float32))
        return grips

    def choose(self, handle: tuple[str, int, int], facing, locked: Iterable[str] = ()) -> list[int]:
        """The few controls that best move ``handle`` across the view: the one that does it most,
        the one that does most in the other direction, and any nearly as good."""
        k = self.handles[handle]
        flat = _across(facing)
        shut = {"eye_height", *locked}                             # places are measured from the eyes, so that one seems to move all but them
        v = self.moves[:, k] @ flat
        care = self.share[:, k] * self.own * np.array([ASKEW if CONTROLS[n].group == "askew" else 1.0 for n in self.names])
        care = care * np.array([n not in shut for n in self.names])
        far = np.linalg.norm(v, axis=1)
        care = care * np.minimum(1.0, AMPLE / np.maximum(far, 1e-9))
        much = care * far
        first = int(np.argmax(much))
        if much[first] < 2e-5:
            return []
        along = v[first] / np.linalg.norm(v[first])
        other = care * np.linalg.norm(v - np.outer(v @ along, along), axis=1)
        second = int(np.argmax(other))
        chosen = [first] + ([second] if other[second] > 2e-5 and second != first else [])
        for c in np.argsort(-much):
            if len(chosen) >= HANDFUL or much[c] < 0.45 * much[first]:
                break
            if int(c) not in chosen:
                chosen.append(int(c))
        return chosen


def _across(facing) -> np.ndarray:
    """The part of a movement that is seen: nothing is asked for towards or away from the eye."""
    f = np.asarray(facing, float)
    f = f / max(np.linalg.norm(f), 1e-9)
    return np.eye(3) - np.outer(f, f)


def pull(face: Face, handle: tuple[str, int, int], to, where: Callable[[Face], np.ndarray], grips: Grips, *, facing=(0.0, 1.0, 0.0),
         locked: Iterable[str] = (), turns: int = 1, near: float = 0.0002) -> tuple[Face, list[str], float]:
    """Move ``handle`` of ``face`` towards ``to`` (metres from between the eyes). ``where`` says where the
    handle is on a face. Each turn costs one new head. Returns the face, which controls it moved,
    and how far off across the view the handle still is."""
    flat = _across(facing)
    chosen = grips.choose(handle, facing, locked)
    k = grips.handles[handle]
    off = flat @ (np.asarray(to, float) - where(face))
    for _ in range(turns if chosen else 0):
        if np.linalg.norm(off) < near:
            break
        care = np.maximum(grips.share[chosen, k] * grips.own[chosen], 0.03)          # what belongs here goes first; the rest when it runs out
        reach = (grips.moves[chosen, k] @ flat) * care[:, None]
        now = np.array([face[grips.names[c]] for c in chosen])
        lo, hi = (np.array([getattr(CONTROLS[grips.names[c]], end) for c in chosen]) for end in ("low", "high"))
        step, free, left = np.zeros(len(chosen)), np.ones(len(chosen), bool), off.copy()
        for _ in chosen:                                          # what runs into its end stops there, and the rest take over
            a = reach[free]
            step[free] = care[free] * np.linalg.solve(a @ a.T + SOFT**2 * np.eye(len(a)), a @ left)
            held = np.clip(now + step, lo, hi) - now
            over = free & (np.abs(held - step) > 1e-9)
            step = held
            if not over.any() or not (free & ~over).any():
                break
            free &= ~over
            left = off - (step[~free] / care[~free]) @ reach[~free]
        if np.abs(step).max() < 1e-4:
            break
        face = face.but(**{grips.names[c]: round(float(v), 4) for c, v in zip(chosen, now + step)})
        off = flat @ (np.asarray(to, float) - where(face))
    return face, [grips.names[c] for c in chosen], float(np.linalg.norm(off))


# --- Others -------------------------------------------------------------------------------------------


def faults(face: Face) -> list[str]:
    return list(_faults(face))


@lru_cache(maxsize=256)
def _faults(face: Face) -> tuple[str, ...]:
    return tuple(head_of(face).faults())


def eased(face: Face, locked: Iterable[str] = ()) -> Face:
    """``face`` itself when it is sound; otherwise the nearest sound one on the way back to the
    ordinary: the fine controls first, then the broad ones too."""
    if not faults(face):
        return face
    given, locked = dict(face.given), set(locked)
    for names in (FINE, (*FINE, *BROAD)):
        for share in (0.9, 0.8, 0.7, 0.6, 0.45, 0.3, 0.15, 0.0):
            back = {n: CONTROLS[n].rest + (v - CONTROLS[n].rest) * share if n in names and n not in locked else v for n, v in given.items()}
            if not faults(found := Face.of(back)):
                return found
    return face


def like(face: Face, seed: int, *, wild: float = 0.5, locked: Iterable[str] = ()) -> Face:
    """Somebody who could be family. Most things about them shift a little and a dozen shift
    more; ``wild`` 0 is a twin and 1 a distant cousin."""
    dice, locked = random.Random(seed), set(locked)
    v = {}
    for name in BROAD:
        c = CONTROLS[name]
        v[name] = face[name] + dice.gauss(0, 0.11 if name in ("age", "cartoon", "uneven") else 0.20) * wild * (c.high - c.low) * (0.5 if name == "age" else 1.0)
    for name in FINE:
        v[name] = face[name] + dice.gauss(0, 0.16) * wild
    for name in dice.sample(FINE, 14):
        v[name] = face[name] + dice.gauss(0, 0.95) * wild
    return eased(Face.of({**v, **{n: face[n] for n in locked if n in CONTROLS}}), locked)
