"""Stuff - what parts are made of. One entry per region: its colour, how it takes light, and its paint.

The creator page uses ``colour`` and ``made``; the shipped texture uses ``colour``, ``rough`` and ``paint``. ``paint``
is given a :class:`modelgen.paint.Painter` and a :class:`Place`, and never says where it is in numbers of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Place:
    """What paint may ask about whoever it is for."""

    here: Callable                 # a feature's name (and a shift) -> where it is on the figure
    scale: float                   # metres of the figure to a metre of the head
    wears: object


@dataclass(frozen=True)
class Stuff:
    made: str                      # cloth, hair, curls, rubber, metal: how the page lights it
    colour: Callable
    rough: float
    paint: Callable


def _dark(colour, much: float):
    return tuple(c * much for c in colour)


def _wool(p, at: Place) -> None:
    around, station = p.along("around"), p.along("station")
    ribs, stitches = p.wave(around, 38.0), p.wave(station, 40.0)
    knit = p.math("ADD", p.math("MULTIPLY", ribs, 0.72), p.math("MULTIPLY", stitches, 0.28))
    p.shade(p.remap(knit, 0.48, 1.25))
    p.shade(p.remap(p.noise(16.0, detail=4.0), 0.80, 1.20))
    p.bump(knit, 0.8, 0.0038)


def _tweed(p, at: Place) -> None:
    around, station = p.along("around"), p.along("station")
    bone = p.wave(p.math("ADD", p.math("MULTIPLY", station, 1.0), p.math("MULTIPLY", p.zigzag(around, 26.0), 0.030)), 34.0)      # herringbone
    p.shade(p.remap(bone, 0.70, 1.22))
    p.shade(p.remap(p.noise(300.0, detail=2.0), 0.72, 1.28))
    p.tint((0.42, 0.22, 0.08), p.step(p.noise(170.0, detail=1.0), 0.64, 0.70), 0.55)                                          # flecks
    p.shade(0.62, p.band(p.wave(around, 4.0), 0.0, 0.012, 0.010))                                                               # panels
    p.bump(bone, 0.35, 0.0016)


def _cloth(p, at: Place) -> None:
    p.shade(p.remap(p.noise(14.0, detail=4.0), 0.86, 1.14))
    p.bump(p.noise(420.0, detail=1.0), 0.18, 0.0008)


def _oilskin(p, at: Place) -> None:
    p.shade(p.remap(p.noise(17.0, detail=4.0), 0.80, 1.18))
    seam = p.band(p.wave(p.along("around"), 6.0), -1.0, 0.012, 0.010)
    p.shade(0.55, seam)
    p.roughness(p.remap(p.noise(22.0, detail=3.0), 0.26, 0.46))
    p.bump(p.noise(26.0, detail=2.0), 0.35, 0.0050)


def _straw(p, at: Place) -> None:
    around, station = p.along("around"), p.along("station")
    rounds = p.wave(station, 46.0)
    plait = p.wave(p.math("ADD", p.math("MULTIPLY", around, 90.0), p.math("MULTIPLY", station, 60.0)), 1.0)
    p.shade(p.remap(rounds, 0.52, 1.18))
    p.shade(p.remap(plait, 0.78, 1.16))
    p.shade(p.remap(p.noise(34.0, detail=4.0), 0.78, 1.16))
    p.bump(p.math("ADD", p.math("MULTIPLY", rounds, 0.7), p.math("MULTIPLY", plait, 0.3)), 0.8, 0.0030)


def _leather(p, at: Place) -> None:
    p.roughness(p.remap(p.noise(30.0, detail=3.0), 0.16, 0.34))


def _hair(p, at: Place) -> None:
    """Beard and brows: strands that fall, yellowed a little round the mouth."""
    fall = p.noise(210.0, stretch=(1.0, 1.0, 0.09), detail=2.0)
    locks = p.noise(46.0, stretch=(1.0, 1.0, 0.16), detail=2.0)
    p.shade(p.remap(fall, 0.55, 1.28))
    p.shade(p.remap(locks, 0.62, 1.22))
    k = at.scale
    grown = {"full": 0.40, "short": 0.30, "chops": 0.30, "chin": 0.30, "moustache": 0.20}.get(at.wears.beard, 0.0)
    p.tint((0.46, 0.33, 0.17), p.spot(at.here("mouth", 0, 0.012, 0.006), (0.030 * k, 0.04 * k, 0.018 * k)), grown)
    if at.wears.beard == "full":
        chin = at.here("under_chin")[2]
        p.shade(0.60, p.remap(p.axis("z"), 1, 0, src=(chin - 0.06 * k, chin - 0.01 * k)))
    p.bump(locks, 0.75, 0.0060)
    p.bump(fall, 0.55, 0.0022)


def _locks(p, at: Place) -> None:
    """Hair of the head: every strand keeps its direction from the whorl to its end."""
    crown = at.here("crown")
    fine = p.radial((0.0, crown[1], 0.0), "z", 30.0, along=3.0)
    broad = p.radial((0.0, crown[1], 0.0), "z", 7.0, along=2.0)
    p.shade(p.remap(fine, 0.52, 1.34))
    p.shade(p.remap(broad, 0.66, 1.26))
    station = p.along("station")
    p.shade(0.62, p.step(station, 0.90, 0.99))                               # the roots, and ends turned under
    p.roughness(p.remap(fine, 0.46, 0.70))
    p.bump(broad, 0.55, 0.0045)
    p.bump(fine, 0.50, 0.0018)


def _curls(p, at: Place) -> None:
    coils = p.cells(95.0)
    small = p.cells(260.0)
    p.shade(p.remap(coils, 1.35, 0.42))
    p.shade(p.remap(small, 1.20, 0.72))
    p.bump(p.math("SUBTRACT", 1.0, coils), 0.85, 0.0060)


def _plain(p, at: Place) -> None:
    pass


STUFF: dict[str, Stuff] = {
    "wool": Stuff("cloth", lambda s: s.cap, 0.92, _wool),
    "tweed": Stuff("cloth", lambda s: s.cap, 0.94, _tweed),
    "cloth": Stuff("cloth", lambda s: s.cap, 0.84, _cloth),
    "oilskin": Stuff("rubber", lambda s: s.cap, 0.36, _oilskin),
    "straw": Stuff("cloth", lambda s: tuple(0.30 * c + 0.70 * w for c, w in zip(s.cap, (0.62, 0.42, 0.17))), 0.80, _straw),
    "band": Stuff("cloth", lambda s: _dark(s.cap, 0.22), 0.80, _cloth),
    "leather": Stuff("metal", lambda s: (0.016, 0.015, 0.016), 0.22, _leather),
    "frames": Stuff("metal", lambda s: s.frames, 0.30, _plain),
    "hair": Stuff("hair", lambda s: s.hair, 0.72, _hair),
    "locks": Stuff("hair", lambda s: s.hair, 0.62, _locks),
    "curls": Stuff("curls", lambda s: s.hair, 0.88, _curls),
}
