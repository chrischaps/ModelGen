"""Stuff - what parts are made of. One entry per region: its colour, how it takes light, and its paint.

The creator page uses ``colour`` and ``made``; the shipped texture uses ``colour``, ``rough`` and ``paint``. ``paint``
is given a :class:`modelgen.paint.Painter` and a :class:`Place`, and never says where it is in numbers of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from modelgen.plan import KNEE_Z


@dataclass(frozen=True)
class Place:
    """What paint may ask about whoever it is for."""

    here: Callable                 # a feature's name (and a shift) -> where it is on the figure
    scale: float                   # metres of the figure to a metre of the head
    wears: object
    at: Callable                   # a point of the plan (x, y, z) -> where it is on the figure
    spec: object


@dataclass(frozen=True)
class Stuff:
    made: str                      # cloth, hair, curls, rubber, metal, stripes: how the page lights it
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


# --- Clothes ------------------------------------------------------------------------------------

FAR = 9.0                      # a spot this deep is a line of sight: whatever is in front of it


def _knit(ribs_round: float, rows: float, hem=None, yoke=None, welts=()):
    """A gansey: ribbed at hem, cuff and collar, moss stitch in the body, chevrons on the
    yoke. Fishing villages each had their own pattern; this one is ours. Places are
    shares of the garment's own length, so the pattern follows a sleeve round its elbow."""
    def paint(p, at: Place) -> None:
        around, station = p.along("around"), p.along("station")
        height = p.math("MULTIPLY", station, rows)
        relief = p.wave(around, ribs_round)
        if yoke:
            moss = p.math("MULTIPLY", p.both(p.wave(around, ribs_round * 1.5), p.wave(height, 46.0)), 0.75)
            point = p.math("MULTIPLY", p.zigzag(around, ribs_round / 5.0), 0.075)
            chevron = p.step(p.wave(p.math("ADD", height, point), 15.0), 0.30, 0.70)
            soft = 0.004
            in_hem, in_yoke = p.band(station, *hem, soft), p.band(station, *yoke, soft)
            plain = p.math("SUBTRACT", 1.0, p.either(in_hem, in_yoke))
            relief = p.either(p.either(p.both(in_hem, relief), p.both(in_yoke, chevron)), p.both(plain, moss))
            for lo, hi in welts:
                relief = p.either(relief, p.band(station, lo, hi, soft))
        p.shade(p.remap(relief, 0.50, 1.22))
        p.shade(p.remap(p.noise(9.0, detail=3.0), 0.82, 1.18))
        p.tint((0.20, 0.24, 0.27), p.both(relief, p.step(p.noise(38.0, detail=4.0), 0.45, 0.75)), 0.28)     # salt and years
        p.bump(relief, 0.85, 0.0042)
    return paint


def _canvas(leg: bool):
    """Pale where it bends, dark where it does not, tar at the hem of a leg that goes into a boot."""
    def paint(p, at: Place) -> None:
        p.shade(p.remap(p.noise(14.0, detail=5.0), 0.78, 1.22))
        knee, seat = at.at(0.10, 0.09, KNEE_Z + 0.01), at.at(0.09, -0.13, 0.76)
        p.tint((0.155, 0.135, 0.112), p.both(p.spot(knee, (0.075, 0.06, 0.085)), p.step(p.noise(60.0, detail=4.0), 0.25, 0.6)), 0.75)
        p.tint((0.120, 0.105, 0.090), p.spot(seat, (0.09, 0.07, 0.08)), 0.5)
        low = at.at(0, 0, 0.36 if at.wears.shoes == "seaboots" else 0.10)[2]
        p.shade(0.55, p.remap(p.axis("z"), 1, 0, src=(low - 0.02, low + 0.06)))
        if leg:
            p.shade(0.55, p.band(p.along("around"), 0.248, 0.262, 0.004))      # the outside seam
        p.bump(p.noise(16.0, stretch=(1.0, 1.0, 2.4), detail=2.0), 0.45, 0.010)
        p.bump(p.noise(420.0, detail=1.0), 0.20, 0.0008)
    return paint


def _rubber(p, at: Place) -> None:
    """Sea boots: scuffed pale at the toe, a moulded band at the top."""
    station = p.along("station")
    p.shade(p.remap(p.noise(11.0, detail=4.0), 0.80, 1.16))
    band = p.either(p.band(station, 0.055, 0.115, 0.008), p.band(station, 0.150, 0.162, 0.006))
    p.shade(0.62, band)
    scuff = _scuffs(p, at)
    p.tint((0.55, 0.43, 0.24), scuff, 0.55)
    mud = _mud(p)
    p.tint((0.075, 0.052, 0.034), mud, 0.80)
    p.roughness(p.remap(p.noise(26.0, detail=3.0), 0.28, 0.50))
    p.roughness(0.88, p.either(mud, p.math("MULTIPLY", scuff, 0.6)))
    p.bump(band, 0.6, 0.0025)


def _scuffs(p, at: Place):
    return p.both(p.either(p.spot(at.at(0.11, 0.25, 0.05), (0.10, 0.10, 0.06)), p.spot(at.at(0.10, -0.10, 0.05), (0.08, 0.05, 0.07))),
                  p.step(p.noise(95.0, stretch=(1, 1, 0.35), detail=5.0), 0.48, 0.62))


def _mud(p):
    return p.both(p.remap(p.axis("z"), 1, 0, src=(0.030, 0.105)), p.step(p.noise(32.0, detail=5.0), 0.38, 0.62))


def _hide(p, at: Place) -> None:
    """Laced leather, with a cap over the toes."""
    p.shade(p.remap(p.noise(18.0, detail=5.0), 0.72, 1.22))
    middle = at.at(0.106, 0, 0)[0]
    across = p.math("ABSOLUTE", p.math("SUBTRACT", p.axis("x"), middle))
    front = p.step(p.axis("y"), at.at(0, 0.055, 0)[1], at.at(0, 0.070, 0)[1])
    tongue = p.both(p.both(p.band(across, -1.0, 0.017, 0.002), front), p.remap(p.axis("y"), 1, 0, src=(at.at(0, 0.160, 0)[1], at.at(0, 0.172, 0)[1])))
    lace = p.both(tongue, p.step(p.wave(p.math("ADD", p.axis("y"), p.math("MULTIPLY", p.axis("z"), -1.0)), 1 / 0.019), 0.62, 0.80))
    p.shade(0.45, tongue)
    p.tint((0.30, 0.24, 0.16), lace, 0.85)
    cap = p.band(p.axis("y"), at.at(0, 0.196, 0)[1], at.at(0, 0.200, 0)[1], 0.0012)
    p.shade(0.45, cap)
    scuff, mud = _scuffs(p, at), _mud(p)
    p.tint((0.34, 0.25, 0.16), scuff, 0.45)
    p.tint((0.075, 0.052, 0.034), mud, 0.55)
    p.roughness(p.remap(p.noise(26.0, detail=3.0), 0.38, 0.58))
    p.roughness(0.85, mud)
    p.bump(p.math("SUBTRACT", 1.0, cap), 0.5, 0.0015)
    p.bump(lace, 0.8, 0.0022)


def _sole(p, at: Place) -> None:
    p.tint((0.095, 0.070, 0.048), p.step(p.noise(40.0, detail=4.0), 0.45, 0.65), 0.7)


def _sock(p, at: Place) -> None:
    ribs = p.wave(p.along("around"), 26.0)
    p.shade(p.remap(ribs, 0.62, 1.16))
    p.bump(ribs, 0.6, 0.0022)


def _weave(p, much: float = 1.0) -> None:
    """Folds that hang, and a thread too fine to count."""
    p.shade(p.remap(p.noise(9.0, stretch=(1.0, 1.0, 0.45), detail=4.0), 0.84, 1.14))
    p.bump(p.noise(13.0, stretch=(1.0, 1.0, 0.40), detail=2.0), 0.42 * much, 0.0100)
    p.bump(p.noise(420.0, detail=1.0), 0.18, 0.0008)


def _buttons(p, at: Place, heights, x: float = 0.0, *, size: float = 0.0085, colour=(0.62, 0.56, 0.46)) -> None:
    k = at.spec.height
    front = p.step(p.axis("y"), 0.0, 0.02)
    for z in heights:
        cx, _, cz = at.at(x, 0.15, z)
        spot = p.both(front, p.spot((abs(cx), 0.0, cz), (size * k, FAR, size * k), core=0.82))
        ring = p.both(front, p.spot((abs(cx), 0.0, cz), (1.35 * size * k, FAR, 1.35 * size * k), core=0.70))
        p.shade(0.45, ring)
        p.tint(colour, spot)
        p.shade(0.35, p.both(front, p.spot((abs(cx), 0.0, cz), (0.30 * size * k, FAR, 0.30 * size * k), core=0.4)))
        p.roughness(0.35, spot)
        p.bump(spot, 0.8, 0.0030)


def _line(p, at: Place, x: float, *, below: float = 9.0, wide: float = 0.0016, mirror: bool = True):
    """A seam down the front at ``x``, up to the height ``below``."""
    k = at.spec.height
    seam = p.both(p.band(p.axis("x", mirror=mirror), x - wide * k, x + wide * k, 0.0008), p.step(p.axis("y"), 0.0, 0.02))
    return p.both(seam, p.remap(p.axis("z"), 1, 0, src=(at.at(0, 0, below)[2] - 0.002, at.at(0, 0, below)[2] + 0.002))) if below < 5 else seam


def _box(p, at: Place, x0: float, x1: float, z0: float, z1: float, edge: float = 0.0016):
    """The stitched outline of a pocket on the front."""
    (a, _, lo), (b, _, hi) = at.at(x0, 0.15, z0), at.at(x1, 0.15, z1)
    x, z, front = p.axis("x"), p.axis("z"), p.step(p.axis("y"), 0.0, 0.02)
    big = p.both(p.band(x, a, b, 0.001), p.band(z, lo, hi, 0.001))
    small = p.both(p.band(x, a + 2 * edge, b - 2 * edge, 0.001), p.band(z, lo + 2 * edge, hi - 2 * edge, 0.001))
    return p.both(front, p.math("SUBTRACT", big, small))


def _shirt(p, at: Place) -> None:
    _weave(p)
    p.shade(0.62, _line(p, at, 0.016))
    pocket = _box(p, at, 0.052, 0.108, 1.085, 1.150)
    p.shade(0.62, pocket)
    _buttons(p, at, (0.93, 1.00, 1.07, 1.14, 1.21, 1.275), size=0.0062)


def _shirt_sleeve(p, at: Place) -> None:
    _weave(p)
    if at.wears.top == "shirt":
        p.shade(0.60, p.band(p.along("station"), 0.862, 0.868, 0.002))          # the cuff


STRIPE = 0.036                   # metres of the plan from one stripe to the next
SLEEVE = 0.63                    # and of a sleeve, from armhole to lining
CREAM = (0.70, 0.64, 0.52)


def stripes(region: str, z: float, station: float) -> float:
    """For a page, which has no paint: which stripe a point of the plan is in, in twentieths, so that both draw the same ones.
    Counting starts at the hem or the shoulder, and past the sixteenth there are none."""
    return (6 + (z - 0.865) / STRIPE if region == "breton" else station * SLEEVE / STRIPE) / 20


def _breton(p, at: Place) -> None:
    k = at.spec.height
    top, z = at.at(0, 0, 1.225)[2], p.axis("z")
    stripes = p.step(p.wave(p.math("SUBTRACT", z, at.at(0, 0, 0.865)[2]), 1 / (STRIPE * k)), 0.56, 0.68)
    p.tint(at.spec.sweater, p.both(stripes, p.remap(z, 1, 0, src=(top, top + 0.004))))
    _jersey(p, at)


def _breton_sleeve(p, at: Place) -> None:
    station = p.along("station")
    p.tint(at.spec.sweater, p.both(p.step(p.wave(station, SLEEVE / STRIPE), 0.56, 0.68), p.band(station, 0.10, 0.90, 0.002)))
    _jersey(p, at)


def _jersey(p, at: Place) -> None:
    fine = p.wave(p.along("around"), 90.0)
    p.shade(p.remap(fine, 0.88, 1.08))
    _weave(p, 0.8)


def _tweeds(p, at: Place) -> None:
    """A waistcoat: herringbone, five buttons, two pockets nobody has ever put a hand in."""
    bone = p.wave(p.math("ADD", p.math("MULTIPLY", p.axis("z"), 1 / 0.016), p.math("MULTIPLY", p.zigzag(p.along("around"), 34.0), 0.8)), 1.0)
    p.shade(p.remap(bone, 0.72, 1.20))
    p.shade(p.remap(p.noise(300.0, detail=2.0), 0.76, 1.24))
    p.bump(p.noise(13.0, stretch=(1.0, 1.0, 0.40), detail=2.0), 0.35, 0.0100)
    p.shade(0.40, _line(p, at, 0.0, below=1.155))
    p.shade(0.45, _box(p, at, 0.075, 0.130, 0.930, 0.946))
    _buttons(p, at, (0.87, 0.935, 1.0, 1.065, 1.13), size=0.0072, colour=(0.10, 0.065, 0.035))


def _melton(p, at: Place) -> None:
    """The thick cloth of a pea jacket."""
    p.shade(p.remap(p.noise(12.0, detail=5.0), 0.80, 1.18))
    p.shade(p.remap(p.noise(260.0, detail=2.0), 0.84, 1.16))
    p.bump(p.noise(11.0, stretch=(1.0, 1.0, 0.45), detail=2.0), 0.45, 0.0110)


def _jacket(p, at: Place) -> None:
    _melton(p, at)
    p.shade(0.40, _line(p, at, -0.072 * at.spec.height, below=1.12, wide=0.0020, mirror=False))         # buttoned right over left
    p.shade(0.45, _box(p, at, 0.080, 0.150, 0.838, 0.862, 0.0020))
    _buttons(p, at, (0.86, 0.94, 1.02, 1.10), 0.052, size=0.0112, colour=(0.45, 0.33, 0.12))


def _jacket_sleeve(p, at: Place) -> None:
    _melton(p, at)
    p.shade(0.45, p.band(p.along("station"), 0.838, 0.844, 0.002))


def _oils(p, at: Place) -> None:
    """Cotton and linseed: it shines where it is stretched and cracks where it folds."""
    p.shade(p.remap(p.noise(10.0, stretch=(1.0, 1.0, 0.5), detail=5.0), 0.72, 1.16))
    p.shade(0.72, p.step(p.noise(60.0, stretch=(1.0, 1.0, 2.0), detail=6.0), 0.66, 0.74))
    p.roughness(p.remap(p.noise(18.0, detail=3.0), 0.24, 0.48))
    p.bump(p.noise(11.0, stretch=(1.0, 1.0, 0.40), detail=2.0), 0.55, 0.0120)


def _oilcoat(p, at: Place) -> None:
    _oils(p, at)
    k = at.spec.height
    p.shade(0.42, p.either(_line(p, at, 0.030 * k, mirror=False), _line(p, at, -0.030 * k, mirror=False, wide=0.0008)))
    p.shade(0.45, _box(p, at, 0.085, 0.165, 0.700, 0.800, 0.0020))
    p.shade(0.55, _box(p, at, 0.080, 0.170, 0.775, 0.805, 0.0020))
    _buttons(p, at, (0.64, 0.76, 0.88, 1.00, 1.12, 1.24), size=0.0095, colour=(0.055, 0.045, 0.035))


def _twill(p, at: Place) -> None:
    p.shade(p.remap(p.noise(14.0, detail=5.0), 0.74, 1.24))
    p.shade(p.remap(p.noise(240.0, stretch=(1.0, 1.0, 0.25), detail=2.0), 0.76, 1.24))
    p.bump(p.noise(15.0, stretch=(1.0, 1.0, 1.6), detail=2.0), 0.42, 0.0090)


def _denim(p, at: Place) -> None:
    _twill(p, at)
    p.shade(0.50, _box(p, at, 0.0001, 0.052, 1.030, 1.100))
    p.shade(0.50, _line(p, at, 0.0, below=0.90))
    _buttons(p, at, (1.137,), 0.079, size=0.0090, colour=(0.50, 0.33, 0.10))


def _denim_leg(p, at: Place) -> None:
    _twill(p, at)
    knee = at.at(0.10, 0.09, KNEE_Z + 0.01)
    p.tint(tuple(min(1.0, 1.9 * c + 0.03) for c in at.spec.trousers), p.both(p.spot(knee, (0.070, 0.06, 0.085)), p.step(p.noise(70.0, detail=4.0), 0.30, 0.65)), 0.55)
    p.shade(0.50, p.band(p.along("around"), 0.248, 0.262, 0.004))


def _pinafore(p, at: Place) -> None:
    _weave(p, 1.2)
    k = at.spec.height
    z = p.axis("z")
    p.shade(0.55, p.band(z, at.at(0, 0, 0.905)[2], at.at(0, 0, 0.909)[2], 0.001 * k))          # the waist
    p.shade(0.70, p.band(z, at.at(0, 0, 0.500)[2], at.at(0, 0, 0.503)[2], 0.001 * k))          # the hem
    p.shade(0.55, _box(p, at, 0.075, 0.150, 0.735, 0.825))


def _skirt(p, at: Place) -> None:
    p.shade(p.remap(p.wave(p.along("around"), 12.0), 0.72, 1.12))
    p.shade(p.remap(p.noise(280.0, detail=2.0), 0.80, 1.20))
    z = p.axis("z")
    p.shade(0.62, p.band(z, at.at(0, 0, 0.500)[2], at.at(0, 0, 0.504)[2], 0.001))
    p.bump(p.noise(11.0, stretch=(1.0, 1.0, 0.35), detail=2.0), 0.40, 0.0100)


def _apron(p, at: Place) -> None:
    _weave(p)
    p.shade(0.62, _box(p, at, 0.0001, 0.085, 0.760, 0.850))
    p.tint((0.16, 0.10, 0.06), p.both(p.spot(at.at(0.06, 0.17, 0.72), (0.12, 0.2, 0.14)), p.step(p.noise(24.0, detail=5.0), 0.50, 0.68)), 0.45)          # what the apron was for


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
    # on the body: tops,
    "knit": Stuff("cloth", lambda s: s.sweater, 0.88, _knit(60, 1.0, (-1.0, 0.16), (0.52, 0.80), ((0.495, 0.515), (0.805, 0.825)))),
    "sleeve": Stuff("cloth", lambda s: s.sweater, 0.88, _knit(20, 0.75, (0.802, 2.0), (0.154, 0.327), ((0.120, 0.144), (0.336, 0.360)))),
    "collar": Stuff("cloth", lambda s: s.sweater, 0.88, _knit(40, 0.2)),
    "breton": Stuff("stripes", lambda s: CREAM, 0.88, _breton),
    "breton_sleeve": Stuff("stripes", lambda s: CREAM, 0.88, _breton_sleeve),
    "breton_neck": Stuff("cloth", lambda s: CREAM, 0.88, _jersey),
    "shirt": Stuff("cloth", lambda s: s.sweater, 0.82, _shirt),
    "shirt_sleeve": Stuff("cloth", lambda s: s.sweater, 0.82, _shirt_sleeve),
    "shirt_neck": Stuff("cloth", lambda s: s.sweater, 0.82, _cloth),
    "tee": Stuff("cloth", lambda s: s.sweater, 0.88, _jersey),
    # what goes over them,
    "waistcoat": Stuff("cloth", lambda s: s.coat, 0.90, _tweeds),
    "jacket": Stuff("cloth", lambda s: s.coat, 0.92, _jacket),
    "jacket_sleeve": Stuff("cloth", lambda s: s.coat, 0.92, _jacket_sleeve),
    "lapel": Stuff("cloth", lambda s: _dark(s.coat, 0.86), 0.92, _melton),
    "oilcoat": Stuff("rubber", lambda s: s.coat, 0.36, _oilcoat),
    "oilcoat_sleeve": Stuff("rubber", lambda s: s.coat, 0.36, _oils),
    "oilcoat_neck": Stuff("rubber", lambda s: s.coat, 0.36, _oils),
    "pinafore": Stuff("cloth", lambda s: s.coat, 0.86, _pinafore),
    "apron": Stuff("cloth", lambda s: s.coat, 0.86, _apron),
    # legs,
    "canvas": Stuff("cloth", lambda s: s.trousers, 0.90, _canvas(False)),
    "leg": Stuff("cloth", lambda s: s.trousers, 0.90, _canvas(True)),
    "denim": Stuff("cloth", lambda s: s.trousers, 0.90, _denim),
    "denim_leg": Stuff("cloth", lambda s: s.trousers, 0.90, _denim_leg),
    "shorts": Stuff("cloth", lambda s: s.trousers, 0.90, _twill),
    "skirt": Stuff("cloth", lambda s: s.trousers, 0.90, _skirt),
    # and feet.
    "rubber": Stuff("rubber", lambda s: s.boots, 0.36, _rubber),
    "hide": Stuff("rubber", lambda s: s.boots, 0.50, _hide),
    "shoe": Stuff("rubber", lambda s: s.boots, 0.44, _hide),
    "sole": Stuff("rubber", lambda s: (0.030, 0.026, 0.023), 0.85, _sole),
    "sock": Stuff("cloth", lambda s: (0.40, 0.37, 0.31), 0.92, _sock),
}
