"""Queen Anne's Revenge - Blackbeard's ship, full size, with everything that moved made to move.

She was La Concorde of Nantes: a privateer frigate by 1710, then a slaver on three voyages
with captive Africans packed between the decks modelled here, then for six months of
1717-18 a pirate. No plan of her survives. What is measured and what is judged is kept apart
in :class:`QarSpec`, a line each, and docs/queen-annes-revenge.md says where each number is from.

Axes: +Y ahead, +X to starboard, Z up, the origin on the waterline amidships.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from modelgen.asset import AssetSpec
from modelgen.bake import make_atlas_material
from modelgen.form import Form, _unit
from modelgen.moving import Assembly, Joint, Line
from modelgen.shipyard import PIED, fittings, guns, rig
from modelgen.shipyard.hull import Hole, Hull, Port, Strake
from modelgen.shipyard.lines import Lines, smooth
from modelgen.shipyard.rig import Mast
from modelgen.shipyard.sheet import SHIP, paint_ship
from modelgen.timber import Wright
from modelgen.trim import SHEET_LAYOUT, write_sheet


@dataclass(frozen=True)
class QarSpec:
    """Her measurements, in metres."""

    # Morineau's formula for 300 tons gives 90.4 x 25.5 pieds and a keel of 76.4 (Moore 2001);
    # the near-identical Jules Cesar (Nantes, 1706) had 24 pieds of beam.
    length: float = 90 * PIED
    beam: float = 25 * PIED
    keel: float = 76 * PIED
    draught: float = 3.05                 # to the rabbet: judged, to float her lower deck clear of the water
    keel_depth: float = 0.35
    headroom: float = 5.5 * PIED          # "la chambre du chateau a 5 pieds et demi"
    frames: float = 0.5588                # room and space, measured on the wreck
    # Ports as the Jules Cesar had them: 20 on the upper deck, 8 between decks from the mainmast aft.
    upper_ports: tuple[float, ...] = (-12.35, -10.0, -7.65, -5.30, -2.75, -0.40, 1.95, 4.30, 6.65, 9.00)
    lower_ports: tuple[float, ...] = (-11.15, -8.80, -6.45, -4.00)
    # Masts: R. C. Anderson for where, the Vade Mecum (1707) for how long.
    main_y: float = -1.55
    fore_y: float = 10.35
    mizzen_y: float = -9.45
    quarterdeck: float = -3.35            # where it breaks to the waist
    forecastle: float = 8.05

    @property
    def main_mast(self) -> float:
        return 3 * self.beam              # "main masts of small ships are to be 3 times as long as the ship is in breadth"

    @property
    def main_yard(self) -> float:
        return self.main_mast * (2 / 3 + 1 / 12)

    @cached_property
    def hull(self) -> Hull:
        return _hull(self)

    @cached_property
    def masts(self) -> dict[str, Mast]:
        main = self.main_mast
        return {
            "Fore": Mast("fore", self.fore_y, -2.15, (main * 0.89, main * 0.89 * 0.6, main * 0.89 * 0.3), main * 0.89 / 72),
            "Main": Mast("main", self.main_y, -2.45, (main, main * 0.6, main * 0.3), main / 72, rake=1.2),
            "Mizzen": Mast("mizzen", self.mizzen_y, 0.55, (main * 0.66, main * 0.33), main * 0.66 / 68, rake=2.6),
        }

    @property
    def bowsprit(self) -> tuple[np.ndarray, np.ndarray]:
        """Heel and tip. It steeves 32 degrees and is six tenths of the mainmast."""
        heel, steeve = np.array([0.0, 11.25, 2.86]), math.radians(32)
        return heel, heel + 0.6 * self.main_mast * np.array([0, math.cos(steeve), math.sin(steeve)])


STATIONS = (-1.0, -0.92, -0.80, -0.60, -0.35, -0.10, 0.15, 0.40, 0.60, 0.75, 0.87, 0.95, 1.0)
OFFSETS = (            # height, then half-breadths in shares of the half-beam, stern to stem
    (-3.05, (.045, .045, .045, .045, .050, .050, .050, .050, .045, .045, .045, .045, .042)),
    (-2.60, (.045, .045, .070, .220, .460, .600, .620, .520, .320, .170, .080, .050, .042)),
    (-2.00, (.048, .060, .130, .420, .700, .820, .840, .760, .540, .310, .150, .070, .042)),
    (-1.20, (.060, .120, .300, .650, .870, .950, .960, .910, .730, .470, .250, .105, .042)),
    (-0.40, (.170, .290, .530, .800, .940, .990, .995, .960, .830, .605, .355, .155, .042)),
    (0.50, (.440, .550, .715, .880, .970, 1.00, 1.00, .985, .895, .700, .440, .205, .042)),
    (1.30, (.625, .700, .800, .910, .975, 1.00, 1.00, .990, .920, .750, .500, .245, .042)),
    (2.50, (.665, .715, .785, .875, .935, .960, .960, .955, .905, .770, .545, .285, .042)),
    (3.70, (.625, .670, .730, .810, .870, .895, .900, .905, .880, .780, .575, .315, .042)),
    (5.20, (.565, .605, .660, .735, .790, .820, .830, .850, .855, .780, .600, .345, .050)),
    (7.20, (.500, .540, .600, .670, .730, .760, .770, .800, .820, .760, .600, .360, .060)),
)

LEVELS = {             # height amidships, and how much of the sheer the line takes up
    "keel": (-3.05, 0.0), "floor": (-2.70, 0.0), "turn": (-2.25, 0.0), "bilge": (-1.70, 0.0), "quick": (-1.00, 0.0), "tide": (-0.40, 0.08),
    "water": (0.12, 0.25), "lower": (0.45, 1.0), "wale": (0.62, 1.1), "lower_sill": (0.95, 1.0), "lower_head": (1.45, 1.0),
    "wale2": (1.78, 1.15), "wale2_top": (2.04, 1.15), "upper": (2.50, 1.0), "upper_sill": (2.98, 1.0), "upper_head": (3.50, 1.0),
    "waist": (3.74, 1.1), "sheer": (4.16, 1.15), "quarter": (4.54, 1.0), "castle": (5.00, 1.15), "drift": (5.42, 1.3), "poop": (6.00, 1.6),
}

STRAKES = {
    "keel": Strake("bottom", 2, 3), "floor": Strake("bottom", 2, 3), "tide": Strake("bottom", 2, 3), "turn": Strake("bottom", 3, 3), "bilge": Strake("bottom", 3, 3), "quick": Strake("bottom", 2, 3),
    "water": Strake("oak", 1, 4), "lower": Strake("black", 1, 1, 0.06), "wale": Strake("oak", 1, 4), "lower_sill": Strake("oak", 2, 4), "lower_head": Strake("oak", 1, 4),
    "wale2": Strake("black", 1, 1, 0.05), "wale2_top": Strake("oak", 2, 4), "upper": Strake("oak", 2, 4), "upper_sill": Strake("oak", 2, 4), "upper_head": Strake("oak", 1, 4),
    "waist": Strake("frieze", 1, 1), "sheer": Strake("oak", 1, 4), "quarter": Strake("oak", 2, 4), "castle": Strake("frieze", 1, 1), "drift": Strake("oak", 2, 4),
}


def _hull(spec: QarSpec) -> Hull:
    half = spec.length / 2
    heel = -half + 1.30                                # the sternpost rakes aft from here
    fore = heel + spec.keel                            # and the stem sweeps up from here
    lines = Lines(
        [s * half for s in STATIONS], [z for z, _ in OFFSETS], [row for _, row in OFFSETS], spec.beam / 2,
        stem=((-3.05, fore), (-2.6, fore + 0.95), (-2.0, fore + 1.72), (-1.2, fore + 2.38), (0.0, fore + 2.90), (1.3, half - 0.12), (2.5, half), (4.2, half + 0.10), (7.2, half + 0.20)),
        post=((-3.05, heel), (2.25, -half), (2.50, -half - 0.12), (2.85, -half - 0.46), (3.25, -half - 0.78), (3.7, -half - 0.92), (5.2, -half - 1.32), (7.2, -half - 1.90)),
        grip=11.5)
    ports = [Port(f"{deck}{n + 1}_{'S' if side > 0 else 'P'}", s, 0.56, f"{line}_sill", f"{line}_head", side)
             for deck, line, places in (("Upper", "upper", spec.upper_ports), ("Lower", "lower", spec.lower_ports))
             for n, s in enumerate(sorted(places, reverse=True)) for side in (1, -1)]
    return Hull(lines, LEVELS, sheer=(0.62, 0.36), ports=ports,
                tops=((-half, -9.9, "poop"), (-9.9, spec.quarterdeck, "drift"), (spec.quarterdeck, spec.forecastle, "waist"), (spec.forecastle, half, "castle")))


# --- the shell: everything that never moves --------------------------------------------------------

HATCHES = {
    "fore": Hole("fore_hatch", -0.55, 0.55, 6.15, 7.25),
    "main": Hole("main_hatch", -0.95, 0.95, 1.0, 3.2),
    "after": Hole("after_ladder", -1.22, -0.40, -6.3, -4.6),
}
CHASE_X = 1.20                         # the two ports either side of the sternpost
CABIN = -11.05                         # the bulkhead of the great cabin
DOOR = (0.72, 1.62)                    # width and height


def shell(spec: QarSpec) -> Form:
    hull, form = spec.hull, Form("Hull")
    w = Wright(form, SHIP)
    fore, aft = hull.lines.fore, hull.lines.aft
    hull.planking(w, STRAKES)
    above = dict.fromkeys(("upper", "upper_sill", "upper_head", "waist", "sheer", "quarter", "castle", "drift"), "red")
    hull.ceiling(w, "topside", above, aft + 0.45, fore - 0.9)
    hull.ceiling(w, "between", dict.fromkeys(("lower", "wale", "lower_sill", "lower_head", "wale2", "wale2_top"), "oak"), aft + 0.45, fore - 0.9,
                 stern={"lower_sill": [(side * CHASE_X - 0.26, side * CHASE_X + 0.26) for side in (-1, 1)]})
    hull.ceiling(w, "hold", dict.fromkeys(("floor", "turn", "bilge", "quick", "tide", "water"), "oak"), aft + 2.6, fore - 2.4)
    hull.frame_ports(w, "red")
    clear = [(y - 0.36, y + 0.36) for y in (spec.main_y, spec.fore_y, spec.mizzen_y)]
    hull.deck(w, "lower_deck", "lower", aft + 0.45, fore - 0.9, holes=[HATCHES["main"], HATCHES["fore"]], clear=clear)
    hull.deck(w, "upper_deck", "upper", aft + 0.45, fore - 0.9, holes=list(HATCHES.values()), clear=clear)
    hull.deck(w, "quarterdeck", "quarter", aft + 0.45, spec.quarterdeck, clear=clear)
    hull.deck(w, "castle_deck", "quarter", spec.forecastle, fore - 0.9, clear=clear)
    hull.deck(w, "hold_floor", "turn", aft + 4.2, fore - 4.0, band="oak", under=None, beams=0, clear=clear)
    for name, a, b in (("poop_rail", aft, -9.9), ("quarter_rail", -9.9, spec.quarterdeck), ("waist_rail", spec.quarterdeck, spec.forecastle), ("castle_rail", spec.forecastle, fore - 0.12)):
        hull.rail(w, name, "black", a, b)
    for level, a, b in (("upper", aft, fore - 0.1), ("waist", aft, spec.quarterdeck), ("waist", spec.forecastle, fore - 0.1), ("castle", aft, spec.quarterdeck), ("drift", aft, -9.9)):
        hull.moulding(w, f"moulding_{level}", "gilt" if level == "castle" else "black", level, a, b)
    _ends(spec, w)
    _stern(spec, w)
    _head(spec, w)
    _inside(spec, w)
    _channels(spec, w)
    return form


def _ends(spec: QarSpec, w: Wright) -> None:
    """Keel, sternpost and stem, the lead marks on the post, and the channels' ironwork."""
    lines, half = spec.hull.lines, spec.length / 2
    heel, fore = lines.y(lines.aft, -3.05), lines.y(lines.fore, -3.05)
    low = -3.05 - spec.keel_depth / 2 + 0.02
    w.bar("keel", "bottom", [(0, heel - 0.42, low), (0, fore + 0.35, low)], 0.32, spec.keel_depth)
    post = [(0, lines.y(lines.aft, z) - 0.16, z) for z in (-3.10, -1.0, 1.0, 2.35)]
    w.bar("sternpost", "bottom", post, 0.32, 0.40, up=(0, -1, 0))
    stem = [(0, lines.y(lines.fore, z) + 0.13, z) for z in (-3.05, -2.7, -2.3, -1.8, -1.2, -0.4, 0.6, 1.8, 3.2, 4.72)]
    w.bar("stem", "black", stem, 0.34, 0.46, up=(0, 1, 0))
    foot = -3.05 - spec.keel_depth + 3.5 * PIED                 # the VI stands six French feet above the keel
    y = lambda z: lines.y(lines.aft, z)                           # noqa: E731
    a, b = foot, foot + 5 * PIED
    for x, turn in ((0.166, False), (-0.166, True)):
        p = [(x, y(a) - 0.34, a), (x, y(a) - 0.02, a), (x, y(b) - 0.02, b), (x, y(b) - 0.34, b)]
        w.picture("marks", "marks", [p[1], p[0], p[3], p[2]] if turn else p)


def _stern(spec: QarSpec, w: Wright) -> None:
    """A square stern: flat planking from the post to the taffrail, two chase ports in the
    gunroom, and the lights of the great cabin."""
    hull, aft = spec.hull, spec.hull.lines.aft
    order = [k for k in hull.levels if k in STRAKES or k == "poop"]
    xs = np.array([-9.0, -1.9, -CHASE_X - 0.26, -CHASE_X + 0.26, -0.45, 0.45, CHASE_X - 0.26, CHASE_X + 0.26, 1.9, 9.0])
    for low, high in zip(order, order[1:]):
        rows = []
        for level in (low, high):
            edge = hull.on(aft, hull.z(level, aft))
            rows.append([(x, edge[1], edge[2]) for x in np.clip(xs, -edge[0], edge[0])])
        on = STRAKES[low]
        band = lambda _i, j, low=low, on=on: None if low == "lower_sill" and j in (2, 6) else ("oak" if on.band == "frieze" else on.band)      # noqa: E731
        w.skin("transom", rows, band, np.array([p[0] for p in rows[1]]), [(0.0, w.sheet[on.band].height * min(on.planks / on.of, 1))])
        if on.proud:
            edge = hull.on(aft, (hull.z(low, aft) + hull.z(high, aft)) / 2)
            if low != "lower":
                w.bar("transom_wale", "black", [(-edge[0], edge[1] - 0.03, edge[2]), (edge[0], edge[1] - 0.03, edge[2])], 0.08, hull.z(high, aft) - hull.z(low, aft))
    for side in (1, -1):
        out, back = _chase_corners(spec, side)
        for i in range(4):
            j = (i + 1) % 4
            w.face(f"Chase_{'S' if side > 0 else 'P'}_frame", "red", [out[i], out[j], back[j], back[i]])
        w.form.inward.add(f"Chase_{'S' if side > 0 else 'P'}_frame")

    def at(x, z, off=0.0, s=aft):
        edge = hull.on(s, z) if s == aft else np.array([0, hull.lines.y(s, z), z])
        return np.array([x, edge[1] - off, z])

    sill, head, wide = hull.z("upper", aft) + 0.62, hull.z("upper", aft) + 1.52, 0.66
    for x in (-1.72, -0.86, 0.0, 0.86, 1.72):
        w.picture("light", "window", [at(x + s * wide / 2, z, 0.035) for s, z in ((-1, sill), (1, sill), (1, head), (-1, head))])
        w.picture("light_within", "window", [(x + s * wide / 2, hull.within(aft + 0.45, z)[1] + 0.012, z) for s, z in ((1, sill), (-1, sill), (-1, head), (1, head))])
    for x in (-2.15, -1.29, -0.43, 0.43, 1.29, 2.15):
        w.bar("pilaster", "gilt", [at(x, sill - 0.10, 0.06), at(x, head + 0.10, 0.06)], 0.13, 0.11, up=(0, -1, 0))
    for z, band, deep, high in ((sill - 0.14, "black", 0.20, 0.12), (head + 0.14, "black", 0.22, 0.14), (hull.z("castle", aft), "gilt", 0.12, 0.09), (hull.z("poop", aft) + 0.02, "black", 0.26, 0.12)):
        edge = hull.on(aft, z)[0] + 0.05
        w.bar("stern_moulding", band, [at(-edge, z, deep / 2 - 0.03), at(edge, z, deep / 2 - 0.03)], deep, high)
    for z in (sill - 0.32, head + 0.36):                                             # gold on blue, under the lights and over
        edge = hull.on(aft, z)[0] - 0.02
        w.face("stern_frieze", "frieze", [at(-edge, z - 0.10, 0.03), at(edge, z - 0.10, 0.03), at(edge, z + 0.10, 0.03), at(-edge, z + 0.10, 0.03)])
    top = hull.z("poop", aft) + 0.08
    edge = hull.on(aft, top)[0]
    crest = [(-edge, 0.0), (edge, 0.0), (edge * 0.98, 0.16), (edge * 0.80, 0.24), (edge * 0.62, 0.22), (edge * 0.50, 0.40), (edge * 0.34, 0.62), (edge * 0.15, 0.76), (0.0, 0.80)]
    crest += [(-x, y) for x, y in crest[2:8][::-1]]
    w.plate("taffrail", "black", crest, 0.10, at=at(0, top, 0.02), u=(1, 0, 0), v=(0, 0, 1))
    curve = [at(x, top + y, 0.02) for x, y in smooth(np.arange(13), np.array(crest[2:]), np.linspace(0, 12, 40))]
    w.bar("taffrail_gilt", "gilt", curve, 0.15, 0.06)
    # Her carved work is not known. A sun is nobody's portrait.
    lamp = _lantern(spec)
    w.bar("lantern_arm", "iron", [at(0, top + 0.30, 0.06), lamp - (0, 0.05, 0.28), lamp - (0, 0, 0.0)], 0.05, 0.05, up=(1, 0, 0))
    w.turn("sun", "gilt", [(0.21, 0.0), (0.19, 0.05), (0.10, 0.09), (0.0, 0.10)], sides=14, at=at(0, top + 0.37, 0.07), axis=(0, -1, 0))
    for k in range(14):
        a = k * math.tau / 14
        d = np.array([math.cos(a), 0, math.sin(a)])
        w.plate("sun_ray", "gilt", [(-0.030, 0.0), (0.030, 0.0), (0.0, 0.12 if k % 2 else 0.17)], 0.03, at=at(0, top + 0.37, 0.08) + d * 0.21, u=np.cross(d, (0, 1, 0)), v=d)
    for side in (1, -1):                                                                  # a badge on each quarter
        s = aft + 0.95
        zs = [hull.z("upper", s) + 0.45, hull.z("upper", s) + 0.62, hull.z("upper", s) + 1.50, hull.z("upper", s) + 1.68]
        for name, z, high, out, long in (("foot", zs[0], 0.18, 0.26, 1.10), ("cap", zs[3], 0.16, 0.30, 1.14)):
            p = hull.on(s, z, side)
            w.box(f"badge_{name}", "black", p + (side * out / 2 - side * 0.05, 0, 0), (out, long, high))
        a, b = hull.on(s - 0.42, zs[1], side, 0.10), hull.on(s + 0.42, zs[1], side, 0.10)
        c, d = hull.on(s + 0.42, zs[2], side, 0.10), hull.on(s - 0.42, zs[2], side, 0.10)
        w.picture("badge_light", "window", [a, b, c, d] if side > 0 else [b, a, d, c])
        for p, q in ((a, d), (b, c)):
            w.bar("badge_pilaster", "gilt", [p, q], 0.12, 0.14, up=(side, 0, 0))
        w.plate("badge_drop", "gilt", [(-0.42, 0), (0.42, 0), (0.24, -0.26), (0.0, -0.52), (-0.24, -0.26)], 0.10, at=hull.on(s, zs[0] - 0.08, side, 0.05), u=(0, side, 0), v=(0, 0, 1))


def _lantern(spec: QarSpec) -> np.ndarray:
    aft = spec.hull.lines.aft
    top = spec.hull.on(aft, spec.hull.z("poop", aft))
    return np.array([0.0, top[1] - 0.75, top[2] + 0.72])


def _chase_corners(spec: QarSpec, side: int) -> tuple[list, list]:
    """A stern port's corners, outside and in, anticlockwise from outside."""
    hull, aft = spec.hull, spec.hull.lines.aft
    zs = [hull.z("lower_sill", aft), hull.z("lower_head", aft)]
    x0, x1 = side * CHASE_X - 0.26, side * CHASE_X + 0.26
    spots = [(x0, zs[0]), (x1, zs[0]), (x1, zs[1]), (x0, zs[1])]
    return [np.array([x, hull.on(aft, z)[1], z]) for x, z in spots], [np.array([x, hull.lines.y(aft + 0.45, z), z]) for x, z in spots]


def _head(spec: QarSpec, w: Wright) -> None:
    """The knee of the head, its rails, and what was in it for the crew."""
    lines, half = spec.hull.lines, spec.length / 2
    stem = lambda z: lines.y(lines.fore, z) + 0.22                                      # noqa: E731
    knee = [(stem(-1.7), -1.7), (half + 0.02, -0.9), (half + 0.62, 0.35), (half + 1.12, 1.30), (half + 1.80, 2.10), (half + 2.55, 2.70), (half + 3.02, 3.18),
            (half + 3.05, 3.55), (half + 2.72, 3.56), (half + 2.10, 3.22), (half + 1.30, 2.98), (stem(2.95), 2.95), (stem(1.8), 1.8), (stem(0.6), 0.6), (stem(-0.4), -0.4), (stem(-1.1), -1.1)]
    w.plate("knee", "black", knee, 0.24, u=(0, 1, 0), v=(0, 0, 1), smooth=40)
    centre = np.array([0, half + 3.02, 3.78])
    # No figurehead is recorded, so she has a scroll and not a guess.
    turns = np.linspace(-0.9, 3.6 * math.pi, 34)
    size = 0.40 * np.exp(-0.135 * (turns + 0.9))
    w.round("scroll", "gilt", [centre + (0, r * math.sin(a + 2.7), r * math.cos(a + 2.7)) for a, r in zip(turns, size)], 0.075 * np.linspace(1.15, 0.55, 34), sides=6)
    w.turn("scroll_eye", "gilt", [(0.0, -0.13), (0.07, -0.11), (0.10, 0.0), (0.07, 0.11), (0.0, 0.13)], sides=8, at=centre, axis=(1, 0, 0))
    for side in (1, -1):
        for name, points, size_, band in (
            ("rail", [spec.hull.on(13.0, 4.55, side, 0.03), (side * 1.12, half + 0.35, 3.98), (side * 0.72, half + 1.25, 3.55), (side * 0.36, half + 2.05, 3.50), (side * 0.15, half + 2.72, 3.72)], (0.13, 0.15), "black"),
            ("cheek", [spec.hull.on(13.25, 3.05, side, 0.03), (side * 0.62, half + 0.30, 2.72), (side * 0.30, half + 1.10, 2.62), (side * 0.15, half + 2.45, 2.98)], (0.11, 0.15), "black"),
        ):
            pts = np.array(points, float)
            path = smooth(np.arange(len(pts)), pts, np.linspace(0, len(pts) - 1, 12))
            w.bar(f"head_{name}", band, path, *size_)
            w.bar(f"head_{name}_line", "gilt", path + (side * 0.055, 0, 0.02), 0.035, 0.05)
        for y, x0, z0, x1, z1 in ((half + 0.42, 0.56, 2.72, 1.08, 3.92), (half + 1.22, 0.28, 2.66, 0.72, 3.53)):
            w.bar("head_timber", "oak", [(side * x0, y, z0), (side * x1, y, z1)], 0.12, 0.10, up=(0, 1, 0))
        w.box("seat_of_ease", "oak", (side * 0.52, half + 0.72, 3.38), (0.42, 0.44, 0.42))
        w.turn("seat_hole", "black", [(0.12, 0.004), (0.0, 0.005)], sides=10, at=(side * 0.52, half + 0.72, 3.59))
    for y0, y1, x0, x1 in ((half + 0.30, half + 0.95, 0.88, 0.70), (half + 0.95, half + 1.60, 0.70, 0.46)):
        for a, b in ((0.0, 1.0), (-1.0, 0.0)):
            w.picture("head_grating", "grating", [(a * x0, y0, 3.16), (b * x0, y0, 3.16), (b * x1, y1, 3.16), (a * x1, y1, 3.16)])
            w.picture("head_grating_under", "grating", [(b * x0, y0, 3.12), (a * x0, y0, 3.12), (a * x1, y1, 3.12), (b * x1, y1, 3.12)])
    for side in (1, -1):                                                               # catheads
        w.bar("cathead", "oak", [_cathead(spec, side) * (0.45, 1, 1) - (0, 0.75, 0.42), _cathead(spec, side) + (side * 0.12, 0.08, 0.05)], 0.26, 0.28)
        w.face("cathead_face", "gilt", [_cathead(spec, side) + (side * 0.125, 0.08, 0.05) + p for p in ([(0, -0.09, -0.09), (0, 0.09, -0.09), (0, 0.09, 0.09), (0, -0.09, 0.09)][::side])])
        h = _hawse(spec, side)
        w.turn("hawse", "black", [(0.0, -0.02), (0.11, -0.02), (0.17, -0.02), (0.17, 0.05), (0.11, 0.05), (0.09, 0.0), (0.0, 0.0)], sides=10, at=h, axis=spec.hull.lines.level_normal(13.5, h[2], side))


def _cathead(spec: QarSpec, side: int) -> np.ndarray:
    return np.array([side * 3.72, 13.10, 5.42])


def _hawse(spec: QarSpec, side: int) -> np.ndarray:
    return spec.hull.on(13.5, 3.15, side)


LADDERS = {                          # foot and head: (x, station, deck)
    # Steep, and out of the way of a gun coming in: one between the cabin doors, two by the forecastle's.
    "quarter_ladder": ((0.0, -2.38, "upper"), (0.0, -3.33, "quarter")),
    "castle_ladder_s": ((1.62, 7.12, "upper"), (1.62, 8.03, "quarter")), "castle_ladder_p": ((-1.62, 7.12, "upper"), (-1.62, 8.03, "quarter")),
    "after_ladder": ((-0.81, -4.75, "lower"), (-0.81, -6.25, "upper")),
    "fore_ladder": ((0.0, 7.15, "lower"), (0.0, 6.2, "upper")), "hold_ladder": ((0.0, 3.1, "turn"), (0.0, 1.1, "lower")),
}


def _ladder_ends(spec: QarSpec, name: str) -> list[np.ndarray]:
    hull = spec.hull
    return [np.array([x, hull.lines.y(s, hull.z(deck, s)), hull.deck_z(deck, s, x)]) for x, s, deck in LADDERS[name]]


def _inside(spec: QarSpec, w: Wright) -> None:
    """Bulkheads, ladders, rails, the belfry, pumps, ballast and stores."""
    hull = spec.hull
    front = [(-1.05, -1.05 + DOOR[0], DOOR[1]), (1.05 - DOOR[0], 1.05, DOOR[1])]
    hull.bulkhead(w, "steerage", "oak", spec.quarterdeck + 0.02, "upper", "quarter", doors=front)
    hull.bulkhead(w, "castle", "oak", spec.forecastle - 0.02, "upper", "quarter", doors=front)
    hull.bulkhead(w, "cabin", "red", CABIN, "upper", "quarter", doors=[(0.95, 0.95 + DOOR[0], DOOR[1])])
    for name in LADDERS:
        fittings.ladder(w, name, *_ladder_ends(spec, name), wide=0.58 if "quarter" in name else 0.70)
    for name, s, ways in (("quarter_break", spec.quarterdeck, [0.0]), ("castle_break", spec.forecastle, [-1.62, 1.62])):
        y = hull.lines.y(s, 4.6)
        wide = hull.inside(s, hull.z("quarter", s))
        z = lambda x: hull.deck_z("quarter", s, x)                                    # noqa: E731,B023
        sign = 1 if s < 0 else -1
        w.bar(f"{name}_fascia", "black", [(x, y + sign * 0.03, z(x) - 0.12) for x in np.linspace(-wide, wide, 7)], 0.08, 0.28)
        edges = [-wide + 0.05, *(x + d for x in ways for d in (-0.42, 0.42)), wide - 0.05]
        for a, b in zip(edges[::2], edges[1::2]):                                      # rails, but where a ladder comes up
            parts = [a, 0.0, b] if a < -0.5 and b > 0.5 else [a, b]                       # over the crown of the deck
            for c, d in zip(parts, parts[1:]):
                hull.balustrade(w, name, "oak", (c, y - sign * 0.12, z(c)), (d, y - sign * 0.12, z(d)), high=0.82)
    pin = _belfry(spec)
    for side in (1, -1):
        w.bar("belfry_post", "red", [pin + (side * 0.24, 0, -1.02), pin + (side * 0.24, 0, 0.12)], 0.09, 0.11, up=(0, 1, 0))
    w.plate("belfry_roof", "black", [(-0.42, 0.10), (0.42, 0.10), (0.30, 0.22), (0.10, 0.34), (0.0, 0.42), (-0.10, 0.34), (-0.30, 0.22)], 0.34, at=pin, u=(1, 0, 0), v=(0, 0, 1))
    w.turn("belfry_ball", "gilt", [(0.0, -0.05), (0.05, 0.0), (0.0, 0.06)], sides=8, at=pin + (0, 0, 0.45), crease=180)
    for side in (1, -1):
        fittings.pump(w, "pump", _pump(spec, side))
    # The wreck lay on a heap of river stones, brought from who knows where.
    floor = lambda y, x: hull.deck_z("turn", y, x)                                    # noqa: E731
    for y in np.arange(-6.3, 6.2, 0.9):
        for x in np.arange(-1.2, 1.1, 0.6):
            w.picture("ballast", "stones", [(a, b, floor(b, a) + 0.05) for a, b in ((x + 0.6, y), (x + 0.6, y + 0.9), (x, y + 0.9), (x, y))])
    rng = np.random.default_rng(1718)
    for _ in range(110):
        y, x = rng.uniform(-6.2, 6.6), rng.normal(0, 0.62)
        if abs(x) > 1.35 or np.hypot(x, y - spec.main_y) < 0.5 or (abs(x) < 0.45 and 0.9 < y < 3.3):
            continue
        r, tall = rng.uniform(0.09, 0.24), rng.uniform(0.45, 0.7)
        lean = _unit(np.array([rng.normal(0, 0.2), rng.normal(0, 0.2), 1.0]))
        _stone(w, np.array([x, y, floor(y, x) + 0.05]), r, tall, lean, rng)
    for k, (x, y) in enumerate(((-1.75, -3.2), (-1.75, -2.4), (-1.7, -1.5), (1.75, -3.4), (1.7, -2.6), (1.75, 4.6), (-1.75, 4.7), (-1.7, 5.5))):
        fittings.cask(w, "cask", (x, y, hull.deck_z("turn", y, x)), high=0.95 if k % 3 else 0.82)
    for x, y in ((-1.6, 8.9), (1.7, 5.0), (1.05, 9.1)):
        fittings.cask(w, "deck_cask", (x, y, hull.deck_z("lower", y, x)))
    # The great cabin: a table and a chest.
    z = hull.deck_z("upper", -13.2)
    w.box("table_top", "oak", (0.0, -13.38, z + 0.76), (1.4, 0.72, 0.06))
    for x in (-0.62, 0.62):
        w.plate("table_end", "oak", [(-0.28, 0), (0.28, 0), (0.12, 0.35), (0.27, 0.73), (-0.27, 0.73), (-0.12, 0.35)], 0.07, at=(x, -13.38, z), u=(0, 1, 0), v=(0, 0, 1))
    fittings.chest(w, "chest", _chest(spec))
    s = -14.0
    w.box("locker", "red", (0, hull.lines.y(s, z), z + 0.22), (3.4, 0.5, 0.44))
    for s in np.arange(0.9, 3.4, 0.7):                                             # shot beside the main hatch
        for x in (-1.13, 1.13):
            guns.shot_pile(w, "shot", (x, s + 0.05, hull.deck_z("upper", s, x)), 0.045)


def _stone(w: Wright, at, r: float, tall: float, up, rng) -> None:
    """A river stone, half sunk among the others."""
    band, a, b = w.sheet.patches["stone"]
    side = _unit(np.cross(up, (0.3, 0.9, 0.1)))
    over, squash, spin = np.cross(up, side), rng.uniform(0.65, 1.0), rng.uniform(0, 6)
    rings = []
    for share, high in ((0.8, -0.3), (1.0, 0.12), (0.72, tall)):
        q = spin + np.arange(6) * math.tau / 6
        rings.append([w.form.point(at + r * (share * (math.cos(k) * side + squash * math.sin(k) * over) + high * up), "stone") for k in q])
    crown = w.form.point(at + up * r * tall * 1.18, "stone")
    s, t = rng.uniform(a, b - 0.25), rng.uniform(0.02, 0.32)
    uv = lambda k, h: w.uv(band, s + 0.03 * k, t + 0.07 * h)                           # noqa: E731
    for k in range(6):
        j = (k + 1) % 6
        for h in (0, 1):
            w.form.face([rings[h][k], rings[h][j], rings[h + 1][j], rings[h + 1][k]], "stone", "trim", "trim", [uv(k, h), uv(k + 1, h), uv(k + 1, h + 1), uv(k, h + 1)])
        w.form.face([rings[2][k], rings[2][j], crown], "stone", "trim", "trim", [uv(k, 2), uv(k + 1, 2), uv(k + 0.5, 3)])


def _belfry(spec: QarSpec) -> np.ndarray:
    return np.array([0.0, spec.forecastle + 0.12, spec.hull.deck_z("quarter", spec.forecastle, 0) + 1.86])


def _pump(spec: QarSpec, side: int) -> np.ndarray:
    s = spec.main_y + 0.62
    return np.array([side * 0.55, s, spec.hull.deck_z("upper", s, 0.55)])


def _chest(spec: QarSpec) -> np.ndarray:
    z = spec.hull.deck_z("upper", CABIN - 0.5, 1.35)
    return np.array([-1.35, spec.hull.lines.y(CABIN, z + 0.95) - 0.36, z])              # clear of the bulkhead, which leans as she does


# Where each shroud comes down, forward one first: between the guns, never in front of one, and
# none ahead of its mast, or the lower yard cannot be braced round.
SHROUDS = {
    "Fore": (10.15, 9.66, 8.50, 8.10, 7.60, 7.15), "Main": (-1.65, -2.20, -3.25, -3.55, -4.50, -4.85), "Mizzen": (-9.48, -10.50, -10.95, -11.40),
}
CHANNEL = {"Fore": "wale2_top", "Main": "wale2_top", "Mizzen": "waist"}


def _channels(spec: QarSpec, w: Wright) -> None:
    """The planks that hold the shrouds clear of her side."""
    hull = spec.hull
    for name, places in SHROUDS.items():
        for side in (1, -1):
            s = np.linspace(places[-1] - 0.35, places[0] + 0.35, 7)
            path = [hull.on(x, hull.z(CHANNEL[name], x), side, 0.24) for x in s]
            w.bar(f"channel_{name}", "black", path, 0.50, 0.11)


def _feet(spec: QarSpec, name: str, side: int) -> tuple[list, list]:
    """Lower deadeyes, and where their chains are bolted."""
    hull = spec.hull
    low = "wale2" if CHANNEL[name] == "wale2_top" else "upper_head"
    return ([hull.on(s, hull.z(CHANNEL[name], s) + 0.17, side, 0.45) for s in SHROUDS[name]],
            [hull.on(s, hull.z(low, s) - 0.42, side, 0.02) for s in SHROUDS[name]])


def _firing(spec: QarSpec, name: str) -> dict[int, float]:
    """Between which shrouds a gun fires, and how high its lid swings."""
    if CHANNEL[name] != "wale2_top":
        return {}
    places = SHROUDS[name]
    return {k: spec.hull.z("upper_head", s) + 0.35 for k, (a, b) in enumerate(zip(places, places[1:])) for s in spec.upper_ports if b < s < a}


# --- what moves ---------------------------------------------------------------------------------------


def lid(corners, back, out) -> Form:
    """A port's lid, shut, from the corners of the opening (sill first, anticlockwise from
    outside): planked like the side without, red within, on two strap hinges."""
    w = Wright(Form("Lid"), SHIP)
    corners, back, out = np.array(corners), np.array(back), np.asarray(out, float)
    mid = corners.mean(axis=0)
    front = [p + (mid - p) * 0.05 + out * 0.012 for p in corners]
    deep = [p + (mid - p) * 0.11 + (q - p) * 0.20 for p, q in zip(corners, back)]          # bevelled, or it could not swing in
    w.face("board", "oak", front)
    w.picture("within", "lid", [deep[1], deep[0], deep[3], deep[2]])
    for i in range(4):
        w.face("edge", "red", [front[(i + 1) % 4], front[i], deep[i], deep[(i + 1) % 4]])
    for t in (0.22, 0.78):
        low, high = front[0] + (front[1] - front[0]) * t, front[3] + (front[2] - front[3]) * t
        w.bar("hinge", "iron", [low + (high - low) * 0.12 + out * 0.008, high + out * 0.008], 0.05, 0.018, up=out)
    return w.form


def _port_corners(spec: QarSpec, port):
    """An opening in her side, sill first and anticlockwise from outside: (without, within)."""
    hull, a, b = spec.hull, port.s - port.width / 2, port.s + port.width / 2
    spots = [(a, port.sill), (b, port.sill), (b, port.head), (a, port.head)]
    out = [hull.on(s, hull.z(level, s), port.side) for s, level in spots]
    back = [hull.within(s, hull.z(level, s), port.side) for s, level in spots]
    return tuple([p[i] for i in (1, 0, 3, 2)] for p in (out, back)) if port.side < 0 else (out, back)


def _add_lid(ship: Assembly, name: str, corners, back, out, gun: str, clear: float) -> None:
    # Triced up well above level, however her side leans there: a raised gun must clear it.
    lean = _unit(np.cross(np.asarray(corners[1]) - corners[0], np.asarray(corners[3]) - corners[0]))[2]
    wide = round(122.0 - math.degrees(math.asin(lean)), 1)
    pin = (np.asarray(corners[2]) + corners[3]) / 2 + np.asarray(out) * 0.035
    axis = _unit(np.asarray(corners[3]) - corners[2])                  # turning about it lifts the sill outward
    form = lid(corners, back, out)
    lift = Joint("hinge", tuple(axis), (0, wide)).move(wide)
    form.points = [lift[:3, :3] @ (p - pin) + pin for p in form.points]
    ship.add(name, form, drawn="in place", at=tuple(pin), parent="Hull", kind="lid", prompt="Port lid", reach=1.9, waits=(gun, clear),
             joint=Joint("hinge", tuple(axis), (-wide, 0.0), {"open": 0.0, "shut": -wide}, seconds=1.2))


UPPER_GUN, LOWER_LONG, LOWER_SHORT = guns.Gun(4, 6 * 0.3048, 0.655), guns.Gun(6, 8 * 0.3048, 0.665), guns.Gun(6, 7 * 0.3048, 0.665)
OUT = 0.34                       # how far a muzzle stands out of its port


def _guns(spec: QarSpec, ship: Assembly) -> None:
    """Twenty four-pounders above, eight six-pounders below and two four-pounders astern."""
    hull = spec.hull
    made = {g: (guns.carriage(g, SHIP), guns.barrel(g, SHIP)) for g in (UPPER_GUN, LOWER_LONG, LOWER_SHORT)}

    def stand(gun, deck, s, x):
        """The deck under a carriage: under whichever truck it is highest, since planks are cambered."""
        return max(hull.deck_z(deck, s + a, x + b) for a in (-0.3, 0.3) for b in (3.6 * gun.bore, -gun.length * 3 / 7)) + 0.014

    def add(name, gun, x, y, z, turn, stroke, climb=0.0, high=6.0):
        ship.add(name, made[gun][0], at=(x, y, z), turn=turn, parent="Hull", kind="gun", prompt="Run the gun in or out", reach=1.9, solid=True,
                 joint=Joint("slide", tuple(_unit((-stroke, 0, climb))), (0.0, stroke), {"run_out": 0.0, "run_in": stroke}, seconds=1.6))
        ship.add(f"{name}Barrel", made[gun][1], at=(x, y, z + gun.trunnions), turn=turn, parent=name, kind="barrel",
                 joint=Joint("hinge", (0, -1, 0), (-4.0, high), {"level": 0.0, "raised": high, "dipped": -4.0}), points={"muzzle": (gun.before + 0.02, 0, 0), "vent": (-gun.length * 3 / 7 + 0.1, 0, 1.5 * gun.bore)})

    for port in hull.ports:
        lower = port.name.startswith("Lower")
        gun = (LOWER_LONG if port.s > -7 else LOWER_SHORT) if lower else UPPER_GUN
        deck = "lower" if lower else "upper"
        zs = [hull.z(level, port.s) for level in (port.sill, port.head)]
        mid = hull.on(port.s, sum(zs) / 2, port.side)
        x = abs(mid[0]) + OUT - gun.before
        stroke = round(min(0.90 if port.s > -12 else 0.78, x - gun.behind - 0.06), 2)              # the great cabin is narrow
        there = np.linspace(0, 1, 6)
        climb = np.array([stand(gun, deck, port.s, x - stroke * t) for t in there])
        lift = float(np.max(climb - climb[0] - (climb[-1] - climb[0]) * there))                         # over the crown of the deck
        add(f"Gun{port.name}", gun, port.side * x, mid[1], climb[0] + lift, 0.0 if port.side > 0 else 180.0, stroke, climb[-1] - climb[0], high=2.5 if lower else 6.0)      # below, the lid is in the way
        out, back = _port_corners(spec, port)
        _add_lid(ship, f"Lid{port.name}", out, back, hull.lines.level_normal(port.s, sum(zs) / 2, port.side), f"Gun{port.name}", min(stroke, 0.62))
    for side, tag in ((1, "S"), (-1, "P")):
        out, back = _chase_corners(spec, side)
        s = hull.lines.aft + 1.35
        y = np.mean([p[1] for p in out]) - 0.18 + UPPER_GUN.before
        add(f"GunChase_{tag}", UPPER_GUN, side * CHASE_X, y, float(np.mean([p[2] for p in out])) - UPPER_GUN.trunnions, -90.0, 0.85, high=4.0)
        _add_lid(ship, f"LidChase_{tag}", out, back, (0, -1, 0), f"GunChase_{tag}", 0.70)
    # And ten small guns on the rails, which is how a ship this size carried forty. One is the
    # bronze signal gun that was found.
    yoke, iron, bronze = guns.swivel_yoke(SHIP), guns.swivel_barrel(SHIP), guns.swivel_barrel(SHIP, band="gilt", pounds=0.4)
    for n, s in enumerate((-13.0, -8.2, -6.95, -5.7, 9.4)):
        for side, tag in ((1, "S"), (-1, "P")):
            z = hull.z(hull.top(s), s)
            p = (hull.on(s, z, side) + hull.within(s, z, side)) / 2 + (0, 0, 0.24)
            name, turn = f"Swivel{n + 1}_{tag}", 0.0 if side > 0 else 180.0
            ship.add(name, yoke, at=tuple(p), turn=turn, parent="Hull", kind="swivel", prompt="Swivel gun", reach=1.7,
                     joint=Joint("hinge", (0, 0, 1), (-55.0, 55.0), {"abeam": 0.0, "ahead": 50.0, "astern": -50.0}, seconds=0.8))
            ship.add(f"{name}Barrel", bronze if (n, side) == (0, 1) else iron, at=tuple(p + (0, 0, 0.21)), turn=turn, parent=name, kind="barrel",
                     joint=Joint("hinge", (0, -1, 0), (-20.0, 25.0), {"level": 0.0, "raised": 25.0, "dipped": -20.0}), points={"muzzle": (0.55, 0, 0)})


def _steering(spec: QarSpec, ship: Assembly) -> None:
    """Whipstaff, tiller and rudder. A staff could only put the helm over a little way, and the
    helmsman saw the sails through a hatch and nothing of the sea."""
    lines = spec.hull.lines
    foot, head = np.array([0, lines.y(lines.aft, -3.05) - 0.35, -3.05]), np.array([0, lines.y(lines.aft, 2.25) - 0.35, 2.25])
    up = _unit(head - foot)
    aft = np.cross(up, (1, 0, 0)) * -1
    aft = aft if aft[1] < 0 else -aft
    w = Wright(Form("Rudder"), SHIP)
    blade = [(0.0, -0.20), (1.12, -0.28), (1.10, 0.5), (0.98, 1.6), (0.80, 2.7), (0.62, 3.45), (0.56, 3.95), (0.38, 4.15), (0.36, 6.05), (0.0, 6.05)]
    w.plate("blade", "bottom", blade, 0.20, u=aft, v=up, rim="black")
    for h in (0.35, 1.55, 2.80, 4.0):
        w.box("pintle", "iron", up * h + aft * 0.22, (0.235, 0.62, 0.09), axes=((1, 0, 0), aft, np.cross((1, 0, 0), aft)))
        w.round("gudgeon", "iron", [up * (h - 0.16) - aft * 0.02, up * (h - 0.05) - aft * 0.02], 0.07, sides=6)
    ship.add("Rudder", w.form, at=tuple(foot), parent="Hull", kind="rudder", joint=Joint("hinge", tuple(up), (-15.0, 15.0), {"amidships": 0.0, "to_starboard": 15.0, "to_port": -15.0}, seconds=2.5), follows=("Whipstaff", 0.3))
    pivot = np.array([0, -10.50, spec.hull.deck_z("upper", -10.50) - 0.02])
    root = foot + up * 5.78 + aft * 0.2
    w = Wright(Form("Tiller"), SHIP)
    end = np.array([0, pivot[1], pivot[2] - 0.42])
    w.bar("tiller", "oak", [(0, 0, 0), *(end - root)[None] * np.array([[0.5], [1.0]]) + np.array([[0, 0, 0.02], [0, 0, 0]])], [0.18, 0.15, 0.11], [0.20, 0.16, 0.12])
    ship.add("Tiller", w.form, at=tuple(root), parent="Rudder", kind="tiller")
    w = Wright(Form("Whipstaff"), SHIP)
    w.round("staff", "spar", [(0, 0, -0.42), (0, 0, 1.38)], [0.040, 0.028], sides=8)
    w.round("rowle", "iron", [(0, -0.14, 0.03), (0, 0.14, 0.03)], 0.075, sides=10)
    ship.add("Whipstaff", w.form, at=tuple(pivot), parent="Hull", kind="helm", prompt="Take the helm", reach=1.6, points={"stand": (0, 0.42, 0.0)},
             joint=Joint("hinge", (0, 1, 0), (-50.0, 50.0), {"amidships": 0.0, "to_starboard": 50.0, "to_port": -50.0}, seconds=2.5))


def _deck_gear(spec: QarSpec, ship: Assembly) -> None:
    hull = spec.hull
    at = lambda s, x=0.0, deck="upper", up=0.0: (x, hull.lines.y(s, hull.z(deck, s)), hull.deck_z(deck, s, x) + up)          # noqa: E731
    ship.add("Capstan", fittings.capstan(SHIP), at=at(4.65), parent="Hull", kind="capstan", prompt="Heave round", reach=2.2, solid=True,
             joint=Joint("hinge", (0, 0, 1), (0.0, 360.0), {"stopped": 0.0, "round": 360.0}, seconds=9.0, turns=True))
    ship.add("CapstanBars", at=at(4.65), parent="Capstan", kind="bars", joint=Joint("swap", states={"Stowed": 0.0, "Shipped": 1.0}, seconds=0.0))
    ship.add("CapstanBarsStowed", at=at(4.65), parent="CapstanBars")
    ship.add("CapstanBarsShipped", fittings.capstan_bars(SHIP), at=at(4.65), parent="CapstanBars")
    for name, deck in (("fore", "upper"), ("main", "upper")):
        h = HATCHES[name]
        form = fittings.grating(SHIP, h.x1 - h.x0 + 0.02, h.s1 - h.s0 + 0.02)
        ship.add(f"{name.capitalize()}Grating", form, at=at(h.s0 - 0.01, 0.0, deck, 0.17), parent="Hull", kind="hatch", prompt="Hatch", reach=2.0, solid=True,
                 joint=Joint("hinge", (1, 0, 0), (0.0, 100.0), {"shut": 0.0, "open": 100.0}, seconds=1.8))
    # The forecastle's open only square: past that they strike the ladders.
    doors = [("SteerageDoor", spec.quarterdeck + 0.02, 105.0, 1), ("CastleDoor", spec.forecastle - 0.02, 88.0, -1)]
    for name, s, swing, ahead in doors:
        for side, tag in ((1, "S"), (-1, "P")):
            # Hung on the outer jamb, so that a pair opens back against the bulkhead.
            y = hull.lines.y(s, 3.5)
            leaf = fittings.door(SHIP, DOOR[0] - 0.09, DOOR[1] - 0.05, side=-side)
            ship.add(f"{name}_{tag}", leaf, at=(side * (1.05 - 0.045), y + ahead * 0.03, hull.deck_z("upper", s, 0.7) + 0.02), parent="Hull", kind="door", prompt="Door", reach=1.6, solid=True,
                     joint=Joint("hinge", (0, 0, -side * ahead), (0.0, swing), {"shut": 0.0, "open": swing}, seconds=0.8))
    ship.add("CabinDoor", fittings.door(SHIP, DOOR[0] - 0.09, DOOR[1] - 0.05, side=-1), at=(0.95 + DOOR[0] - 0.045, hull.lines.y(CABIN, 3.5) + 0.03, hull.deck_z("upper", CABIN, 1.3) + 0.02),
             parent="Hull", kind="door", prompt="Great cabin", reach=1.6, solid=True, joint=Joint("hinge", (0, 0, -1), (0.0, 100.0), {"shut": 0.0, "open": 100.0}, seconds=0.8))
    ship.add("Bell", fittings.bell(SHIP), at=tuple(_belfry(spec)), parent="Hull", kind="bell", prompt="Ring the bell", reach=2.2,
             joint=Joint("hinge", (1, 0, 0), (-38.0, 38.0), {"still": 0.0, "swung": 38.0}, seconds=0.35, returns=True))
    for side, tag in ((1, "S"), (-1, "P")):
        pin = _pump(spec, side) + (side * 0.12, 0, 1.05 + 0.28)
        ship.add(f"PumpBrake_{tag}", fittings.pump_brake(SHIP, side), at=tuple(pin), parent="Hull", kind="pump", prompt="Pump", reach=1.6,
                 joint=Joint("hinge", (0, side, 0), (-22.0, 28.0), {"up": 0.0, "down": 28.0}, seconds=0.5, returns=True))
        cat = _cathead(spec, side) - (0, 0, 0.12)
        shank = 4.14 if side > 0 else 3.96                        # two of the anchors found on the wreck
        ship.add(f"Anchor_{tag}", fittings.anchor(SHIP, shank), at=tuple(cat), turn=90.0, parent="Hull", kind="anchor", points={"ring": (0, 0, -0.03)},
                 joint=Joint("slide", (0, 0, 1), (-12.0, 0.0), {"catted": 0.0, "let_go": -12.0}, seconds=3.0), follows=(f"AnchorStation_{tag}", -12.0))
        ship.add(f"AnchorStation_{tag}", at=at(12.0, side * 1.5, "quarter"), parent="Hull", kind="station", prompt="Let go the anchor" if side > 0 else "Let go the small bower", reach=1.6,
                 joint=Joint("switch", states={"catted": 0.0, "let_go": 1.0}, seconds=3.0))
        ship.lines.append(Line(f"Cable_{tag}", ("Hull", tuple(_hawse(spec, side))), (f"Anchor_{tag}", (0, 0, -0.36)), 0.048))
    ship.add("ChestLid", fittings.chest_lid(SHIP), at=tuple(_chest(spec) + (0, -0.25, 0.42)), parent="Hull", kind="chest", prompt="Captain's chest", reach=1.5,
             joint=Joint("hinge", (1, 0, 0), (0.0, 105.0), {"shut": 0.0, "open": 105.0}, seconds=0.9), points={"inside": (0, 0.25, -0.2)})


def _colours(spec: QarSpec, ship: Assembly) -> None:
    """A lantern on the taffrail, and the flag: black, with a death's head, as the Boston News-Letter
    had it in June 1718. Or white, which was what a French ship should be flying."""
    hull, aft = spec.hull, spec.hull.lines.aft
    top = hull.on(aft, hull.z("poop", aft))
    z = hull.deck_z("quarter", aft + 0.9)
    foot = np.array([0, hull.lines.y(aft, z) + 0.62, z])                    # inside the transom, and raking as it does
    w = Wright(Form("EnsignStaff"), SHIP)
    w.round("staff", "spar", [(0, 0, 0), (0, -2.0, 7.4)], [0.075, 0.045], sides=8)
    w.turn("ball", "gilt", [(0.0, -0.06), (0.09, 0.0), (0.0, 0.08)], sides=8, at=(0, -2.013, 7.45), crease=180)
    ship.add("EnsignStaff", w.form, at=tuple(foot), parent="Hull", kind="staff")
    peak = foot + (0, -2.0 * 0.96 - 0.07, 7.4 * 0.96)
    ship.add("Colours", at=tuple(peak), parent="EnsignStaff", kind="flag", joint=Joint("swap", states={"Black": 0.0, "White": 1.0, "Struck": 2.0}, seconds=0.0), follows=("ColoursStation", 1.0))
    ship.add("ColoursBlack", fittings.flag(SHIP, 3.3, 2.2, name="BlackFlag"), at=tuple(peak), parent="Colours")
    ship.add("ColoursWhite", fittings.flag(SHIP, 3.3, 2.2, patch=None, name="WhiteFlag"), at=tuple(peak), parent="Colours")
    ship.add("ColoursStruck", at=tuple(peak), parent="Colours")
    ship.add("ColoursStation", at=(0.55, foot[1] + 0.35, foot[2]), parent="Hull", kind="station", prompt="Change colours", reach=1.6,
             joint=Joint("switch", states={"Black": 0.0, "White": 1.0, "Struck": 2.0}, seconds=0.0))
    ship.add("SternLantern", fittings.lantern(SHIP, 1.0), at=tuple(_lantern(spec)), parent="Hull", kind="lantern", points={"flame": (0, 0, 0.45)}, prompt="Stern lantern", reach=2.6,
             joint=Joint("switch", states={"lit": 1.0, "dark": 0.0}, seconds=0.0))


# --- the rig ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class YardPlan:
    """A yard and its sail: where it is slung, how long, and how big the sail is at the foot."""

    name: str
    mast: str
    z: float
    length: float
    radius: float
    foot: float
    drop: float
    belly: float
    ahead: float                   # of the mast's middle
    reefs: int = 0


def yards(spec: QarSpec) -> dict[str, YardPlan]:
    """Lower yards by the Vade Mecum's rule, each one above half as long as the one below."""
    out = {}
    for name, share in (("Main", 1.0), ("Fore", 0.875)):
        mast = spec.masts[name]
        long = spec.main_yard * share
        course, top = mast.hounds[0] - 0.95, mast.hounds[1] - 0.55
        gallant = mast.truck - 1.35
        r = mast.radius
        clew = 6.35 if name == "Main" else 6.55
        out[f"{name}Course"] = YardPlan(f"{name}Course", name, course, long, long / 96, long * 0.93, course - 0.25 - clew, 1.75 * share, r * 0.72 + long / 96 + 0.24)
        out[f"{name}Topsail"] = YardPlan(f"{name}Topsail", name, top, long / 2, long / 180, long * 0.86, top - 0.15 - course - 0.35, 1.45 * share, r * 2.0 + 0.20, 2)
        out[f"{name}Topgallant"] = YardPlan(f"{name}Topgallant", name, gallant, long / 4, long / 260, long * 0.43, gallant - 0.10 - top - 0.25, 0.75 * share, r * 2.6 + 0.22)
    mizzen = spec.masts["Mizzen"]
    cross = mizzen.hounds[0] - 0.8
    out["Crossjack"] = YardPlan("Crossjack", "Mizzen", cross, spec.main_yard * 0.5, 0.075, 0, 0, 0, mizzen.radius + 0.14)
    out["MizzenTopsail"] = YardPlan("MizzenTopsail", "Mizzen", mizzen.truck - 1.5, spec.main_yard * 0.27, 0.055, spec.main_yard * 0.45, mizzen.truck - 1.5 - 0.1 - cross - 0.3, 0.85, mizzen.radius * 2.2 + 0.14, 1)
    return out


# Pieces that touch when they move because that is how they are made.
MEANT_TO_MEET = (("barrel", "quoin"), ("sling", ""), ("strap", "jamb"), ("rowle", "upper_deck"))

TOPS = {"Fore": 1.25, "Main": 1.40, "Mizzen": 0.88}


def _rigging(spec: QarSpec, ship: Assembly) -> None:
    hull, masts, plans = spec.hull, spec.masts, yards(spec)
    heel, tip = spec.bowsprit
    along = _unit(tip - heel)
    w = Wright(Form("Bowsprit"), SHIP)
    w.round("bowsprit", "spar", [heel + (tip - heel) * t for t in np.linspace(0, 1, 6)], lambda t: 0.29 - 0.13 * t ** 1.5, sides=12)
    for t in (0.33, 0.37, 0.93):
        w.round("gammoning", "rope", [heel + (tip - heel) * (t - 0.012), heel + (tip - heel) * (t + 0.012)], 0.29 - 0.13 * t ** 1.5 + 0.03, sides=12)
    w.round("bobstay", "rope", [heel + (tip - heel) * 0.80 - (0, 0, 0.2), (0, spec.length / 2 + 1.05, 0.95)], 0.035, sides=5, caps=False)
    ship.add("Bowsprit", w.form, drawn="in place", at=tuple(heel), parent="Hull", kind="mast")

    # Masts are parts and not joints: how one falls is the game's to say. The pivot is at the deck.
    for name, mast in masts.items():
        w = Wright(Form(f"{name}Mast"), SHIP)
        rig.step_mast(w, mast, top=TOPS[name])
        deck = hull.deck_z("upper", mast.y, 0)
        lookout = mast.at(mast.hounds[0] + 0.15, -0.6)
        foot = np.array(mast.at(deck))
        ship.add(f"{name}Mast", w.form, drawn="in place", at=tuple(foot), parent="Hull", kind="mast", points={"lookout": tuple(lookout - foot), "truck": tuple(mast.at(mast.truck) - foot)})
    for name, mast in masts.items():
        w = Wright(Form(f"{name}Rigging"), SHIP)
        points = {}
        for side, tag in ((1, "s"), (-1, "p")):
            feet, chains = _feet(spec, name, side)
            head = mast.at(mast.hounds[0] - 0.12, 0, side * mast.radius * 0.75)
            small = 0.72 if name == "Mizzen" else 1.0
            rig.shrouds(w, "shrouds", feet, head, radius=0.028 * small, size=0.26 * (0.8 if name == "Mizzen" else 1.0), chains=chains, clear=_firing(spec, name))
            points[f"climb_{tag}"] = tuple(feet[1] + (0, 0, 0.9))
            points[f"climbed_{tag}"] = tuple(mast.at(mast.hounds[0] + 0.15, -0.5, side * TOPS[name] * 0.7))
            top = mast.hounds[0] + 0.12                                      # topmast shrouds, from the rim of the top
            rim = [mast.at(top, a * TOPS[name], side * TOPS[name] * b) for a, b in ((0.15, 1.02), (-0.25, 1.0), (-0.60, 0.84))]
            ahead = mast.radius * 1.1
            rig.shrouds(w, "topmast_shrouds", rim, mast.at(mast.hounds[1] - 0.10, ahead, side * 0.10), radius=0.018, apart=0.42, size=0.15, ratline=0.42)
            for foot in rim:                                                 # futtocks
                rig.rope(w, "futtock", foot - (0, 0, 0.10), mast.at(top - 1.55, 0, side * mast.radius * 0.8), 0.016, sides=4)
            if len(mast.lengths) > 2:
                back = hull.on(SHROUDS[name][-1] + 0.12, hull.z(CHANNEL[name], SHROUDS[name][-1]) + 0.1, side, 0.40)
                rig.rope(w, "backstay", back, mast.at(mast.hounds[1] - 0.05, ahead, side * 0.08), 0.022)
                rig.rope(w, "backstay", back + (0, 0.12, 0), mast.at(mast.hounds[2], ahead * 1.6, side * 0.05), 0.014, sides=4)
        fore, main = masts["Fore"], masts["Main"]
        mid = lambda t, up=0.0: heel + (tip - heel) * t + np.array([0, 0, up])              # noqa: E731
        stays = {
            "Fore": ((0, mid(0.62, 0.22), 0.040), (1, mid(0.97, 0.12), 0.024), (2, mid(0.99, 0.12), 0.014)),
            "Main": ((0, (0, fore.y - 0.55, hull.deck_z("quarter", 9.6, 0) + 0.15), 0.045), (1, fore.at(fore.hounds[0] + 0.7, -0.3), 0.026), (2, fore.at(fore.hounds[1] + 0.3, -0.1), 0.014)),
            "Mizzen": ((0, main.at(6.3, -0.42), 0.028), (1, main.at(main.hounds[0] + 0.3, -0.5), 0.016)),
        }[name]
        for level, end, r in stays:
            ahead = mast.radius * 1.1 * min(level, 1) + 0.12
            rig.rope(w, "stay", mast.at(mast.hounds[level] - 0.05, ahead), end, r, sides=6)
        foot = np.array(mast.at(hull.deck_z("upper", mast.y, 0)))
        ship.add(f"{name}Rigging", w.form, drawn="in place", at=tuple(foot), parent=f"{name}Mast", kind="rigging", points={k: tuple(np.array(p) - foot) for k, p in points.items()})

    # Where a crew stands to work each mast, and what follows their hands.
    def pins(name, s, x, deck, prompt, joint):
        ship.add(name, at=(x, s, hull.deck_z(deck, s, x)), parent="Hull", kind="station", prompt=prompt, reach=1.5, joint=joint)

    brace = Joint("switch", states={"square": 0.0, "port_tack": -22.0, "starboard_tack": 22.0}, seconds=6.0)
    sails = Joint("switch", states={"set": 0.0, "furled": 1.0}, seconds=4.0)
    pins("MainBraces", -4.3, 1.9, "quarter", "Brace the main yards", brace)
    pins("ForeBraces", -0.4, 1.6, "upper", "Brace the fore yards", brace)
    pins("MizzenBraces", -9.0, 1.7, "quarter", "Brace the mizzen", replace(brace, states={"square": 0.0, "port_tack": -12.0, "starboard_tack": 12.0}))
    pins("MainSheets", -0.4, -1.6, "upper", "Main sails", sails)
    pins("ForeSheets", 9.35, -1.1, "quarter", "Fore sails", sails)
    pins("MizzenSheets", -9.0, -1.7, "quarter", "Mizzen sails", sails)
    pins("HeadSheets", 11.6, 0.9, "quarter", "Head sails", sails)

    def sail(name, yard_, at, open_, shut, station):
        """A sail is two of them, set and furled, and the yard shows one."""
        ship.add(name, at=at, parent=yard_, kind="sail", joint=Joint("swap", states={"Set": 0.0, "Furled": 1.0}, seconds=0.0), follows=(station, 1.0))
        ship.add(f"{name}Set", open_, at=at, parent=name)
        ship.add(f"{name}Furled", shut, at=at, parent=name)

    main, fore, mizzen = masts["Main"], masts["Fore"], masts["Mizzen"]
    clews = {}
    for name, plan in plans.items():
        mast = masts[plan.mast]
        at = tuple(mast.at(plan.z, plan.ahead))
        w = Wright(Form(f"{name}Yard"), SHIP)
        rig.yard(w, "yard", plan.length, plan.radius)
        w.round("sling", "rope", [(0, 0, 0.02), (0, -plan.ahead + mast.radius * 0.4, 0.16)], 0.05, sides=5)
        span = 26.0 if plan.mast != "Mizzen" else 12.0
        half = plan.length * 0.455
        ship.add(f"{name}Yard", w.form, at=at, parent=f"{plan.mast}Mast", kind="yard", follows=(f"{plan.mast}Braces", 1.0),
                 joint=Joint("hinge", (0, 0, 1), (-span, span), {"square": 0.0}, seconds=6.0), points={"arm_s": (half, 0, 0), "arm_p": (-half, 0, 0)})
        if plan.drop:
            open_ = Wright(Form(f"{name}Set"), SHIP)
            clews[name] = rig.square_sail(open_, "sail", plan.length * 0.89, plan.foot, plan.drop, belly=plan.belly, below=plan.radius + 0.05, ahead=plan.radius * 0.6, roach=0.10 if name.endswith("Course") else 0.13, points=plan.reefs)
            shut = Wright(Form(f"{name}Furled"), SHIP)
            rig.furled(shut, "furled", plan.length, 0.085 + 0.0095 * plan.length, off=(0, plan.radius * 0.8 + 0.06, plan.radius * 0.7 + 0.06))
            sail(name, f"{name}Yard", at, open_.form, shut.form, f"{plan.mast}Sheets")

    # The spritsail, under the bowsprit.
    at = heel + (tip - heel) * 0.66 - (0, 0, 0.42)
    w = Wright(Form("SpritsailYard"), SHIP)
    rig.yard(w, "yard", spec.main_yard * 0.58, 0.085)
    ship.add("SpritsailYard", w.form, at=tuple(at), parent="Bowsprit", kind="yard", joint=Joint("hinge", (0, 0, 1), (-26.0, 26.0), {"square": 0.0}, seconds=6.0), follows=("ForeBraces", 1.0),
             points={"arm_s": (spec.main_yard * 0.26, 0, 0), "arm_p": (-spec.main_yard * 0.26, 0, 0)})
    open_, shut = Wright(Form("SpritsailSet"), SHIP), Wright(Form("SpritsailFurled"), SHIP)
    rig.square_sail(open_, "sail", spec.main_yard * 0.51, spec.main_yard * 0.51, 3.5, belly=0.75, below=0.13, ahead=0.05, roach=0.08)
    rig.furled(shut, "furled", spec.main_yard * 0.58, 0.15, off=(0, 0.08, -0.12))
    sail("Spritsail", "SpritsailYard", tuple(at), open_.form, shut.form, "HeadSheets")

    # The fore topmast staysail runs on its stay.
    ahead = fore.radius * 1.1 + 0.12
    top, low = np.array(fore.at(fore.hounds[1] - 0.05, ahead)), heel + (tip - heel) * 0.97 + (0, 0, 0.12)
    head, tack = low + (top - low) * 0.80, low + (top - low) * 0.05
    open_, shut = Wright(Form("StaysailSet"), SHIP), Wright(Form("StaysailFurled"), SHIP)
    rig.three_cornered(open_, "sail", head - low, tack - low, np.array([0.0, 15.2, 9.6]) - low, belly=0.75, toward=(1, 0, 0))
    stay = _unit(top - low)
    rig.furled(shut, "furled", 5.0, 0.15, along=stay, middle=0.0, off=(0, 0, 0.0))
    sail("Staysail", "Bowsprit", tuple(low), open_.form, shut.form, "HeadSheets")

    # The lateen mizzen: the long slanting yard that dates her at a glance.
    slope = math.radians(47)
    d, long, middle = np.array([0, -math.cos(slope), math.sin(slope)]), spec.main_yard * 0.80, 0.43
    at = np.array(mizzen.at(11.2, 0.0, -(mizzen.radius + 0.17)))
    w = Wright(Form("LateenYard"), SHIP)
    rig.yard(w, "yard", long, 0.115, along=d, middle=middle)
    w.round("sling", "rope", [(0, 0, 0), (mizzen.radius + 0.1, 0, 0.35)], 0.05, sides=5)
    ship.add("LateenYard", w.form, at=tuple(at), parent="MizzenMast", kind="yard", joint=Joint("hinge", (0, 0, 1), (-12.0, 12.0), {"square": 0.0}, seconds=5.0), follows=("MizzenBraces", 1.0))
    open_, shut = Wright(Form("LateenSet"), SHIP), Wright(Form("LateenFurled"), SHIP)
    clew = np.array([0.0, -14.75, 8.15]) - at
    under = np.array([0, -math.sin(slope), -math.cos(slope)]) * 0.16
    rig.three_cornered(open_, "sail", d * long * (0.965 - middle) + under, d * long * (0.035 - middle) + under, clew * (0, 1, 1), belly=1.0, toward=(-1, 0, 0), rows=8)
    rig.furled(shut, "furled", long, 0.15, along=d, middle=middle, off=tuple(under * 1.3))
    sail("Lateen", "LateenYard", tuple(at), open_.form, shut.form, "MizzenSheets")
    ship.lines.append(Line("LateenSheet", ("Hull", (0.0, hull.on(hull.lines.aft, hull.z("poop", hull.lines.aft))[1] + 0.25, hull.z("poop", hull.lines.aft) + 0.9)), ("LateenYard", tuple(clew * (0, 1, 1))), 0.016, ("Lateen", "Set")))

    # Running rigging: between a yard and something else, so each is a line a script keeps taut.
    def deck(p):
        return ("Hull", tuple(p))

    def aloft(mast, p):
        return (f"{mast}Mast", tuple(np.asarray(p) - ship.parts[f"{mast}Mast"].at))

    for side, tag in ((1, "S"), (-1, "P")):
        arm = f"arm_{tag.lower()}"
        end = lambda name: (f"{name}Yard", ship.parts[f"{name}Yard"].points[arm])              # noqa: E731,B023
        quarter, waist = hull.on(-13.6, hull.z("drift", -13.6), side, 0.05), hull.on(-4.6, hull.z("castle", -4.6), side, 0.05)
        for name, start in (
            ("MainCourse", deck(quarter)), ("MainTopsail", aloft("Mizzen", mizzen.at(mizzen.hounds[0] - 0.3, 0.2, side * 0.15))),
            ("ForeCourse", aloft("Main", main.at(main.hounds[0] - 0.7, 0.4, side * 0.22))), ("ForeTopsail", aloft("Main", main.at(main.hounds[0] + 1.0, 0.7, side * 0.12))),
            ("Crossjack", aloft("Main", main.at(main.hounds[0] - 3.0, -0.35, side * 0.2))), ("Spritsail", aloft("Fore", fore.at(fore.hounds[0] - 0.5, 0.4, side * 0.25))),
        ):
            ship.lines.append(Line(f"{name}Brace_{tag}", start, end(name), 0.014))
        for name, mast in (("MainCourse", main), ("ForeCourse", fore), ("Crossjack", mizzen)):
            ship.lines.append(Line(f"{name}Lift_{tag}", aloft(plans[name].mast, mast.at(mast.spans[0][1] - 0.35, 0.2, side * 0.12)), end(name), 0.013))
        for name, mast in (("MainTopsail", main), ("ForeTopsail", fore)):
            ship.lines.append(Line(f"{name}Lift_{tag}", aloft(plans[name].mast, mast.at(mast.spans[1][1] - 0.25, mast.radius * 1.5, side * 0.08)), end(name), 0.011))
        for name, sheet, tack in (("MainCourse", hull.on(-7.4, hull.z("castle", -7.4), side, 0.03), waist), ("ForeCourse", hull.on(1.0, hull.z("waist", 1.0), side, 0.04), None)):
            clew = (f"{name}Yard", clews[name][f"clew_{tag.lower()}"])
            ship.lines.append(Line(f"{name}Sheet_{tag}", deck(sheet), clew, 0.018, (name, "Set")))


# --- all of her --------------------------------------------------------------------------------------------


def queen(spec: QarSpec | None = None) -> Assembly:
    """The whole ship as parts, the hull first."""
    spec = spec or QarSpec()
    ship = Assembly("QueenAnnesRevenge")
    hull = spec.hull
    stand = lambda x, s, deck: (x, hull.lines.y(s, hull.z(deck, s)), hull.deck_z(deck, s, x))              # noqa: E731
    ship.add("Hull", shell(spec), kind="hull", points={
        "waist": stand(0.0, -0.2, "upper"), "quarterdeck": stand(0.0, -6.0, "quarter"), "forecastle": stand(0.0, 9.3, "quarter"),
        "great_cabin": stand(0.0, -12.0, "upper"), "steerage": stand(0.6, -8.0, "upper"), "between_decks": stand(0.0, -7.0, "lower"), "hold": stand(0.0, 4.0, "turn")})
    _steering(spec, ship)
    _guns(spec, ship)
    _deck_gear(spec, ship)
    _colours(spec, ship)
    _rigging(spec, ship)
    for name in LADDERS:
        ship.ways[name] = tuple(_ladder_ends(spec, name))
    for name in spec.masts:                                                 # up the shrouds to the top
        points, foot = ship.parts[f"{name}Rigging"].points, np.array(ship.parts[f"{name}Rigging"].at)
        for tag in ("s", "p"):
            low, high = foot + points[f"climb_{tag}"], foot + points[f"climbed_{tag}"]
            deck = "upper" if spec.quarterdeck < low[1] < spec.forecastle else "quarter"           # they are made fast outside the rail
            x = math.copysign(spec.hull.inside(low[1], spec.hull.z(deck, low[1]) + 0.9) - 0.45, low[0])
            ship.ways[f"{name.lower()}_shrouds_{tag}"] = (low, high, np.array([x, low[1], spec.hull.deck_z(deck, low[1], x)]))
    return ship


def ground(spec: QarSpec, ship: Assembly) -> Form:
    """What a body stands on and walks into: her own decks, sides and bulkheads by name, with a
    ramp for each ladder and a plain wall for each rail. The parts that move bring their own."""
    hull = spec.hull
    named = {f.part for f in ship.parts["Hull"].form.faces}
    take = {"lower_deck", "upper_deck", "quarterdeck", "castle_deck", "hold_floor", "lower_deck_under", "upper_deck_under", "quarterdeck_under", "castle_deck_under", "transom",
            "steerage_fore", "steerage_aft", "castle_fore", "castle_aft", "cabin_fore", "cabin_aft", "table_top", "locker", "chest", "keel", "stem", "knee"}
    take |= {p for p in named if p.split("_")[0] in ("starboard", "port", "topside", "between", "hold") and not p.endswith("_lip")}
    take |= {p for p in named if p.endswith("_coaming") or "_rail_" in p and not p.startswith("head")}
    tops = {f"{name}Mast": {f"{mast.name}_top_floor"} for name, mast in spec.masts.items()}               # to climb to
    form = ship.merged("Ground", {"Hull": take & named, **tops})
    w = Wright(form, SHIP)
    for name in LADDERS:
        foot, head = _ladder_ends(spec, name)
        w.bar(f"ramp_{name}", "oak", [foot, head], 0.70, 0.06)
    for name, s, ways in (("quarter", spec.quarterdeck, [0.0]), ("castle", spec.forecastle, [-1.62, 1.62])):
        y = hull.lines.y(s, 4.6) - (0.12 if s < 0 else -0.12)
        wide = hull.inside(s, hull.z("quarter", s))
        edges = [-wide, *(x + d for x in ways for d in (-0.42, 0.42)), wide]
        for a, b in zip(edges[::2], edges[1::2]):
            z = hull.deck_z("quarter", s, 0.0)
            w.box(f"wall_{name}", "oak", ((a + b) / 2, y, z + 0.40), (b - a, 0.10, 0.90))
    for name, mast in spec.masts.items():
        path = [mast.at(z) for z in (-2.2 if name != "Mizzen" else 0.6, mast.hounds[0])]
        w.round(f"mast_{name}", "spar", path, mast.radius, sides=8)
    for p in (*(_pump(spec, side) for side in (1, -1)),):
        w.box("pumps", "oak", p + (0, 0, 0.6), (0.3, 0.3, 1.2))
    return form


def far_off(spec: QarSpec, ship: Assembly) -> Form:
    """Her on the horizon: one mesh and one draw, under full sail."""
    named = {f.part for f in ship.parts["Hull"].form.faces}
    take = {p for p in named if p.split("_")[0] in ("starboard", "port") and not p.endswith("_lip")}
    take |= {"transom", "quarterdeck", "castle_deck", "stem", "keel", "sternpost", "knee", "taffrail", "light", "pilaster", "waist_rail_starboard", "waist_rail_port",
             "quarter_rail_starboard", "quarter_rail_port", "poop_rail_starboard", "poop_rail_port", "castle_rail_starboard", "castle_rail_port", "topside_starboard", "topside_port"}
    parts: dict[str, object] = {"Hull": take, "Bowsprit": {"bowsprit"}, "ColoursBlack": None, "EnsignStaff": {"staff"}, "Rudder": {"blade"}}
    for name, mast in spec.masts.items():
        parts[f"{name}Mast"] = {f"{mast.name}{k}" for k in range(len(mast.lengths))} | {f"{mast.name}_top_floor", f"{mast.name}_top_under", f"{mast.name}_top_rim"}
        parts[f"{name}Rigging"] = {"stay", "shrouds_shroud"}
    for name, part in ship.parts.items():
        if part.kind == "yard":
            parts[name] = {"yard"}
        if part.kind == "sail":
            parts[f"{name}Set"] = {"sail_front", "sail_back"}
    far = ship.merged("QueenAnnesRevengeFar", parts)
    # Nothing is within her, so a port would show the sea on her other side. It is dark in there.
    w = Wright(far, SHIP)
    for out, back in [*(_port_corners(spec, port) for port in spec.hull.ports), *(_chase_corners(spec, side) for side in (1, -1))]:
        w.face("dark", "black", [np.asarray(a) + (np.asarray(b) - a) * 0.1 for a, b in zip(out, back)], boarded=False)
    return far


# Two thousand and forty-eight texels a side are the whole ship's: hull, sails, guns and flag.
# The flag is one painting drawn four times life size, so it is let off with a hundred texels a metre.
SPEC = AssetSpec("QueenAnnesRevenge", "vessel").allowing(texels_per_metre=(105, 720))


def build_queen_annes_revenge(out: str | Path, *, size: int = 2048, spec: QarSpec | None = None, blend: bool = True):
    """Build her, check her and write everything a game needs. Returns the Shipped record."""
    out, spec = Path(out), spec or QarSpec()
    ship = queen(spec)
    atlas = write_sheet(paint_ship(size), out / "textures", "Ship")
    material = make_atlas_material("Ship", atlas)
    material.use_backface_culling = True
    small = make_atlas_material("ShipFar", write_sheet(paint_ship(size // 4), out / "textures", "ShipFar"))
    small.use_backface_culling = True
    return ship.ship(SPEC, material, SHEET_LAYOUT, out, line_band=lambda line, a, b: rig.line_form(line, a, b, SHIP), blend=blend,
                     solid=ground(spec, ship), far=far_off(spec, ship), far_from=450.0, far_material=small)
