"""Face - who somebody is, in about seventy numbers.

A :class:`Face` is a small recipe: the handful of controls that were moved, by name.
Everything else stays where an ordinary adult has it. Sliders, words and scripts all
write the same recipe, and :mod:`modelgen.head` builds from it.

    boxer = Face.of(age=58, weight=0.3, rugged=0.8, nose_crook=0.7, ear_size=0.5)
    older = boxer.but(age=70)

**Broad and fine.** Six broad controls (:data:`BROAD`) are what one says of a person first:
how old, how heavy, how rugged. Each moves many fine ones together, and the fine ones
are added on top, so somebody can be roughed out in three moves and then fussed over.

Fine controls run from -1 to 1 and 0 is ordinary. No numpy and no Blender: this is
also what a page or a prompt needs to know about a face.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Control:
    """One slider: what it is called, what its two ends mean, and how far it goes."""

    name: str
    group: str
    less: str
    more: str
    low: float = -1.0
    high: float = 1.0
    rest: float = 0.0

    def hold(self, value: float) -> float:
        return min(self.high, max(self.low, float(value)))


def _group(group: str, *rows) -> list[Control]:
    return [Control(name, group, less, more) for name, less, more in rows]


CONTROLS: dict[str, Control] = {c.name: c for c in [
    Control("age", "person", "a small child", "very old", 4.0, 95.0, 30.0),
    Control("weight", "person", "gaunt", "heavy"),
    Control("rugged", "person", "delicate", "rugged"),
    Control("softness", "person", "chiselled", "soft"),
    Control("cartoon", "person", "natural", "cartoon", 0.0, 1.0, 0.35),
    Control("uneven", "person", "even", "lopsided", 0.0, 1.0, 0.0),
    *_group("skull", ("head_width", "narrow", "wide"), ("head_depth", "short front to back", "long front to back"),
            ("crown_height", "flat top", "tall dome"), ("face_length", "short face", "long face"),
            ("forehead_width", "pinched temples", "broad temples"), ("forehead_slope", "bulging forward", "sloping back"),
            ("nape", "flat back of the head", "full back of the head")),
    *_group("brow", ("brow_ridge", "smooth", "heavy ridge"), ("brow_height", "low on the eyes", "raised"),
            ("brow_angle", "outer ends down, worried", "outer ends up, stern"), ("brow_arch", "straight", "arched"),
            ("brow_thick", "thin", "bushy"), ("brow_spacing", "nearly meeting", "far apart")),
    *_group("eyes", ("eye_size", "small", "large"), ("eye_spacing", "close set", "wide set"), ("eye_height", "low", "high"),
            ("eye_depth", "bulging", "deep set"), ("eye_width", "short", "long"), ("eye_open", "narrowed", "wide open"),
            ("eye_tilt", "outer corners down", "outer corners up"), ("eye_round", "almond", "round"),
            ("lid_heavy", "whole upper lid showing", "hooded"), ("eye_bags", "none", "heavy bags")),
    *_group("nose", ("nose_length", "short", "long"), ("nose_width", "narrow", "wide"), ("nose_out", "flat", "projecting"),
            ("bridge_height", "low bridge", "high bridge"), ("bridge_width", "fine bridge", "broad bridge"),
            ("nose_hump", "scooped", "humped"), ("tip_size", "fine tip", "bulbous tip"), ("tip_angle", "drooping", "turned up"),
            ("nostril_flare", "pinched", "flared")),
    *_group("cheeks", ("cheekbone_width", "flat", "wide"), ("cheekbone_height", "low", "high"),
            ("cheekbone_out", "unmarked", "prominent"), ("cheek_full", "hollow", "full"), ("cheek_fold", "smooth", "deep smile lines")),
    *_group("mouth", ("mouth_width", "small", "wide"), ("mouth_height", "close to the chin", "close to the nose"),
            ("mouth_out", "set back", "pushed forward"), ("upper_lip", "thin", "full"), ("lower_lip", "thin", "full"),
            ("cupid_bow", "straight", "deep bow"), ("mouth_corners", "turned down", "turned up"), ("overbite", "lower lip leads", "upper lip leads"),
            ("philtrum", "flat", "deep groove")),
    *_group("jaw", ("jaw_width", "narrow", "wide"), ("jaw_drop", "high, sloping corner", "low, square corner"),
            ("jaw_edge", "blurred", "sharp"), ("chin_width", "pointed", "broad"), ("chin_height", "shallow", "deep"),
            ("chin_out", "receding", "jutting"), ("chin_cleft", "none", "cleft"), ("jowls", "none", "heavy"),
            ("double_chin", "none", "full")),
    *_group("ears", ("ear_size", "small", "large"), ("ear_out", "flat to the head", "sticking out"), ("ear_height", "low", "high"),
            ("ear_point", "round", "pointed"), ("ear_lobe", "none", "long")),
    *_group("neck", ("neck_width", "slender", "thick"), ("neck_apple", "none", "marked")),
    *_group("askew", ("nose_crook", "to the left", "to the right"), ("mouth_crook", "left corner up", "right corner up"),
            ("jaw_crook", "to the left", "to the right"), ("brow_crook", "left brow up", "right brow up"),
            ("eye_crook", "left eye higher", "right eye higher")),
]}
BROAD = ("age", "weight", "rugged", "softness", "cartoon", "uneven")
FINE = tuple(n for n in CONTROLS if n not in BROAD)
GROUPS = tuple(dict.fromkeys(c.group for c in CONTROLS.values()))

# What each broad control does to the fine ones at its far end. A child is not a small
# adult: the skull is nearly grown, the face under it is not.
YOUNG = dict(face_length=-1.75, crown_height=0.55, head_width=0.10, head_depth=-0.25, nape=0.5, forehead_slope=-1.0, brow_ridge=-1.1, brow_thick=-0.8,
             eye_size=0.55, eye_open=0.45, eye_round=0.6, lid_heavy=-0.4, nose_length=-0.7, nose_width=-0.35, nose_out=-1.1, bridge_height=-1.2,
             nose_hump=-0.8, tip_size=-0.15, tip_angle=0.8, cheek_full=1.0, cheekbone_out=-0.9, mouth_width=-0.75, jaw_width=-0.55,
             jaw_drop=-0.8, jaw_edge=-0.9, chin_width=-0.35, chin_height=-0.6, chin_out=-0.5, neck_width=-1.5, neck_apple=-1.0,
             ear_size=0.10, upper_lip=0.25, lower_lip=0.15, brow_height=0.25, cheek_fold=-0.5, eye_bags=-0.5)
OLD = dict(eye_bags=1.3, lid_heavy=1.1, cheek_fold=1.5, cheek_full=-0.75, jowls=1.3, double_chin=0.45, nose_length=0.45, tip_size=0.35, tip_angle=-0.55,
           ear_size=0.55, ear_lobe=0.7, upper_lip=-0.8, lower_lip=-0.55, mouth_corners=-0.35, jaw_edge=-0.5, brow_height=-0.30,
           eye_open=-0.40, eye_depth=0.40, forehead_width=-0.45, mouth_out=-0.35, brow_thick=0.25, neck_width=-0.25)
THIN = dict(cheek_full=-1.0, cheekbone_out=0.55, jaw_edge=0.45, jaw_width=-0.25, eye_depth=0.40, forehead_width=-0.35, neck_width=-0.55,
            double_chin=-0.5, jowls=-0.3, head_width=-0.20, neck_apple=0.3)
HEAVY = dict(cheek_full=1.55, double_chin=1.7, jowls=0.80, jaw_width=0.95, jaw_edge=-0.9, neck_width=1.30, cheekbone_out=-0.5, eye_open=-0.20,
             nose_width=0.25, chin_height=-0.30, head_width=0.30, lower_lip=0.15, ear_size=-0.15)
DELICATE = dict(brow_ridge=-0.85, brow_thick=-0.65, brow_arch=0.55, brow_height=0.30, jaw_width=-0.55, jaw_drop=-0.45, chin_width=-0.65, nose_width=-0.40,
                nose_out=-0.25, tip_angle=0.35, nose_hump=-0.35, neck_width=-0.75, neck_apple=-1.0, upper_lip=0.45, lower_lip=0.40, eye_size=0.30,
                eye_open=0.15, forehead_slope=-0.45, ear_size=-0.30, face_length=-0.20, cheekbone_height=0.3, mouth_width=-0.10)
RUGGED = dict(brow_ridge=0.95, brow_thick=0.55, brow_height=-0.40, brow_arch=-0.4, jaw_width=0.65, jaw_drop=0.75, jaw_edge=0.45, chin_width=0.65,
              chin_height=0.40, chin_out=0.35, nose_width=0.35, nose_out=0.35, bridge_width=0.45, bridge_height=0.3, neck_width=0.75, neck_apple=0.7,
              eye_open=-0.30, eye_size=-0.15, forehead_slope=0.55, face_length=0.25, cheekbone_out=0.3)
CHISELLED = dict(jaw_edge=0.8, cheekbone_out=0.7, cheek_full=-0.40, tip_size=-0.35, brow_ridge=0.3)
SOFT = dict(jaw_edge=-0.8, cheekbone_out=-0.6, cheek_full=0.35, tip_size=0.30, brow_ridge=-0.4, nose_hump=-0.2, cheek_fold=-0.3)
CARTOON = dict(eye_size=1.15, eye_open=0.25, head_width=0.45, tip_size=0.35, neck_width=-0.35, ear_size=0.25, brow_thick=0.35, face_length=-0.10,
               mouth_width=0.15, eye_depth=-0.15)
UNEVEN = dict(nose_crook=0.55, mouth_crook=-0.60, jaw_crook=0.45, brow_crook=0.70, eye_crook=-0.35)
REACH = 2.2          # broad and fine together may take a control this far, and no further
CARICATURE = 0.45    # a full cartoon takes whatever is unusual about somebody this much further


def _span(x: float, a: float, b: float) -> float:
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class Face:
    """A recipe: the controls that were moved, as (name, value) pairs in order."""

    given: tuple[tuple[str, float], ...] = ()

    @classmethod
    def of(cls, values: Mapping[str, float] | None = None, **more: float) -> "Face":
        """A face from controls by name. Values beyond a control's ends are held to them."""
        every = {**(values or {}), **more}
        unknown = sorted(set(every) - set(CONTROLS))
        if unknown:
            raise KeyError(f"no control called {', '.join(unknown)}; there are {', '.join(CONTROLS)}")
        return cls(tuple((n, CONTROLS[n].hold(every[n])) for n in CONTROLS if n in every))

    def but(self, **changes: float) -> "Face":
        """The same person with some controls moved."""
        return Face.of({**dict(self.given), **changes})

    def __getitem__(self, name: str) -> float:
        return dict(self.given).get(name, CONTROLS[name].rest)

    @property
    def youth(self) -> float:
        """1 a small child, 0 grown."""
        return 1.0 - _span(self["age"], 3.0, 19.0)

    @property
    def years(self) -> float:
        """0 until the thirties, 1 very old."""
        return _span(self["age"], 32.0, 88.0)

    def shape(self) -> dict[str, float]:
        """Every fine control with the broad ones worked in."""
        v = {n: self[n] for n in FINE}
        weight, rugged, soft = self["weight"], self["rugged"], self["softness"]
        for share, moves in ((self.youth, YOUNG), (self.years, OLD), (max(0.0, -weight), THIN), (max(0.0, weight), HEAVY),
                             (max(0.0, -rugged), DELICATE), (max(0.0, rugged), RUGGED), (max(0.0, -soft), CHISELLED), (max(0.0, soft), SOFT),
                             (self["cartoon"], CARTOON), (self["uneven"], UNEVEN)):
            for name, much in moves.items():
                v[name] += share * much
        more = 1 + CARICATURE * self["cartoon"]
        return {n: min(REACH, max(-REACH, x * more)) for n, x in v.items()}
