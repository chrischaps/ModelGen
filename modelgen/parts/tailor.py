"""Tailor - cuts clothes for the body, all from one pattern block.

A garment is not modelled. It says how far it stands off, where it stops and what it is made of, and
this lays it on the same stations of trunk, arm and leg as every other (:data:`BLOCK`, :data:`ARM_BLOCK`,
:data:`LEG_BLOCK`). So weights are worked out once, for the block, and hold for whatever is cut from it.

Garments meet at agreed places and nowhere else:

* **the neck**, the trunk's last ring: every collar grows from it and ends against whoever's neck it is;
* **the armhole**, a hole in the trunk that every sleeve grows from;
* **the waist**: a top hangs outside the trousers, or is tucked and they close over it;
* **the boot line**, where a shoe ends: trousers go into a boot that is above it and over a shoe below.

Where a sleeve or a leg stops short there is an arm or a leg. The outermost thing *is* the trunk: a coat
is not laid over a jersey nobody can see, it takes its place.

What is **sewn on** (a bib, a strap, a collar) is placed on the trunk as it was made, by row and column, and moves
exactly as the cloth under it does (:meth:`Tailor.on`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from modelgen.form import Form
from modelgen.head import Head
from modelgen.plan import ARM, ARM_BACK, FORWARD, KNEE_Z, SHOULDER, UPPER, bell, ease, hoop, section
from modelgen.skin import hold, share_with, spread

ROUND, AROUND_ARM, AROUND_LEG, AROUND_SHIN = 24, 12, 16, 12

# The trunk: (front (y, z), back (y, z), half width, squareness, side lift), hem to neck. Rows go by these numbers.
BLOCK = (
    ((0.128, 0.845), (-0.126, 0.845), 0.168, 2.3, 0.000),     # tucked up inside
    ((0.150, 0.800), (-0.146, 0.805), 0.190, 2.3, 0.000),     # the hem
    ((0.158, 0.850), (-0.146, 0.855), 0.192, 2.3, 0.000),
    ((0.163, 0.925), (-0.138, 0.925), 0.188, 2.3, 0.000),
    ((0.160, 1.000), (-0.132, 1.000), 0.186, 2.4, 0.000),
    ((0.154, 1.080), (-0.137, 1.080), 0.192, 2.5, 0.000),
    ((0.146, 1.155), (-0.143, 1.160), 0.196, 2.5, -0.006),    # the bottom of the armhole
    ((0.130, 1.220), (-0.140, 1.235), 0.184, 2.5, 0.000),
    ((0.104, 1.272), (-0.118, 1.298), 0.150, 2.4, 0.013),     # the top of it
    ((0.080, 1.302), (-0.092, 1.328), 0.108, 2.1, 0.008),
    ((0.066, 1.318), (-0.076, 1.342), 0.074, 2.0, 0.008),     # the neck
)
ARMHOLE = (6, 8)                # its rows; its columns are 4 to 8 of the right side
FRONT = 12                      # the column down the middle of the front

# A sleeve: distance along the arm, radius. The first two rings are placed by hand (the armhole is ring 0).
ARM_BLOCK = (
    (0.150, 0.0625), (0.205, 0.0585), (0.243, 0.0565), (UPPER, 0.0570), (0.297, 0.0560), (0.345, 0.0560),
    (0.400, 0.0540), (0.448, 0.0510), (0.478, 0.0545), (0.452, 0.0240),      # the last is a lining: nobody sees up it
)
TILT = (((0.211, 0.0, 1.201), 10, 0.0660), ((0.244, 0.0, 1.168), 28, 0.0640))      # they turn the hole's plane into the arm's

# Hips, and one leg down into a boot (z, centre x, half width, front y, back y).
HIP_BLOCK = (
    ((0.128, 0.900), (-0.122, 0.900), 0.166, 2.3, 0.0),
    ((0.134, 0.835), (-0.134, 0.835), 0.176, 2.3, 0.0),
    ((0.126, 0.775), (-0.138, 0.780), 0.184, 2.3, 0.0),
    ((0.112, 0.735), (-0.124, 0.735), 0.186, 2.3, -0.012),
)
LEG_BLOCK = (
    (0.690, 0.0970, 0.0900, 0.106, -0.112), (0.630, 0.0980, 0.0880, 0.102, -0.100),
    (0.560, 0.0990, 0.0820, 0.096, -0.088), (0.498, 0.1000, 0.0770, 0.090, -0.080),
    (KNEE_Z, 0.1000, 0.0750, 0.088, -0.076), (0.412, 0.1000, 0.0740, 0.082, -0.076),
    (0.350, 0.1000, 0.0720, 0.076, -0.080), (0.280, 0.1000, 0.0640, 0.066, -0.070),
)
KNEE = {3: 0.02, 4: 0.17, 5: 0.5, 6: 0.83, 7: 0.98}       # how much of the shin's turn each ring of a leg takes

# What is under it: an arm (along, half width, half depth) and a leg, for wherever cloth stops short.
FLESH_ARM = ((0.130, 0.0475, 0.0475), (0.185, 0.0465, 0.0465), (0.243, 0.0435, 0.0430), (UPPER, 0.0430, 0.0430), (0.297, 0.0440, 0.0415),
             (0.345, 0.0445, 0.0410), (0.400, 0.0415, 0.0370), (0.440, 0.0375, 0.0315))
FLESH_LEG = ((0.600, 0.0990, 0.0760, 0.082, -0.080), (0.560, 0.0995, 0.0720, 0.079, -0.074), (0.498, 0.1000, 0.0650, 0.073, -0.063),
             (KNEE_Z, 0.1000, 0.0630, 0.073, -0.058), (0.412, 0.1000, 0.0585, 0.064, -0.061), (0.350, 0.1000, 0.0590, 0.056, -0.071),
             (0.285, 0.1000, 0.0530, 0.050, -0.064), (0.225, 0.1000, 0.0455, 0.046, -0.053), (0.224, 0.1000, 0.0490, 0.049, -0.056),
             (0.150, 0.1000, 0.0420, 0.047, -0.048), (0.080, 0.1000, 0.0410, 0.047, -0.050))
SOCK = 8                        # the row of that where a sock starts


# --- What a garment says of itself ---------------------------------------------------------------


@dataclass(frozen=True)
class Sleeve:
    """``rows`` are (along the arm, radius) from the third ring to the lining, an even number of them."""

    region: str
    rows: tuple = ARM_BLOCK


@dataclass(frozen=True)
class Neck:
    """``rows`` are (out from the neckline, how far up it) and it ends on the neck at height ``end``."""

    region: str
    rows: tuple
    end: float = 1.348
    lift: float = 0.0           # raised at the sides, to sit close along the shoulder


@dataclass(frozen=True)
class Top:
    region: str
    sleeve: Sleeve
    neck: Neck
    swell: float = 0.0          # how much looser than the block
    tucked: bool = False
    more: tuple = ()            # functions of the tailor that sew something on
    glimpse: str = ""           # what it looks like in the opening of something else, if not the same


@dataclass(frozen=True)
class Over:
    """Worn over a top. With a ``region`` it takes the trunk's place; without, it only sews things on."""

    region: str | None = None
    swell: float = 0.0
    sleeve: Sleeve | None = None        # none: the top's show
    neck: Neck | None = None            # none: the top's shows
    opening: tuple = ()                 # half widths of a V at rows 6 to 10, through which the top shows
    skirt: tuple = ()                   # rows below the waist: (z, half width, front, back), hem first, an odd number
    more: tuple = ()


@dataclass(frozen=True)
class Bottom:
    hips: str
    leg: str = ""
    ends: str = "long"                  # long, short, or none
    skirt: tuple = ()                   # as an Over's
    pleats: float = 0.0
    bib: bool = False                   # holds a top in, and shows if nothing covers it
    more: tuple = ()


@dataclass(frozen=True)
class Shoe:
    make: object                        # f(tailor, tag, side)
    line: float                         # how high it comes


# --- Cutting --------------------------------------------------------------------------------------------


@dataclass
class Tailor:
    form: Form
    step: int
    head: Head
    top: Top
    over: Over
    bottom: Bottom
    shoe: Shoe
    rows: list[float] = field(default_factory=list)           # which row of the block each ring of the trunk is; below 1, its skirt
    arms: list[float] = field(default_factory=list)
    legs: list[int] = field(default_factory=list)
    sewn: dict[int, list[tuple[int, float]]] = field(default_factory=dict)

    # --- how it goes together

    @property
    def covered(self) -> bool:
        return self.over.region is not None

    @property
    def tucked(self) -> bool:
        return (self.top.tucked or self.bottom.bib) and not self.covered

    @property
    def sleeve(self) -> Sleeve:
        return self.over.sleeve or self.top.sleeve

    @property
    def neck(self) -> Neck:
        return self.over.neck or self.top.neck

    @property
    def into_boots(self) -> bool:
        return self.shoe.line > 0.25

    @property
    def long(self) -> bool:
        """Whether a coat hides the legs to the knee: then there is no more of them than comes out from under it."""
        return self.covered and min((r[0] for r in self.over.skirt), default=1.0) < 0.56          # the coat's own hem: a jacket over a skirt hides nothing

    @property
    def hem(self) -> float:
        """How low cloth hangs in one piece round both legs; the hip where none does."""
        return min([r[0] for r in (*self.over.skirt, *self.bottom.skirt)], default=0.80)

    def make(self) -> None:
        """Trunk, sleeves and neck, then what is round the legs."""
        self._trunk()
        self._legs()

    def finish(self) -> None:
        """What needs a hand or a shoe to be there first: bare arms and legs, and all that is sewn on."""
        for tag, side in ((".R", 1), (".L", -1)):
            self._arm(tag, side)
            self._shin(tag, side)
        shows = self.over.neck is None                       # the neck of what is underneath
        for sew in (*(self.top.more if shows else ()), *(self.over.more or (() if self.covered else self.bottom.more))):
            sew(self)

    # --- the trunk

    def _trunk(self) -> None:
        form, step = self.form, self.step
        garment = self.over if self.covered else self.top
        rows, ids = [], []
        lower = self.over.skirt if self.covered else ()
        if lower:
            z, half, front, back = lower[0]
            rows.append(((front - 0.012, z + 0.045), (back + 0.012, z + 0.045), half - 0.012, 2.2, 0.0))
            ids.append(0.0)
            for z, half, front, back in lower:
                rows.append(((front, z), (back, z), half, 2.2, 0.0))
                ids.append(-z)
        elif self.tucked:
            rows += [((0.112, 0.835), (-0.112, 0.835), 0.150, 2.3, 0.0), ((0.120, 0.868), (-0.116, 0.868), 0.158, 2.3, 0.0)]
            ids += [0.0, 1.0]
        for k, (f, b, w, square, lift) in enumerate(BLOCK):
            if k < 2 and (lower or self.tucked):
                continue
            s = garment.swell * (1.0 if k < 8 else {8: 0.85, 9: 0.6, 10: 0.35}[k])
            if self.tucked and k == 2:
                f, b, w = (0.133, 0.900), (-0.124, 0.900), 0.168
            rows.append(((f[0] + s, f[1]), (b[0] - s, b[1]), w + s, square, lift))
            ids.append(float(k))
        first = ids.index(6.0)
        if first % 2:
            raise ValueError("a skirt has an odd number of rows, or the lighter level loses the armhole")
        rings = np.array([section(f, b, w, ROUND, square=q, lift=up, step=step, turn=self._turned(k, w, q)) for (f, b, w, q, up), k in zip(rows, ids)])
        if self.over.opening:                      # what shows through it is underneath, by the thickness of the cloth
            for k in range(first + 1, len(rings)):
                rings[k][[11, 12, 13] if step == 1 else [6], 1] -= 0.007
        if step == 2:
            rings[0] = rings[1]                    # the light level has no tucked hem, so it ends at the hem itself
        low, high = first // step, (first + 2) // step
        holes = {(i, j) for side in (0, FRONT) for i in range(low, high) for j in range((side + 4) // step, (side + 8) // step)}
        gap = {(i, j) for i in range(low, (first + 4) // step) for j in range(10 // step, 14 // step)} if self.over.opening else set()
        wears = lambda i, j: None if (i, j) in holes else (self.top.glimpse or self.top.region) if (i, j) in gap else garment.region             # noqa: E731
        body = form.grid("trunk", rings[::step], region=wears, wrap=True, stations=_shares(rows)[::step], evenly=bool(self.over.opening),
                         hard_rows=((1 if step == 1 else 0),) if lower else ())
        self.rows = ids[::step]
        self._sleeves(body, low, first + 1, high)
        if self.long:
            self._floor(body.ring(0), garment.region, flip=False)

        ring = body.ring(-1)
        s = garment.swell * 0.35
        collar = [section((0.066 + s + d, 1.318 + up), (-0.076 - s - d, 1.342 + up), 0.074 + s + d, ROUND, step=step, lift=self.neck.lift, turn=self._turned(10, 0.074, 2.0))
                  for d, up in self.neck.rows]
        form.grid("collar", [np.array([form.points[v] for v in ring]), *collar, neck_end(self.head, step, self.neck.end)], region=self.neck.region, wrap=True, first=ring)

    def _floor(self, ring, region: str, *, flip: bool) -> None:
        """Closes a skirt just inside its hem. An engine draws one side of a face, so without it you could see the sky through a coat."""
        rim = np.array([self.form.points[v] for v in ring])
        self.form.grid("floor", [rim, np.tile(rim.mean(axis=0) + (0, 0, 0.012), (len(rim), 1))], region=region, wrap=True, first=ring, flip=not flip, density=0.3)

    def _turned(self, row: float, half: float, square: float):
        """The places round one ring. An opening is cut along two columns, drawn in towards the middle to make its edges."""
        if not self.over.opening:
            return None
        t = 2 * math.pi * np.arange(ROUND) / ROUND
        wide = float(np.interp(row, (6, 7, 8, 9, 10), self.over.opening))
        drawn = float(ease(row, 2.0, 6.0))
        edge = math.asin(min(1.0, (wide / half) ** (square / 2.0)))
        edge = math.radians(30) + (edge - math.radians(30)) * drawn
        for k, share in ((1, 0.5 + 0.38 * drawn), (2, 1.0)):
            t[FRONT - k], t[FRONT + k] = math.pi - edge * share, math.pi + edge * share
        third = math.radians(45) + ((edge + math.radians(60)) / 2 - math.radians(45)) * drawn
        t[FRONT - 3], t[FRONT + 3] = math.pi - third, math.pi + third
        return t

    def _sleeves(self, body, low: int, mid: int, high: int) -> None:
        form, step = self.form, self.step
        c = lambda j: j // step                                                         # noqa: E731
        rows_ = self.sleeve.rows
        s_of = [s for s, _ in ARM_BLOCK[:-1]]
        self.arms = [0.0, 1.0, 2.0, *(float(np.interp(s, s_of, np.arange(3, 12))) for s, _ in rows_[:-1])]
        self.arms = [*self.arms, 12.0 if rows_ is ARM_BLOCK else self.arms[-1]][::step]
        for tag, side in ((".R", 1), (".L", -1)):
            at = lambda i, j: int(body.ids[i, c(j if side > 0 else (ROUND - j) % ROUND)])      # noqa: E731
            around = [(low, 6), (low, 7), (low, 8), (mid, 8), (high, 8), (high, 7), (high, 6), (high, 5), (high, 4), (mid, 4), (low, 4), (low, 5)]
            ring = [at(i, j) for i, j in around[::step]]
            m = np.array([side, 1, 1])
            rows = [np.array([form.points[v] for v in ring]) * m]
            more = self.over.swell * 0.7 if self.over.sleeve else self.top.swell * 0.5
            for centre, tilt, r in TILT:
                down = np.array([-math.sin(math.radians(tilt)), 0, -math.cos(math.radians(tilt))])
                rows.append(hoop(centre, down, FORWARD, r + more, AROUND_ARM, step=step))
            for s, r in rows_:
                rows.append(_fold(hoop(SHOULDER + ARM * s, -ARM_BACK, FORWARD, r, AROUND_ARM, step=step), s, r))
            if step == 2:
                rows[-1] = rows[-2]                # nor a turned cuff
            form.grid(f"sleeve{tag}", np.array(rows)[::step] * m, region=self.sleeve.region, wrap=True, first=ring, flip=side < 0, chart="sleeve")

    # --- the legs

    def _legs(self) -> None:
        form, step, bottom = self.form, self.step, self.bottom
        if self.long:
            self._shanks()
            return
        if bottom.skirt:
            self._skirt()
            return
        rows = [section(f, b, w, ROUND, square=q, lift=up, step=step) for f, b, w, q, up in self._waist()]
        light = [0, 2, 3] if len(rows) == 4 else [1, 3, 4]
        rows = rows if step == 1 else [rows[k] for k in light]
        hips = form.grid("hips", rows, region=bottom.hips, wrap=True, flip=True)
        split = hips.ring(-1)
        n = len(split)
        crotch = [form.point((0, y, z), "hips", 1.0, 0.5) for y, z in ((0.062, 0.712), (0.0, 0.700), (-0.066, 0.712))]
        crotch = crotch if step == 1 else crotch[1:2]
        plan, light = self._leg_plan()
        self.legs = [0, *(k for *_, k in plan)]
        self.legs = self.legs if step == 1 else [self.legs[k] for k in light]
        for tag, side in ((".R", 1), (".L", -1)):
            half = [split[(k if side > 0 else n - k) % n] for k in range(n // 2 + 1)]
            ring = half + crotch
            m = np.array([side, 1, 1])
            rows = [np.array([form.points[v] for v in ring]) * m]
            for z, x, w, f, b, dip, _ in plan:
                rows.append(_crease(section((f, z + dip), (b, z - dip), w, AROUND_LEG, square=2.1, x=x, step=step), z))
            rows = np.array(rows)
            hems = () if self.into_boots and bottom.ends == "long" else (len(rows) - 2,) if step == 1 else (len(light) - 1,) if bottom.ends == "short" else ()
            form.grid(f"leg{tag}", (rows if step == 1 else rows[light]) * m, region=bottom.leg, wrap=True, first=ring, flip=side > 0, chart="leg", hard_rows=hems)

    def _shanks(self) -> None:
        """Trousers from just above a coat's hem."""
        if self.bottom.skirt or self.bottom.ends == "short":
            return
        plan, light = self._leg_plan()
        rows = [r for k, r in enumerate(plan) if r[0] < self.hem + 0.13 and (self.step == 1 or k + 1 in light)]
        self.legs = [r[-1] for r in rows]
        for tag, side in ((".R", 1), (".L", -1)):
            rings = [_crease(section((f, z + dip), (b, z - dip), w, AROUND_LEG, square=2.1, x=x, step=self.step), z) for z, x, w, f, b, dip, _ in rows]
            self.form.grid(f"leg{tag}", np.array(rings) * np.array([side, 1, 1]), region=self.bottom.leg, wrap=True, flip=side > 0, chart="leg")

    def _waist(self):
        """The hips: under a hem, or closed over what is tucked into them."""
        if not self.tucked:
            return HIP_BLOCK
        return (((0.118, 0.880), (-0.112, 0.880), 0.156, 2.3, 0.0), ((0.143, 0.908), (-0.134, 0.908), 0.178, 2.3, 0.0),
                ((0.146, 0.840), (-0.140, 0.840), 0.184, 2.3, 0.0), HIP_BLOCK[2], HIP_BLOCK[3])

    def _leg_plan(self) -> tuple[list[tuple], list[int]]:
        """(z, x, half width, front, back, how much lower behind, row of the block) for each ring, and those the lighter level keeps."""
        block = [(*r, 0.0, k + 1) for k, r in enumerate(LEG_BLOCK)]
        if self.bottom.ends == "short":
            return [*block[:2], (0.575, 0.0990, 0.0900, 0.105, -0.100, 0.0, 2), (0.535, 0.0995, 0.0930, 0.109, -0.104, 0.0, 3), (0.565, 0.0990, 0.0700, 0.076, -0.074, 0.0, 2)], [0, 2, 4]
        if self.into_boots:
            return block, [0, 2, 4, 5, 6, 8]
        end = [(0.084, 0.100, 0.0720, 0.089, -0.096, 0.036, 8), (0.112, 0.100, 0.0480, 0.062, -0.062, 0.020, 8)]
        return [*block[:7], (0.260, 0.100, 0.0690, 0.074, -0.080, 0.0, 8), (0.170, 0.100, 0.0690, 0.082, -0.084, 0.012, 8), *end], [0, 2, 4, 5, 6, 8, 10]

    def _skirt(self) -> None:
        step, bottom = self.step, self.bottom
        rows = [HIP_BLOCK[0] if not self.tucked else ((0.143, 0.908), (-0.134, 0.908), 0.178, 2.3, 0.0), HIP_BLOCK[1] if not self.tucked else ((0.146, 0.840), (-0.140, 0.840), 0.184, 2.3, 0.0)]
        rows += [((f, z), (b, z), w, 2.2, 0.0) for z, w, f, b in reversed(bottom.skirt)]
        z, w, f, b = bottom.skirt[0]
        rows.append(((f - 0.012, z + 0.045), (b + 0.012, z + 0.045), w - 0.012, 2.2, 0.0))
        rings = np.array([section(f, b, w, ROUND, square=q, step=step) for f, b, w, q, _ in rows])
        if bottom.pleats and step == 1:
            fold = np.where(np.arange(ROUND) % 2, 1.0, -1.0)
            for ring, low in zip(rings[2:], [*(r[0][1] for r in rows[2:-1]), rows[-2][0][1]]):       # the lining as deep as the hem
                deep = bottom.pleats * float(ease(-low, -0.78, -0.46))
                ring[:, :2] *= (1 + deep * fold)[:, None]
        keep = slice(None) if step == 1 else [0, *range(2, len(rings) - 1, 2), len(rings) - 2]
        rings = rings[keep]
        skirt = self.form.grid("skirt", rings, region=bottom.hips, wrap=True, flip=True, hard_rows=(len(rings) - (2 if step == 1 else 1),))
        self._floor(skirt.ring(-1), bottom.hips, flip=False)

    # --- what shows where cloth stops

    def _arm(self, tag: str, side: int) -> None:
        ends = self.sleeve.rows[-2][0]
        if ends > 0.42:
            return
        form, m = self.form, np.array([side, 1, 1])
        wrist = form.grids[f"palm{tag}"].ring(0)
        half = len(wrist) // 2
        plan = [r for r in FLESH_ARM if r[0] > ends - 0.075]
        light = [k for k in range(len(plan)) if plan[k][0] in (UPPER, 0.345) or k == 0]
        rows = []
        for s, wide, deep in plan if self.step == 1 else [plan[k] for k in light]:
            ring = []
            for face in (1, -1):                                  # the palm's own way round: over the back from the thumb, home underneath
                for k in range(half):
                    q = math.pi * (k + 0.5) / half
                    ring.append(SHOULDER + ARM * s + face * (FORWARD * math.cos(q) * wide + ARM_BACK * math.sin(q) * deep))
            rows.append(_fold(np.array(ring), s, wide))
        rows.append(np.array([form.points[v] for v in wrist]) * m)
        grid = form.grid(f"bare_arm{tag}", np.array(rows) * m, region="skin", wrap=True, last=wrist, flip=side < 0, chart="bare_arm", density=1.15)
        s_of = [s for s, _ in ARM_BLOCK[:-1]]
        for (s, *_), ring in zip(plan if self.step == 1 else [plan[k] for k in light], grid.ids):
            hold(form, ring, _along_arm(float(np.interp(s, s_of, np.arange(3, 12))), tag))

    def _shin(self, tag: str, side: int) -> None:
        if self.bottom.ends == "long" and not self.bottom.skirt:
            return                               # there are trousers there
        form, m = self.form, np.array([side, 1, 1])
        starts = self.hem if self.bottom.skirt or self.long else 0.535
        plan = [(k, r) for k, r in enumerate(FLESH_LEG) if self.shoe.line - 0.075 < r[0] < starts + 0.090]
        if self.step == 2:
            plan = [(k, r) for n, (k, r) in enumerate(plan) if n == 0 or k in (3, 5, SOCK) or n == len(plan) - 1]
        rows = [_crease(section((f, z), (b, z), w, AROUND_SHIN, square=2.0, x=x, step=self.step), z) for _, (z, x, w, f, b) in plan]
        region = lambda i, j: "sock" if plan[i][0] >= SOCK - 1 else "skin"                                    # noqa: E731
        grid = form.grid(f"bare_leg{tag}", np.array(rows) * m, region=region, wrap=True, flip=side > 0, chart="bare_leg", density=0.9)
        for (_, r), ring in zip(plan, grid.ids):
            low = float(np.interp(-r[0], [-0.560, -0.498, -KNEE_Z, -0.412, -0.350], [0.02, 0.17, 0.5, 0.83, 0.98])) if 0.34 < r[0] < 0.57 else float(r[0] < 0.4)
            hold(form, ring, {b: x for b, x in (("thigh" + tag, 1 - low), ("shin" + tag, low)) if x > 0})

    # --- sewing on

    def on(self, row: float, column: float, off: float = 0.0) -> tuple[np.ndarray, list[tuple[int, float]]]:
        """A place on the trunk as it was made, by row and column of the block, ``off`` metres proud of it; and
        the points of the trunk it hangs between, with how much it owes to each."""
        ids = self.form.grids["trunk"].ids
        first = next(k for k, r in enumerate(self.rows) if r >= 2.0)
        i = float(np.interp(row, self.rows[first:], np.arange(first, len(self.rows)))) if row >= 2 else first - (2 - row) / self.step
        i = min(max(i, 0.0), len(ids) - 1 - 1e-6)
        j = (column % ROUND) / self.step
        a, b, n = int(i), int(j), ids.shape[1]
        u, v = i - a, j - b
        corners = [int(ids[a, b]), int(ids[a, (b + 1) % n]), int(ids[a + 1, (b + 1) % n]), int(ids[a + 1, b])]
        p = [self.form.points[c] for c in corners]
        shares = [(1 - u) * (1 - v), (1 - u) * v, u * v, u * (1 - v)]
        out = np.cross(p[1] + p[2] - p[0] - p[3], p[2] + p[3] - p[0] - p[1])
        out /= np.linalg.norm(out)
        return sum(s * q for s, q in zip(shares, p)) + off * out, [(c, s) for c, s in zip(corners, shares) if s > 1e-9]

    def toward(self, row: float, way: float) -> float:
        """The column that lies ``way`` radians round from the back at that row, wherever an opening has drawn it to."""
        half, square = (np.interp(row, range(len(BLOCK)), [r[k] for r in BLOCK]) for k in (2, 3))
        turned = self._turned(row, half, square)
        way %= 2 * math.pi
        return way * ROUND / (2 * math.pi) if turned is None else float(np.interp(way, [*turned, 2 * math.pi], np.arange(ROUND + 1)))

    def patch(self, part: str, places, *, region: str, flip: bool = False, **grid):
        """A grid laid on the trunk: ``places[i][j]`` is (row, column, off)."""
        spots = [[self.on(*p) for p in row] for row in places]
        made = self.form.grid(part, np.array([[p for p, _ in row] for row in spots]), region=region, flip=flip, **grid)
        for ids, row in zip(made.ids, spots):
            for v, (_, held) in zip(ids, row):
                self.sewn[int(v)] = held
        return made

    def strap(self, part: str, path, wide: float, *, region: str, off: float = 0.004, chart: str | None = None) -> None:
        """A ribbon along ``path`` (rows and columns of the trunk), ``wide`` metres across and tucked down at both edges."""
        path, off = np.array(path, float), off + 0.009 * (self.step - 1)                    # a coarser chest has sharper corners
        points = np.array([self.on(*p)[0] for p in path])
        places = []
        for k, (row, column) in enumerate(path):
            ahead = points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)]
            here, step = points[k], 0.05
            up, along = ((self.on(row + r, column + c)[0] - here) / step for r, c in ((step, 0), (0, step)))
            across = np.cross(ahead / np.linalg.norm(ahead), self.on(row, column, 1.0)[0] - here)
            rise, turn = np.linalg.lstsq(np.stack([up, along], axis=1), across * wide * 0.5, rcond=None)[0]       # so its edges follow the cloth too
            places.append([(row + a * rise, column + a * turn, o) for a, o in ((-1, -0.004), (-0.86, off), (0.86, off), (1, -0.004))])
        self.patch(part, places, region=region, chart=chart or part, density=0.9)

    # --- weights

    def weigh(self) -> None:
        self._weigh_trunk()
        self._weigh_legs()
        for v, held in self.sewn.items():
            w: dict[str, float] = {}
            for u, share in held:
                for bone, x in self.form.weights[u].items():
                    w[bone] = w.get(bone, 0.0) + share * x
            hold(self.form, [v], w)

    def _weigh_trunk(self) -> None:
        form, step = self.form, self.step
        body, collar = form.grids["trunk"], form.grids["collar"]
        trunk = {0: {"hips": 1}, 1: {"hips": 1}, 2: {"hips": 0.7, "spine": 0.3}, 3: {"hips": 0.2, "spine": 0.8},
                 4: {"spine": 0.75, "chest": 0.25}, 5: {"spine": 0.2, "chest": 0.8}}
        pins: dict[int, dict[str, float]] = {}
        for i, plan in enumerate(self.rows):
            for j in range(body.ids.shape[1]):
                v, col = int(body.ids[i, j]), j * step
                middle = min(abs(col - 12), col, 24 - col) <= 2
                tag = ".R" if col < 12 else ".L"
                if self.over.skirt and plan < 2:
                    pins[v] = hanging(form.points[v])
                elif plan in trunk:
                    pins[v] = trunk[int(plan)]
                elif plan == 10:
                    pins[v] = {"chest": 0.7, "neck": 0.3}
                elif plan == 9:
                    pins[v] = {"chest": 0.85, "neck": 0.1, "shoulder" + tag: 0.05} if middle else {"chest": 0.55, "shoulder" + tag: 0.45}
                elif middle:
                    pins[v] = {"chest": 1}
                elif plan == 8 and (col % 12) in (5, 6, 7):
                    pins[v] = {"shoulder" + tag: 0.8, "chest": 0.2}
        for i in range(1, len(collar.ids)):
            for v in collar.ring(i):
                pins[v] = {"neck": 0.65, "chest": 0.35}
        for tag in (".R", ".L"):
            sleeve = form.grids[f"sleeve{tag}"]
            for plan, ring in zip(self.arms, sleeve.ids):
                if plan >= 2:
                    for v in ring:
                        pins[int(v)] = _along_arm(plan, tag)
        spread(form, ["trunk", "collar", "sleeve.R", "sleeve.L"], pins)
        roll = lambda plan: float(np.interp(plan, (2, 3, 4, 5), (1.0, 0.7, 0.35, 0.0)))          # noqa: E731  how far the swing-only joint reaches down the arm
        for tag in (".R", ".L"):
            sleeve = form.grids[f"sleeve{tag}"]
            share_with(form, "shoulder_half" + tag, ["chest", "shoulder" + tag], "upper_arm" + tag,
                       [v for i in range(2 if step == 1 else 1) for v in sleeve.ring(i)] + [int(v) for v in body.ids.ravel()])
            bare = form.grids.get(f"bare_arm{tag}")
            share_with(form, "elbow_half" + tag, "upper_arm" + tag, "forearm" + tag,
                       [int(v) for v in sleeve.ids[3 // step:].ravel()] + ([int(v) for v in bare.ids[:-1].ravel()] if bare else []))
            reach = {int(v): roll(plan) for plan, ring in list(zip(self.arms, sleeve.ids))[2 // step:] for v in ring}
            reach |= {int(v): 1.0 for v in np.r_[body.ids.ravel(), sleeve.ids[: 2 // step].ravel()]}
            if bare:
                s_of = [s for s, _ in ARM_BLOCK[:-1]]
                along = lambda v: float((form.points[v] * (1 if tag == ".R" else -1, 1, 1) - SHOULDER) @ ARM)        # noqa: E731
                reach |= {int(v): roll(float(np.interp(along(int(v)), s_of, np.arange(3, 12)))) for v in bare.ids[:-1].ravel()}
            for v, share in reach.items():
                w = form.weights.get(v)            # None inside the armhole, where no face is
                if w and share and "upper_arm" + tag in w:
                    moved = w["upper_arm" + tag] * share
                    w["upper_arm" + tag] -= moved
                    w["upper_arm_swing" + tag] = w.get("upper_arm_swing" + tag, 0.0) + moved

    def _weigh_legs(self) -> None:
        form, step = self.form, self.step
        for part in ("skirt", "floor"):
            for v in form.grids[part].ids.ravel() if part in form.grids else ():
                hold(form, [int(v)], hanging(form.points[int(v)]))
        pins = {}
        for tag in (".R", ".L"):
            for plan, ring in zip(self.legs, form.grids[f"leg{tag}"].ids) if self.legs else ():
                if plan >= 2:
                    low = 0.0 if plan < 3 else KNEE.get(plan, 1.0)
                    for v in ring:
                        pins[int(v)] = {b: x for b, x in (("thigh" + tag, 1 - low), ("shin" + tag, low)) if x > 0}
        if "hips" in form.grids:
            hips = form.grids["hips"]
            pins |= {v: {"hips": 1} for i in range(len(hips.ids) - (2 if step == 1 else 1)) for v in hips.ring(i)}
            split = hips.ring(-1)
            for v in (split[0], split[len(split) // 2]):
                pins[v] = {"hips": 1}
            for v in set(form.grids["leg.R"].ring(0)) & set(form.grids["leg.L"].ring(0)):
                pins.setdefault(v, {"hips": 1})
            spread(form, ["hips", "leg.R", "leg.L"], pins)
        else:
            for v, w in pins.items():
                hold(form, [v], w)
        for tag in (".R", ".L"):
            share_with(form, "hip_half" + tag, "hips", "thigh" + tag)
            share_with(form, "knee_half" + tag, "thigh" + tag, "shin" + tag)


def hanging(p) -> dict[str, float]:
    """How cloth that hangs round both legs follows them: hardly at the hip, nearly all the way at a hem, each side its own leg."""
    x, _, z = p
    much = 0.92 * float(1 - ease(z, 0.56, 0.86))
    right = float(ease(x, -0.10, 0.10))
    return {b: w for b, w in (("hips", 1 - much), ("thigh.R", much * right), ("thigh.L", much * (1 - right))) if w > 1e-6}


def _along_arm(plan: float, tag: str) -> dict[str, float]:
    fore = float(np.interp(plan, (4, 5, 6, 7, 8), (0.0, 0.08, 0.5, 0.92, 1.0)))
    twist = max(0.0, min(1.0, (plan - 8) / 3.0)) * 0.8
    w = {"upper_arm" + tag: 1 - fore, "forearm" + tag: fore * (1 - twist), "forearm_twist" + tag: fore * twist}
    return {b: x for b, x in w.items() if x > 0}


def _fold(ring: np.ndarray, s: float, r: float) -> np.ndarray:
    """Rings close together inside the elbow (the front), wider outside."""
    near = s - UPPER
    return ring - ARM * (near * 0.42 * ((ring - SHOULDER) @ FORWARD / r))[:, None] if 0 < abs(near) < 0.05 else ring


def _crease(ring: np.ndarray, z: float) -> np.ndarray:
    """And the knee folds at the back."""
    near = z - KNEE_Z
    if 0 < abs(near) < 0.06:
        ring[:, 2] += near * 0.38 * ring[:, 1] / 0.085
    return ring


def _shares(rows) -> np.ndarray:
    mids = np.array([[(f[0] - b[0]) / 2, (f[1] + b[1]) / 2, w] for f, b, w, *_ in rows])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(mids, axis=0), axis=1))])
    return s / s[-1]


def neck_end(head: Head, step: int, z: float) -> np.ndarray:
    """A collar ends against the neck, whoever's that is: a thin one would leave a hole to look down."""
    return head.round(math.pi - math.tau * np.arange(0, ROUND, step) / ROUND, z, -0.0015)
