"""Clothes - what is on the shelves for the body, each a few numbers for the tailor.

Tops, things worn over them, and what goes on the legs. To add one, say how far it stands off, where it
stops and what it is made of; anything it shares with another garment is already true of it.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.parts.tailor import ARM_BLOCK, FRONT, ROUND, Bottom, Neck, Over, Sleeve, Tailor, Top, hanging
from modelgen.plan import ease, section
from modelgen.skin import hold

# --- Sleeves ----------------------------------------------------------------------------------

FITTED = ((0.150, 0.0605), (0.205, 0.0560), (0.243, 0.0540), (0.270, 0.0545), (0.297, 0.0530), (0.345, 0.0530), (0.400, 0.0515), (0.440, 0.0500),
          (0.478, 0.0470), (0.452, 0.0240))
ROLLED = ((0.150, 0.0605), (0.188, 0.0580), (0.192, 0.0655), (0.212, 0.0690), (0.234, 0.0665), (0.205, 0.0440))
SHORT = ((0.150, 0.0635), (0.178, 0.0650), (0.196, 0.0660), (0.165, 0.0460))
WIDE = tuple((s, r + 0.0085) for s, r in ARM_BLOCK[:-1]) + ((0.440, 0.0300),)

# --- Necks: (out from the neckline, how far up) -------------------------------------------------------

ROLL = ((0.015, -0.003), (0.021, 0.016), (0.017, 0.045), (0.008, 0.054), (0.000, 0.044))
CREW = ((0.003, 0.004), (-0.003, 0.013), (-0.016, 0.015))
BAND = ((-0.006, 0.007), (-0.018, 0.020), (-0.022, 0.030))
STAND = ((0.006, 0.010), (0.010, 0.052), (0.004, 0.056), (0.000, 0.030))


def fall(t: Tailor) -> None:
    """A shirt's collar: folded over its band, its two points lying on whatever is outermost there."""
    way = np.radians(np.linspace(0, 360, 17)[:: t.step])                               # from the front, round by the right
    point = np.abs(np.cos(way / 2)) ** 36                                              # 1 at the two points, 0 behind
    apart = lambda gap: math.radians(gap) + way * (1 - gap / 180)                      # noqa: E731
    row, deep, gap = (9.95, 1.75, 13) if lapels in t.over.more else (9.40, 1.35, 23)   # inside a jacket's collar, or spread
    proud = 0.0045 if lapels in t.over.more else 0.0075
    top = [np.array([section((0.066 + out, 1.318 + up), (-0.076 - out, 1.342 + up), 0.074 + out, 1, lift=0.008, turn=[math.pi - w])[0] for w in apart(2)])
           for out, up in ((-0.021, 0.026), (-0.012, 0.036))]
    lay = [[t.on(row - deep * p, t.toward(row - deep * p, math.pi - w), off) for w, p in zip(apart(gap), point)] for off in (proud, -0.0030)]
    made = t.form.grid("fall", np.array([*top, *[[p for p, _ in line] for line in lay]]), region=t.top.neck.region, density=0.9)
    for ids in made.ids[:2]:
        hold(t.form, ids, {"neck": 0.65, "chest": 0.35})
    for ids, line in zip(made.ids[2:], lay):
        for v, (_, held) in zip(ids, line):
            t.sewn[int(v)] = held


def lapels(t: Tailor) -> None:
    """A jacket's collar: up one edge of the opening, round behind the neck and down the other."""
    edge = [(6.0, 9.99), (7.0, 9.99), (8.0, 9.99), (9.0, 9.99),        # just outside the opening, where the cloth is
             (9.75, 9.7), (9.85, 8.0), (9.85, 6.0), (9.85, 4.0), (9.85, 2.0), (9.85, 0.0)]
    path = [*edge, *((r, ROUND - c) for r, c in reversed(edge[:-1]))]
    wide = np.array([0.010, 0.040, 0.058, 0.050, 0.046, 0.044, 0.042, 0.042, 0.042, 0.042])
    wide = np.concatenate([wide, wide[-2::-1]])
    if t.step == 2:
        keep = [0, 2, 4, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18]                       # at every corner the coat has behind the neck
        path, wide = [path[k] for k in keep], wide[keep]
    at = [t.on(r, c) for r, c in path]
    p = np.array([a for a, _ in at])
    rows = []
    for k, (r, c) in enumerate(path):
        out = t.on(r, c, 1.0)[0] - p[k]
        ahead = p[min(k + 1, len(p) - 1)] - p[max(k - 1, 0)]
        across = np.cross(out, ahead / np.linalg.norm(ahead))
        across = across / np.linalg.norm(across)
        away = -across if across @ (p[k] - np.array([0.0, p[k][1], 1.6])) < 0 else across           # down and out from the neck
        rows.append((k, out, away))
    grid = []
    for k, out, away in rows:
        w = wide[k]
        grid.append([p[k] - away * 0.004 - out * 0.006, p[k] + out * 0.011 - away * 0.002, p[k] + away * 0.55 * w + out * 0.013, p[k] + away * w + out * 0.007, p[k] + away * (w - 0.004) - out * 0.006])
    made = t.form.grid("lapels", np.array(grid), region="lapel", density=0.9, flip=True)
    for ids, (_, held) in zip(made.ids, at):
        for v in ids:
            t.sewn[int(v)] = held


def bib(t: Tailor) -> None:
    """The front of dungarees, and their straps over the shoulders."""
    rows = [(6.15, 2.30, -0.004), (6.05, 2.35, 0.005), (5.0, 2.55, 0.006), (4.0, 2.9, 0.006), (3.0, 3.4, 0.006), (2.0, 4.0, 0.006)]
    rows = rows if t.step == 1 else [rows[k] for k in (0, 1, 3, 5)]
    across = np.linspace(-1, 1, 9)[:: t.step]
    t.patch("bib", [[(r, FRONT + a * w, -0.004 if abs(a) == 1 else off) for a in across] for r, w, off in rows], region="denim", flip=True, density=0.9)
    for tag, s in ((".R", -1), (".L", 1)):
        path = [(5.7, 1.95), (7.0, 2.35), (8.0, 2.9), (9.0, 4.0), (9.2, 6.0), (9.0, 8.0), (8.0, 9.9), (7.0, 10.0), (6.0, 10.5), (5.0, 11.0), (4.0, 11.3), (3.0, 11.45), (2.2, 11.5)]
        t.strap(f"brace{tag}", [(r, FRONT + s * c) for r, c in path], 0.030, region="denim", off=0.0085, chart="brace")


def apron(t: Tailor) -> None:
    """A bib, a skirt to the knee, a tape round the neck and one round the waist."""
    across = np.linspace(-1, 1, 9)[:: t.step]
    sewn = [(6.45, 1.75, -0.004), (6.35, 1.8, 0.007), (6.0, 1.85, 0.009), (5.0, 2.1, 0.009), (4.0, 2.8, 0.009), (3.0, 4.3, 0.009)]
    free = [(0.850, 0.184, 0.206), (0.780, 0.188, 0.216), (0.700, 0.189, 0.218), (0.610, 0.188, 0.220), (0.520, 0.190, 0.224), (0.505, 0.190, 0.224)]
    if t.bottom.skirt:                                                                 # over a skirt it lies on that, pleats and all
        z, w, f, _ = np.array(t.bottom.skirt).T
        free = [(at, max(front, np.interp(at, z, f * 1.05) + 0.014), max(half, np.interp(at, z, w * 1.05) + 0.012)) for at, front, half in free]
    if t.step == 2:
        sewn, free = [sewn[k] for k in (0, 2, 4, 5)], [free[k] for k in (1, 3, 5)]
    spots = [[t.on(r, FRONT + a * w, -0.004 if abs(a) == 1 else off) for a in across] for r, w, off in sewn]
    side = math.radians(58 if t.bottom.skirt else 72)
    hang = [section((f - inside, z), (-f + inside, z), w - inside, 1, square=2.2, turn=math.pi + across * side) for inside, z, f, w in
            [*((0.0, *r) for r in free), *((0.004, *r) for r in reversed(free[:-1]))]]                   # down the outside, up the inside
    front = t.form.grid("apron", np.array([*[[p for p, _ in row] for row in spots], *hang]), region="apron", flip=True, density=0.9, hard_rows=(len(sewn) + len(free) - 1,), fold=len(sewn) + len(free) - 1)
    for ids, row in zip(front.ids, spots):
        for v, (_, held) in zip(ids, row):
            t.sewn[int(v)] = held
    for v in front.ids[len(sewn):].ravel():
        hold(t.form, [int(v)], hanging(t.form.points[int(v)]))
    neck = [(6.2, 1.6), (7.5, 1.9), (8.6, 2.6), (9.2, 4.4), (9.2, 6.5), (9.1, 9.0), (9.05, 12.0)]
    t.strap("tape", [(r, FRONT - c) for r, c in neck] + [(r, FRONT + c) for r, c in reversed(neck[:-1])], 0.018, region="apron", off=0.0085)
    t.strap("tie", [(3.0, FRONT + c) for c in range(4, 21)], 0.022, region="apron", off=0.0060)


# --- The shelves ----------------------------------------------------------------------------------------------

GANSEY = Top("knit", Sleeve("sleeve"), Neck("collar", ROLL), glimpse="collar")
BRETON = Top("breton", Sleeve("breton_sleeve", FITTED), Neck("breton_neck", CREW, 1.341, 0.008), swell=-0.003)
SHIRT = Top("shirt", Sleeve("shirt_sleeve", FITTED), Neck("shirt_neck", BAND, 1.350, 0.008), swell=-0.004, tucked=True, more=(fall,))
SLEEVES_UP = Top("shirt", Sleeve("shirt_sleeve", ROLLED), Neck("shirt_neck", BAND, 1.350, 0.008), swell=-0.004, tucked=True, more=(fall,))
TEE = Top("tee", Sleeve("tee", SHORT), Neck("tee", CREW, 1.341, 0.008), swell=-0.004, tucked=True)

WAISTCOAT = Over("waistcoat", swell=0.007, opening=(0.007, 0.030, 0.046, 0.054, 0.056))
JACKET = Over("jacket", swell=0.012, sleeve=Sleeve("jacket_sleeve", WIDE), opening=(0.010, 0.030, 0.044, 0.052, 0.055),
              skirt=((0.705, 0.212, 0.158, -0.162), (0.765, 0.209, 0.164, -0.160), (0.815, 0.206, 0.169, -0.159)), more=(lapels,))
OILSKIN = Over("oilcoat", swell=0.014, sleeve=Sleeve("oilcoat_sleeve", WIDE), neck=Neck("oilcoat_neck", STAND, 1.350),
               skirt=((0.440, 0.250, 0.192, -0.196), (0.530, 0.236, 0.182, -0.186), (0.620, 0.223, 0.174, -0.176), (0.710, 0.213, 0.170, -0.167), (0.790, 0.208, 0.171, -0.162)))
PINAFORE = Over("pinafore", swell=0.004, opening=(0.058, 0.061, 0.062, 0.058, 0.053),
                skirt=((0.460, 0.244, 0.186, -0.190), (0.545, 0.230, 0.174, -0.178), (0.630, 0.216, 0.164, -0.166), (0.715, 0.202, 0.156, -0.154), (0.795, 0.192, 0.154, -0.146)))
APRON = Over(more=(apron,))

TROUSERS = Bottom("canvas", "leg")
DUNGAREES = Bottom("denim", "denim_leg", bib=True, more=(bib,))
SHORTS = Bottom("shorts", "shorts", ends="short")
SKIRT = Bottom("skirt", pleats=0.045, skirt=((0.460, 0.232, 0.174, -0.178), (0.545, 0.219, 0.162, -0.166), (0.630, 0.207, 0.150, -0.155), (0.715, 0.196, 0.141, -0.147)))
