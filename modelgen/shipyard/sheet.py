"""Sheet - the one painted sheet a wooden ship wears.

Five metres square at 410 texels a metre. The wreck set the numbers: frames stood 22 inches
apart, so nine of them fill the sheet and a nail line falls on every one; hull planks were
12 inches wide and went on with a treenail and a spike at each frame, the two changing places
at the next; the pine sheathing below water was held with many small nails.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.trim import Field, Sheet, _mix, _step

FRAMES = 9                       # to the sheet: 5.0 / 9 = 0.556 m, 22 inches

SHIP = Sheet.stacked("ship", 5.0, {
    "oak": 1.2, "bottom": 0.9, "deck": 0.8, "canvas": 0.6, "once": 0.6, "red": 0.3, "black": 0.3,
    "frieze": 0.12, "spar": 0.08, "iron": 0.05, "rope": 0.025, "gilt": 0.025,
}, patches={"flag": ("once", 0.0, 0.9), "window": ("once", 0.95, 1.40), "glass": ("once", 1.45, 1.75), "grating": ("once", 1.8, 2.4),
            "lid": ("once", 2.45, 3.05), "marks": ("once", 3.1, 3.4), "stones": ("once", 3.45, 4.35), "stone": ("once", 4.40, 4.95)})


def _planks(f: Field, name: str, count: int, *, gap: float, butts: tuple[float, float]):
    """(where it is, up its own plank 0..1, metres to the nearest seam, a number for each plank)."""
    band = SHIP[name]
    here = (f.up >= band.low) & (f.up < band.high)
    deep = band.height / count
    row = np.clip(((f.up - band.low) / deep).astype(int), 0, count - 1)
    up = ((f.up - band.low) / deep) % 1.0
    seam = np.minimum(up, 1 - up) * deep
    tone = np.zeros_like(f.s)
    for k in range(count):
        n = max(1, round(f.metres / f.rng.uniform(*butts)))
        at = np.sort((np.arange(n) * FRAMES // n + f.rng.integers(0, FRAMES)) % FRAMES) * f.metres / FRAMES
        x = f.s - at[0]
        x = x % f.metres
        edges = np.concatenate([at - at[0], [f.metres]])
        for a, b in zip(edges, edges[1:]):
            on = (row == k) & (x >= a) & (x < b)
            tone[on] = f.rng.uniform()
            seam[on] = np.minimum(seam[on], np.minimum(x[on] - a, b - x[on]))
    return here, row, up, _step(seam, gap * 0.35, gap), tone


def _dots(f: Field, name: str, places, radius: float):
    """Round heads at (metres along, share of the band's height)."""
    band, out = SHIP[name], np.zeros_like(f.s)
    reach = math.ceil(radius * 1.2 / f.px) + 1
    for s, share in places:                                # each only touches the texels about it
        up = band.low + share * band.height
        rows = np.clip(np.arange(-reach, reach + 1) + int(up / f.px), 0, f.size - 1)[:, None]
        cols = (np.arange(-reach, reach + 1) + int(s / f.px))[None]
        d = np.hypot((cols + 0.5) * f.px - s, (rows + 0.5) * f.px - up)
        at = (rows, cols % f.size)
        out[at] = np.maximum(out[at], 1 - _step(d, radius * 0.75, radius * 1.15))
    return out


def _skull(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A death's head, 1 where it is white. x and y are in heads, the middle of the brow at 0, 0."""
    def ball(cx, cy, rx, ry, power=2.0):
        return (np.abs((x - cx) / rx) ** power + np.abs((y - cy) / ry) ** power) ** (1 / power)

    bone = np.minimum(ball(0, 0.10, 0.40, 0.38, 2.2), ball(0, -0.18, 0.27, 0.22, 2.6))
    bone = np.minimum(bone, ball(0, -0.44, 0.19, 0.13, 3.0))                                   # the jaw
    out = 1 - _step(bone, 0.97, 1.03)
    for side in (1, -1):
        tilt = (x - side * 0.155) * 0.95 + side * (y + 0.02) * 0.18
        out *= _step(np.hypot(tilt / 0.115, (y + 0.02) / 0.105), 0.95, 1.05)                    # eyes
        out *= _step(np.hypot((x - side * 0.035) / 0.035, (y + 0.195 - 0.4 * abs(0.035)) / 0.075), 0.9, 1.1)       # nose
    teeth = (np.abs(y + 0.385) < 0.012) & (np.abs(x) < 0.17)
    for k in np.linspace(-0.13, 0.13, 6):
        teeth |= (np.abs(x - k) < 0.007) & (np.abs(y + 0.385) < 0.055)
    out[teeth] = 0.0
    for side in (1, -1):                                                                            # bones crossed behind and below
        c, s = math.cos(side * 0.45), math.sin(side * 0.45)
        u, v = x * c + (y + 0.48) * s, -x * s + (y + 0.48) * c
        shaft = (np.abs(u) < 0.62) & (np.abs(v) < 0.050 + 0.02 * (np.abs(u) / 0.62) ** 4)
        knob = np.zeros_like(shaft)
        for end in (1, -1):
            for lobe in (1, -1):
                knob |= np.hypot(u - end * 0.63, v - lobe * 0.055) < 0.072
        clear = _step(np.minimum(bone, 9), 1.03, 1.16)
        out = np.maximum(out, (shaft | knob) * clear)
    return out


def paint_ship(size: int = 2048, seed: int = 1717) -> dict[str, np.ndarray]:
    """The sheet as ``basecolor``, ``normal`` and ``orm``, each (size, size, 3), rows going up."""
    f = Field(size, seed, SHIP.metres)
    shape = (size, size)
    height, rough, metal, color = np.zeros(shape), np.full(shape, 0.8), np.zeros(shape), np.zeros((*shape, 3))
    grain = f.noise(0.03, 0.005, stretch=26.0, slope=0.4)
    figure = f.noise(0.10, 0.012, stretch=11.0, slope=0.8)
    broad, fine, weather = f.noise(1.6, 0.12), f.noise(0.02, 0.006, slope=0.2), f.noise(0.5, 0.03, stretch=3.0)
    space = f.metres / FRAMES

    def put(here, c, h, r, m=0.0):
        color[here] = np.clip(c, 0, 1)[here]
        height[here] = np.broadcast_to(h, shape)[here]
        rough[here] = np.broadcast_to(r, shape)[here]
        metal[here] = np.broadcast_to(m, shape)[here]

    def wood(base, tone, swing=0.35):
        return np.ones((*shape, 3)) * base * (0.62 + 0.45 * figure + 0.28 * (grain - 0.5) + swing * (tone - 0.5) + 0.35 * (broad - 0.5))[..., None]

    def nailed(name, planks, *, treenail, spike):
        """One of each to a plank and a frame, the two changing places at the next frame."""
        pegs, spikes = [], []
        for k in range(FRAMES):
            for p in range(planks):
                one, two = (p + 0.28) / planks, (p + 0.72) / planks
                if k % 2:
                    one, two = two, one
                pegs.append(((k + 0.5) * space, one))
                spikes.append(((k + 0.5) * space, two))
        return _dots(f, name, pegs, treenail), _dots(f, name, spikes, spike)

    # Topsides: oak, oiled, greying where the weather gets it.
    here, _row, up, plank, tone = _planks(f, "oak", 4, gap=0.011, butts=(3.0, 5.0))
    peg, spike = nailed("oak", 4, treenail=0.017, spike=0.012)
    c = wood((0.245, 0.140, 0.062), tone)
    c = _mix(c, (0.205, 0.165, 0.120), _step(weather, 0.50, 0.78) * 0.55)
    c = _mix(c, (0.300, 0.200, 0.105), peg * 0.7)
    streak = f.blur(spike, 0.02)
    c = _mix(c, (0.045, 0.026, 0.018), np.clip(spike * 0.85 + streak * 0.7, 0, 0.9))
    c = _mix(np.ones_like(c) * (0.018, 0.014, 0.011), c, plank)
    put(here, c, 0.006 * plank + 0.0016 * grain - 0.002 * spike + 0.001 * peg, 0.60 + 0.22 * weather)

    # Below water: pine sheathing payed with tallow and sulphur, and what has grown on it.
    here, _row, up, plank, tone = _planks(f, "bottom", 3, gap=0.012, butts=(2.2, 3.4))
    nails = _dots(f, "bottom", [((k + e) * space, (p + q) / 3) for k in range(FRAMES) for e in (0.25, 0.75) for p in range(3) for q in (0.18, 0.5, 0.82)], 0.009)
    c = wood((0.400, 0.365, 0.265), tone, 0.18) * 1.05
    slime = _step(broad * 0.6 + weather * 0.4, 0.46, 0.66)
    c = _mix(c, (0.120, 0.135, 0.065), slime * 0.62)
    c = _mix(c, (0.150, 0.075, 0.035), np.clip(nails * 0.8 + f.blur(nails, 0.02) * 1.2, 0, 0.8))
    barnacle = _step(f.noise(0.03, 0.012, slope=0.1), 0.80, 0.86) * _step(broad, 0.5, 0.7)
    c = _mix(c, (0.46, 0.44, 0.38), barnacle * 0.8)
    c = _mix(np.ones_like(c) * (0.035, 0.032, 0.022), c, plank)
    put(here, c, 0.004 * plank + 0.004 * barnacle + 0.001 * grain, 0.74 + 0.1 * slime)

    # Decks: pine, scrubbed pale, payed with pitch.
    here, _row, up, plank, tone = _planks(f, "deck", 4, gap=0.009, butts=(3.5, 5.0))
    peg = _dots(f, "deck", [((k + 0.5) * space, (p + q) / 4) for k in range(FRAMES) for p in range(4) for q in (0.25, 0.75)], 0.010)
    c = wood((0.375, 0.300, 0.205), tone, 0.28)
    c = _mix(c, (0.200, 0.150, 0.100), _step(broad, 0.55, 0.80) * 0.5)
    c = _mix(c, (0.23, 0.165, 0.10), peg * 0.7)
    c = _mix(np.ones_like(c) * (0.016, 0.014, 0.013), c, plank)
    put(here, c, 0.003 * plank + 0.0012 * grain, 0.72 + 0.14 * (1 - figure))

    # Canvas: one cloth wide, sewn to the next with a double seam.
    band = SHIP["canvas"]
    here = (f.up >= band.low) & (f.up < band.high)
    edge = np.minimum(f.up - band.low, band.high - f.up)
    weave = 0.5 + 0.25 * np.sin(f.s * math.tau / 0.0098) + 0.25 * np.sin(f.up * math.tau / 0.0098)
    seam = 1 - _step(edge, 0.016, 0.022)
    stitch = (np.abs(edge - 0.018) < 0.0035) & ((f.s % 0.025) < 0.014)
    c = np.ones((*shape, 3)) * (0.690, 0.640, 0.525) * (0.84 + 0.16 * weave + 0.26 * (broad - 0.5) + 0.14 * (weather - 0.5))[..., None]
    c = _mix(c, (0.330, 0.270, 0.180), _step(f.noise(0.9, 0.09), 0.60, 0.95) * 0.22)
    c = _mix(c, (0.460, 0.400, 0.300), seam * 0.55)
    c = _mix(c, (0.240, 0.195, 0.135), stitch * 0.8)
    put(here, c, 0.0012 * seam + 0.0004 * weave, 0.93)

    # Paint: red where blood and powder would show, and black for the wales and the ironwork.
    here, _row, up, plank, tone = _planks(f, "red", 2, gap=0.007, butts=(2.5, 4.0))
    worn = _step(f.noise(0.25, 0.012, stretch=3.0, slope=1.1), 0.68, 0.80)
    c = np.ones((*shape, 3)) * (0.235, 0.032, 0.022) * (0.80 + 0.35 * grain + 0.4 * (broad - 0.5) + 0.2 * (tone - 0.5))[..., None]
    c = _mix(c, wood((0.270, 0.170, 0.090), tone), worn * 0.75)
    c = _mix(np.ones_like(c) * (0.030, 0.010, 0.008), c, plank)
    put(here, c, 0.003 * plank + 0.0008 * grain - 0.0006 * worn, 0.60 + 0.2 * worn)

    band = SHIP["black"]
    here = (f.up >= band.low) & (f.up < band.high)
    edge = np.minimum(f.up - band.low, band.high - f.up)
    c = np.ones((*shape, 3)) * (0.026, 0.023, 0.021) * (0.7 + 0.6 * figure + 0.4 * (broad - 0.5))[..., None]
    c = _mix(c, (0.105, 0.080, 0.058), _step(weather, 0.62, 0.84) * 0.55)
    bolts = _dots(f, "black", [((k + 0.5) * space, q) for k in range(FRAMES) for q in (0.27, 0.73)], 0.018)
    c = _mix(c, (0.075, 0.038, 0.022), bolts * 0.7)
    put(here, c, 0.0018 * grain + 0.003 * bolts - 0.004 * (1 - _step(edge, 0.002, 0.010)), 0.46 + 0.28 * weather)

    # The frieze: gold leaf on blue, a vine that runs the length of her.
    band = SHIP["frieze"]
    here = (f.up >= band.low) & (f.up < band.high)
    v = (f.up - band.low) / band.height
    wave = 0.5 + 0.20 * np.sin(f.s * math.tau / 0.5)
    vine = np.abs(v - wave) < 0.055
    for k in range(20):
        at, over = (k + 0.5) * 0.25, 1 if k % 2 == 0 else -1
        ds = (f.s - at + 2.5) % 5.0 - 2.5
        curl = np.hypot(ds / band.height, v - (0.5 - over * 0.10))
        vine |= (np.abs(curl - 0.20) < 0.05) | (curl < 0.075)
        leaf = np.abs(ds / band.height - 0.45) / 0.30 + np.abs(v - 0.5 - over * 0.02) / 0.11 < 1
        vine |= leaf
    line = (np.minimum(v, 1 - v) < 0.085)
    gold = f.blur((vine | line).astype(float), 0.0018)
    dull = 0.72 + 0.4 * (fine - 0.5) + 0.5 * (broad - 0.5)
    c = _mix(np.ones((*shape, 3)) * (0.018, 0.038, 0.085) * (0.8 + 0.5 * broad)[..., None], np.array([0.62, 0.40, 0.13]), 0 * gold)
    c = _mix(c, (0.62, 0.40, 0.13), gold * np.clip(dull, 0, 1))
    put(here, c, 0.004 * gold, 0.62 - 0.22 * gold, 0.85 * gold * np.clip(dull, 0, 1))

    band = SHIP["spar"]
    here = (f.up >= band.low) & (f.up < band.high)
    shake = _step(f.noise(0.05, 0.005, stretch=40.0, slope=0.5), 0.74, 0.84)
    c = np.ones((*shape, 3)) * (0.330, 0.205, 0.095) * (0.62 + 0.6 * figure + 0.2 * (grain - 0.5) + 0.3 * (broad - 0.5))[..., None]
    c = _mix(c, (0.070, 0.045, 0.028), shake * 0.7)
    put(here, c, 0.001 * grain - 0.002 * shake, 0.50 + 0.2 * figure)

    band = SHIP["iron"]
    here = (f.up >= band.low) & (f.up < band.high)
    rust = _step(0.55 * broad + 0.45 * weather, 0.50, 0.68)
    c = _mix(np.ones((*shape, 3)) * (0.040, 0.040, 0.042), (0.150, 0.062, 0.028), rust * (0.35 + 0.4 * fine))
    put(here, c, 0.0010 * rust * fine, 0.48 + 0.32 * rust, 0.55 * (1 - rust))

    band = SHIP["rope"]
    here = (f.up >= band.low) & (f.up < band.high)
    lay = 0.5 + 0.5 * np.cos(((f.s / 0.05) + 3 * (f.up - band.low) / band.height) * math.tau)
    c = np.ones((*shape, 3)) * (0.120, 0.088, 0.056) * (0.35 + 0.85 * lay + 0.4 * (broad - 0.5))[..., None]
    put(here, c, 0.003 * lay, 0.88)

    band = SHIP["gilt"]
    here = (f.up >= band.low) & (f.up < band.high)
    c = np.ones((*shape, 3)) * (0.66, 0.44, 0.15) * (0.75 + 0.5 * (broad - 0.5) + 0.3 * (fine - 0.5))[..., None]
    put(here, c, 0.0006 * fine, 0.38 + 0.2 * broad, 0.9)

    _once(f, put, dict(grain=grain, figure=figure, broad=broad, fine=fine, weather=weather, weave=weave))

    shade = np.clip(1.0 - np.maximum(f.blur(height, 0.012) - height, 0) * 160.0, 0.30, 1.0)
    color = np.clip(color * (0.45 + 0.55 * shade)[..., None], 0, 1)
    srgb = np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)
    return {"basecolor": srgb, "normal": f.normal(height), "orm": np.stack([shade, np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], axis=-1)}


def _once(f: Field, put, n: dict) -> None:
    """The pictures that are there once."""
    band, shape = SHIP["once"], f.s.shape
    row = (f.up >= band.low) & (f.up < band.high)
    v = (f.up - band.low) / band.height
    put(row, np.ones((*shape, 3)) * (0.05, 0.04, 0.03), 0.0, 0.8)

    def patch(name):
        _, a, b = SHIP.patches[name]
        return row & (f.s >= a - 0.02) & (f.s < b + 0.02), (f.s - a) / (b - a)

    here, u = patch("flag")
    head = _skull((u - 0.5) * 1.5 * 1.52, (v - 0.61) * 1.52)
    head = f.blur(head, 0.0022)
    c = np.ones((*shape, 3)) * (0.014, 0.013, 0.015) * (0.8 + 0.5 * n["broad"])[..., None]
    c = _mix(c, (0.075, 0.066, 0.056), _step(n["weather"], 0.60, 0.9) * 0.4)
    c = _mix(c, np.array([0.60, 0.555, 0.455]), head * (0.80 + 0.35 * (n["broad"] - 0.5)))
    put(here, c, 0.0010 * head + 0.0004 * n["weave"], 0.92)

    def leaded(name, wide, high, frame):
        here, u = patch(name)
        x, y = u * wide, v * high
        off = np.minimum(np.abs(x - np.round(x)), np.abs(y - np.round(y)))
        bar = 1 - _step(off, 0.035, 0.06)
        rim = 1 - _step(np.minimum(np.minimum(u, 1 - u) * wide, np.minimum(v, 1 - v) * high), frame, frame + 0.03)
        pane = f.rng.uniform(0, 1, (int(high) + 2, int(wide) + 2))[np.clip(np.floor(y).astype(int), 0, int(high)), np.clip(np.floor(x).astype(int), 0, int(wide))]
        glass = np.ones((*shape, 3)) * (0.030, 0.050, 0.052) * (0.6 + 1.2 * pane)[..., None]
        glass = _mix(glass, (0.20, 0.17, 0.10), _step(pane, 0.72, 0.95) * 0.35)
        c = _mix(glass, (0.30, 0.215, 0.10), bar)
        c = _mix(c, (0.44, 0.31, 0.12), rim)
        solid = np.maximum(bar, rim)
        put(here, c, 0.006 * solid + 0.0012 * (1 - solid) * n["broad"], 0.10 + 0.45 * solid + 0.08 * pane)

    leaded("window", 3, 5, 0.14)
    leaded("glass", 2, 4, 0.10)

    here, u = patch("grating")
    x, y = u * 8, v * 8
    hole = _step(np.minimum(np.abs(x - np.round(x)), np.abs(y - np.round(y))), 0.20, 0.25)
    c = np.ones((*shape, 3)) * (0.29, 0.195, 0.105) * (0.65 + 0.6 * n["figure"])[..., None]
    put(here, _mix(c, (0.004, 0.004, 0.004), hole), 0.012 * (1 - hole), 0.75)

    # A lid: two boards one way, red within; the outside is planked like the side it closes.
    here, u = patch("lid")
    seam = _step(np.abs(v - 0.5), 0.008, 0.02)
    c = np.ones((*shape, 3)) * (0.235, 0.032, 0.022) * (0.75 + 0.5 * n["grain"])[..., None]
    strap = (np.minimum(np.abs(u - 0.24), np.abs(u - 0.76)) < 0.045)
    c = _mix(_mix(np.ones_like(c) * 0.01, c, seam), (0.035, 0.034, 0.035), strap)
    put(here, c, 0.004 * seam + 0.006 * strap, 0.6)

    # Draught marks: lead numerals nailed to the sternpost, VI and its neighbours, a foot apart.
    here, u = patch("marks")
    put(here, np.ones((*shape, 3)) * (0.10, 0.075, 0.05), 0.001 * n["grain"], 0.8)
    lead = np.zeros(shape, bool)
    for k, word in enumerate(("IV", "V", "VI", "VII", "VIII")):
        y = (v * 5 - k - 0.5) / 0.30
        wide = sum(0.42 if ch == "I" else 1.0 for ch in word)
        x0 = -wide / 2
        for ch in word:
            step = 0.42 if ch == "I" else 1.0
            x = (u - 0.5) * 5.2 - x0 - step / 2
            stroke = np.abs(x) < 0.09 if ch == "I" else np.abs(np.abs(x) - 0.20 * (y + 1)) < 0.09
            lead |= stroke & (np.abs(y) < 1)
            x0 += step
    put(here & lead, np.ones((*shape, 3)) * (0.33, 0.335, 0.34), 0.003, 0.55, 0.4)

    # Ballast: river stones, as they lay on the wreck.
    here, u = patch("stones")
    count = 90
    at = f.rng.uniform(0, 1, (count, 2))                       # round the edges, so that it tiles both ways
    round_ = lambda d: np.abs((d + 0.5) % 1.0 - 0.5)            # noqa: E731
    near, second, which = np.full(shape, 9.0), np.full(shape, 9.0), np.zeros(shape, int)
    for k, (a, b) in enumerate(at):
        d = np.where(here, np.hypot(round_(u - a) * 1.5, round_(v - b)), 9.0)
        second = np.where(d < near, near, np.minimum(second, d))
        which = np.where(d < near, k, which)
        near = np.minimum(near, d)
    swell = _step(second - near, 0.004, 0.05)
    tone = f.rng.uniform(0.6, 1.3, count)[which]
    c = np.ones((*shape, 3)) * (0.20, 0.185, 0.165) * (tone * (0.7 + 0.6 * n["fine"]))[..., None]
    put(here, _mix(np.ones((*shape, 3)) * 0.01, c, swell), 0.025 * swell, 0.85)
    here, _u = patch("stone")                                  # and the skin of one
    put(here, np.ones((*shape, 3)) * (0.215, 0.200, 0.178) * (0.55 + 0.5 * n["fine"] + 0.5 * n["broad"])[..., None], 0.002 * n["fine"], 0.85)
