"""Trim - one repeating sheet that a whole kit wears.

A kit is not unwrapped piece by piece. Its texture is a stack of horizontal *bands*
(rubble, paving, coping, timber, iron), each repeating along its length, and every
face is laid on a band at true size. A new piece costs triangles and no texture, and
two pieces set side by side carry on each other's stones.

The sheet is painted here as fields, in metres, on a square that wraps: a height
first, then colour, roughness and shadow read from it. Bands run left to right;
``s`` is metres along a band and ``t`` metres up from its lower edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modelgen.form import Form, FormError, Layout

SHEET = 2.0            # metres of surface the sheet covers, each way


@dataclass(frozen=True)
class Band:
    name: str
    low: float         # metres up the sheet
    high: float

    @property
    def height(self) -> float:
        return self.high - self.low


BANDS = {b.name: b for b in (Band("rubble", 0.0, 1.0), Band("setts", 1.0, 1.5), Band("coping", 1.5, 1.8),
                             Band("timber", 1.8, 1.92), Band("iron", 1.92, 2.0))}

# Every form that wears the sheet has this layout: UVs are already where they belong.
SHEET_LAYOUT = Layout({"trim": (0.0, 0.0, 1.0, 1.0, False)}, 1024, 512.0, 1.0)


@dataclass(frozen=True)
class Sheet:
    """A sheet of bands: how much surface it covers and what lies where. ``patches`` are
    pictures that are there once (a flag, a window): (s from, s to) on a band of its own."""

    name: str
    metres: float
    bands: dict[str, Band]
    patches: dict[str, tuple[str, float, float]] = field(default_factory=dict)

    @classmethod
    def stacked(cls, name: str, metres: float, heights: dict[str, float], patches=None) -> "Sheet":
        """Bands one above the other, from the bottom. They have to fill the sheet."""
        if abs(sum(heights.values()) - metres) > 1e-6:
            raise ValueError(f"{name}: the bands fill {sum(heights.values()):g} of {metres:g} m")
        low, bands = 0.0, {}
        for band, h in heights.items():
            bands[band] = Band(band, low, low + h)
            low += h
        return cls(name, metres, bands, patches or {})

    def __getitem__(self, band: str) -> Band:
        return self.bands[band]


HARBOUR = Sheet("harbour", SHEET, BANDS)


def quad(form: Form, part: str, band: str, points, st, *, hard: bool = True, sheet: Sheet = HARBOUR) -> None:
    """One face on a band: four points anticlockwise from outside, and where each
    lies on the band in metres."""
    b, full = sheet[band], sheet.metres
    st = np.asarray(st, float)
    if st[:, 1].min() < -1e-6 or st[:, 1].max() > b.height + 1e-6:
        raise FormError(f"{part}: {st[:, 1].max():.3f} m is off the {band} band ({b.height:g} m)")
    form.chart("trim", full, full)
    ids = [form.point(p, part) for p in points]
    form.face(ids, part, "trim", "trim", [(s / full, (b.low + t) / full) for s, t in st])
    if hard:
        form.harden(ids)


def wall(form: Form, part: str, band: str, a, b, bottom: float, top: float, *, batter: float = 0.0, s: float = 0.0) -> None:
    """An upright face from ``a`` to ``b`` (x, y), seen from the right of that line. It
    is cut wherever the band runs out and starts again; ``batter`` leans the foot out by
    this many metres a metre. The band's top is always at the face's top."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    run = float(np.linalg.norm(b - a))
    along = (b - a) / run
    out = np.array([along[1], -along[0]])
    full = BANDS[band].height
    z = top
    while z > bottom + 1e-9:
        low = max(bottom, z - full)
        at = lambda p, h: (*(p + out * batter * (top - h)), h)                        # noqa: E731
        quad(form, part, band, [at(a, low), at(b, low), at(b, z), at(a, z)],
             [(s, full - (z - low)), (s + run, full - (z - low)), (s + run, full), (s, full)])
        z = low


def paving(form: Form, part: str, band: str, x, y, z: float) -> None:
    """A level face over ``x`` = (from, to), ``y`` = (from, to), in strips the band's
    height deep. It is laid from ``y[0]``."""
    full, at = BANDS[band].height, y[0]
    while at < y[1] - 1e-9:
        to = min(y[1], at + full)
        quad(form, part, band, [(x[0], at, z), (x[1], at, z), (x[1], to, z), (x[0], to, z)],
             [(x[0], 0.0), (x[1], 0.0), (x[1], to - at), (x[0], to - at)])
        at = to


def beam(form: Form, part: str, band: str, a, b, size: float, *, up=(0, 0, 1)) -> None:
    """A square timber from ``a`` to ``b``, ends closed."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    run = float(np.linalg.norm(d))
    d /= run
    side = np.cross(d, up if abs(d @ np.asarray(up, float)) < 0.95 else (0, 1, 0))
    side /= np.linalg.norm(side)
    over, h = np.cross(side, d), size / 2
    corners = [side * h * i + over * h * j for i, j in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
    for k in range(4):
        p, q = corners[k], corners[(k + 1) % 4]
        quad(form, part, band, [a + p, b + p, b + q, a + q], [(0.37 * k, 0), (0.37 * k + run, 0), (0.37 * k + run, size), (0.37 * k, size)])
    for end, ring in ((a, corners), (b, corners[::-1])):
        quad(form, part, band, [end + c for c in ring], [(0, 0), (size, 0), (size, size), (0, size)])


def turned(form: Form, part: str, band: str, profile, sides: int, *, center=(0, 0, 0)) -> None:
    """A turned part, smooth round: ``profile`` is (radius, height) going up the outside."""
    b, center = BANDS[band], np.asarray(center, float)
    angle = np.arange(sides) * math.tau / sides
    form.chart("trim", SHEET, SHEET)
    rings = [[form.point(center + (r * math.cos(q), r * math.sin(q), z), part) for q in angle] if r > 1e-6
             else [form.point(center + (0, 0, z), part)] * sides for r, z in profile]
    widest = max(r for r, _ in profile)
    for (r0, z0), (r1, z1), low, high in zip(profile, profile[1:], rings, rings[1:]):
        rise = min(math.hypot(r1 - r0, z1 - z0), b.height)
        for j in range(sides):
            k = (j + 1) % sides
            s0, s1 = widest * math.tau * j / sides, widest * math.tau * (j + 1) / sides
            ids = [low[j], low[k], high[k], high[j]]
            uv = [(s0, 0), (s1, 0), (s1, rise), (s0, rise)]
            keep = [i for i in range(4) if ids[i] != ids[i - 1]]
            form.face([ids[i] for i in keep], part, "trim", "trim", [(uv[i][0] / SHEET, (b.low + uv[i][1]) / SHEET) for i in keep])


# --- Painting the sheet --------------------------------------------------------------------


class Field:
    """Numbers on a square sheet that wraps both ways, rows going up."""

    def __init__(self, size: int, seed: int = 7, metres: float = SHEET):
        self.size, self.metres, self.px = size, metres, metres / size
        self.rng = np.random.default_rng(seed)
        axis = (np.arange(size) + 0.5) * self.px
        self.s, self.up = np.meshgrid(axis, axis)
        f = np.fft.fftfreq(size, self.px)
        self.freq = np.hypot(*np.meshgrid(f, f))

    def noise(self, coarse: float, fine: float, *, stretch: float = 1.0, slope: float = 1.0) -> np.ndarray:
        """Cloudy 0..1 variation with features from ``coarse`` down to ``fine`` metres;
        ``stretch`` draws it out along the band."""
        f = np.fft.fftfreq(self.size, self.px)
        fs, fu = np.meshgrid(f * stretch, f)
        freq = np.hypot(fs, fu)
        gain = np.where((freq >= 0.5 / coarse) & (freq <= 1.0 / fine), np.maximum(freq, 1e-6) ** -slope, 0.0)
        out = np.fft.ifft2(np.fft.fft2(self.rng.standard_normal((self.size,) * 2)) * gain).real
        return np.clip(0.5 + 0.22 * out / max(out.std(), 1e-12), 0, 1)

    def blur(self, value: np.ndarray, radius: float) -> np.ndarray:
        return np.fft.ifft2(np.fft.fft2(value) * np.exp(-2 * (math.pi * radius * self.freq) ** 2)).real

    def normal(self, height: np.ndarray) -> np.ndarray:
        """Tangent-space normals (+Y up) of a height in metres, as 0..1 colours."""
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * self.px)
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * self.px)
        n = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def _step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def masonry(field: Field, band: Band, courses, stone, *, joint: float, bevel: float, wander: float) -> dict[str, np.ndarray]:
    """Lay a band in courses. ``courses`` are heights that fill the band, ``stone`` the
    (shortest, longest) length. Returns ``inside`` (0 in the joint, 1 on the face) and a
    random ``tone`` and ``tilt`` for each stone."""
    if abs(sum(courses) - band.height) > 1e-6:
        raise ValueError(f"{band.name}: courses fill {sum(courses):g} of {band.height:g} m")
    rng = field.rng
    # The joints wobble along the band, but never leave it: the edges must meet themselves.
    room = np.clip(np.minimum(field.up - band.low, band.high - field.up) / 0.05, 0, 1)
    s = field.s + wander * (field.noise(0.3, 0.05) - 0.5) * 2
    up = field.up + wander * (field.noise(0.3, 0.05) - 0.5) * 2 * room
    out = {k: np.zeros_like(s) for k in ("inside", "tone", "tilt", "warm")}
    z = band.low
    for n, h in enumerate(courses):
        count = max(2, round(field.metres / rng.uniform(*stone)))
        lengths = rng.uniform(*stone, size=count)
        edges = np.concatenate([[0], np.cumsum(lengths / lengths.sum() * field.metres)]) + rng.uniform(0, stone[1])
        first = up >= z if n else field.up >= band.low
        last = up < z + h if n < len(courses) - 1 else field.up < band.high
        row = first & last
        x = (s - edges[0]) % field.metres + edges[0]
        for a, b in zip(edges, edges[1:]):
            here = row & (x >= a) & (x < b)
            dx = np.minimum(x - a, b - x)[here] - joint / 2
            dy = np.minimum(up - z, z + h - up)[here] - joint / 2
            r = bevel * 1.6
            d = r - np.hypot(np.maximum(r - dx, 0), np.maximum(r - dy, 0))
            out["inside"][here] = _step(d, 0, bevel)
            lean = rng.uniform(-1, 1, 2)
            out["tilt"][here] = lean[0] * ((x[here] - a) / (b - a) - 0.5) + lean[1] * ((up[here] - z) / h - 0.5)
            out["tone"][here] = rng.uniform()
            out["warm"][here] = rng.uniform()
        z += h
    return out


def _mix(a, b, t):
    return a + (np.asarray(b) - a) * t[..., None]


def paint_harbour(size: int = 1024, seed: int = 7) -> dict[str, np.ndarray]:
    """The harbour sheet: granite, sea-worn, with tarred timber and iron. Returns
    ``basecolor``, ``normal`` and ``orm``, each (size, size, 3), rows going up."""
    f = Field(size, seed)
    shape = (size, size)
    height, rough = np.zeros(shape), np.full(shape, 0.85)
    color, metal = np.zeros((*shape, 3)), np.zeros(shape)
    grain, broad, fine = f.noise(0.05, 0.006, slope=0.6), f.noise(0.9, 0.08), f.noise(0.012, 0.004, slope=0.2)
    lichen = _step(f.noise(0.22, 0.012, slope=1.2), 0.70, 0.80)

    def stones(name, courses, stone, joint, bevel, wander, base, warm, depth, swing):
        band = BANDS[name]
        here = (f.up >= band.low) & (f.up < band.high)
        m = masonry(f, band, courses, stone, joint=joint, bevel=bevel, wander=wander)
        face = m["inside"]
        h = depth * face + face * (0.35 * depth * m["tilt"] + 0.30 * depth * (grain - 0.5) + 0.10 * depth * (m["tone"] - 0.5))
        c = np.ones((*shape, 3)) * base
        c = _mix(c, warm, m["warm"] ** 2 * 0.8)
        c = c * (1 + swing * (m["tone"] - 0.5) + 0.35 * (grain - 0.5) + 0.35 * (broad - 0.5) + 0.25 * (fine - 0.5))[..., None]
        mortar = np.array([0.105, 0.100, 0.085]) * (0.7 + 0.6 * broad)[..., None]
        c = _mix(mortar, c, face)
        return here, m, face, h, c

    here, m, face, h, c = stones("rubble", (0.23, 0.16, 0.25, 0.17, 0.19), (0.20, 0.52), 0.016, 0.022, 0.012,
                                 (0.190, 0.200, 0.205), (0.270, 0.215, 0.155), 0.020, 0.75)
    c = _mix(c, (0.46, 0.36, 0.12), lichen * face * 0.55)
    moss = (1 - face) * _step(broad, 0.45, 0.65) + 0.35 * _step(broad * grain, 0.36, 0.5)
    c = _mix(c, (0.060, 0.085, 0.030), np.clip(moss, 0, 1) * 0.8)
    height, color, rough = np.where(here, h, height), np.where(here[..., None], c, color), np.where(here, 0.80 + 0.12 * grain, rough)

    here, m, face, h, c = stones("setts", (0.125,) * 4, (0.15, 0.24), 0.008, 0.020, 0.006, (0.130, 0.135, 0.145), (0.190, 0.160, 0.130), 0.013, 0.65)
    worn = face * _step(h / 0.013, 0.75, 1.05)
    c = c * (1 + 0.45 * worn)[..., None]
    c = _mix(c, (0.055, 0.070, 0.032), (1 - face) * _step(broad, 0.5, 0.7) * 0.7)
    height, color = np.where(here, h, height), np.where(here[..., None], c, color)
    rough = np.where(here, 0.78 - 0.30 * worn + 0.10 * (grain - 0.5), rough)

    here, m, face, h, c = stones("coping", (0.30,), (0.55, 0.85), 0.010, 0.014, 0.003, (0.285, 0.285, 0.270), (0.330, 0.285, 0.215), 0.010, 0.35)
    c = _mix(c, (0.50, 0.40, 0.15), lichen * face * 0.7)
    height, color, rough = np.where(here, h, height), np.where(here[..., None], c, color), np.where(here, 0.74 + 0.12 * grain, rough)

    # Tarred timber: grain drawn along the band, split here and there, bare where it rubs.
    band = BANDS["timber"]
    here = (f.up >= band.low) & (f.up < band.high)
    wood = f.noise(0.05, 0.004, stretch=14.0, slope=0.5)
    split = _step(f.noise(0.04, 0.006, stretch=22.0, slope=0.6), 0.76, 0.84)
    c = np.array([0.062, 0.043, 0.030]) * (0.45 + 1.2 * wood)[..., None]
    c = _mix(c, (0.215, 0.165, 0.115), _step(broad + 0.5 * (wood - 0.5), 0.56, 0.72) * 0.75)
    c = c * (1 - 0.8 * split)[..., None]
    height = np.where(here, 0.004 * wood - 0.006 * split, height)
    color, rough = np.where(here[..., None], c, color), np.where(here, 0.62 + 0.25 * wood, rough)

    # Iron: painted black, rusting through, polished by rope.
    band = BANDS["iron"]
    here = (f.up >= band.low) & (f.up < band.high)
    rust = _step(0.6 * broad + 0.4 * grain, 0.47, 0.60)
    c = _mix(np.ones((*shape, 3)) * (0.028, 0.029, 0.031), (0.205, 0.080, 0.032), rust * (0.55 + 0.45 * fine))
    height = np.where(here, 0.0022 * rust * grain, height)
    color, rough, metal = np.where(here[..., None], c, color), np.where(here, 0.42 + 0.45 * rust, rough), np.where(here, 0.6 * (1 - rust), metal)

    shade = np.clip(1.0 - np.maximum(f.blur(height, 0.016) - height, 0) * 95.0, 0.25, 1.0)
    color = np.clip(color * (0.30 + 0.70 * shade)[..., None], 0, 1)
    srgb = np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)
    return {"basecolor": srgb, "normal": f.normal(height), "orm": np.stack([shade, np.clip(rough, 0.05, 1), metal], axis=-1)}


def write_sheet(maps: dict[str, np.ndarray], folder: str | Path, name: str):
    """Save the maps as PNGs and return them as an :class:`modelgen.bake.Atlas`."""
    import bpy

    from modelgen.bake import Atlas

    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, pixels in maps.items():
        size = pixels.shape[0]
        image = bpy.data.images.new(f"{name}_{label}", size, size, alpha=False, is_data=label != "basecolor")
        image.pixels.foreach_set(np.concatenate([pixels, np.ones((size, size, 1))], axis=-1).astype(np.float32).ravel())
        paths[label] = folder / f"{name}_{label}.png"
        image.filepath_raw, image.file_format = str(paths[label]), "PNG"
        image.save()
        bpy.data.images.remove(image)
    return Atlas(paths["basecolor"], paths["normal"], paths["orm"], size)
