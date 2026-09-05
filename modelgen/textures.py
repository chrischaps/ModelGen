"""Texture painters — the graphic content of the Opsroom's screens and boards.

Each ``make_<key>_texture`` deterministically paints a float32 RGBA array with
numpy (Blender ships numpy but not Pillow) and writes a PNG via
:func:`modelgen.sheet.save_png`. The panels UV-map these onto their screen faces
through ``Screen_<key>`` materials, which a game runtime can later swap for live
render targets — so every texture here is just the static stand-in for a feed.

Arrays follow the sheet.py convention: row 0 at the top, values in 0..1.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from modelgen.sheet import save_png

# Graphic palette (screen-space colors, deliberately a touch brighter than the
# material palette so the emissive surfaces read against the dark room).
INK_BLACK = (0.04, 0.04, 0.05, 1.0)
CREAM = (0.90, 0.87, 0.79, 1.0)
PALE = (0.86, 0.87, 0.83, 1.0)
ORANGE = (0.80, 0.33, 0.10, 1.0)
RED = (0.75, 0.12, 0.08, 1.0)
GREEN = (0.25, 0.75, 0.35, 1.0)
BLUE = (0.30, 0.55, 0.90, 1.0)
YELLOW = (0.92, 0.72, 0.15, 1.0)
NAVY = (0.10, 0.14, 0.30, 1.0)
CRT_BG = (0.03, 0.09, 0.05, 1.0)
CRT_GREEN = (0.35, 0.95, 0.45, 1.0)
CRT_DIM = (0.12, 0.35, 0.18, 1.0)


# --- Painting primitives ------------------------------------------------------


def _canvas(w: int, h: int, color) -> np.ndarray:
    arr = np.empty((h, w, 4), dtype=np.float32)
    arr[:] = color
    return arr


def _rect(arr: np.ndarray, x: int, y: int, w: int, h: int, color) -> None:
    arr[max(0, y) : y + h, max(0, x) : x + w] = color


def _frame(arr: np.ndarray, x: int, y: int, w: int, h: int, t: int, color) -> None:
    _rect(arr, x, y, w, t, color)
    _rect(arr, x, y + h - t, w, t, color)
    _rect(arr, x, y, t, h, color)
    _rect(arr, x + w - t, y, t, h, color)


def _ellipse(arr: np.ndarray, cx: float, cy: float, rx: float, ry: float, color) -> None:
    h, w = arr.shape[:2]
    ys, xs = np.ogrid[:h, :w]
    mask = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0
    arr[mask] = color


def _diamond(arr: np.ndarray, cx: float, cy: float, r: float, color) -> None:
    h, w = arr.shape[:2]
    ys, xs = np.ogrid[:h, :w]
    mask = (np.abs(xs - cx) + np.abs(ys - cy)) <= r
    arr[mask] = color


def _polyline_columns(arr: np.ndarray, xs, ys, color, thickness: int = 2) -> None:
    """Draw a chart line: for every pixel column between the keypoints, plot the
    interpolated y (top-down coordinates)."""
    x0, x1 = int(min(xs)), int(max(xs))
    cols = np.arange(x0, x1)
    rows = np.interp(cols, xs, ys).astype(int)
    for c, r in zip(cols, rows):
        arr[r : r + thickness, c] = color


def _scanlines(arr: np.ndarray, every: int = 3, dim: float = 0.85) -> None:
    arr[::every, :, :3] *= dim


# --- Screen textures ----------------------------------------------------------


def make_projection_texture(path: str | Path, w: int = 768, h: int = 576) -> Path:
    """A blank rear-projection screen: warm pale field, soft corner falloff."""
    arr = _canvas(w, h, PALE)
    ys, xs = np.ogrid[:h, :w]
    d = np.sqrt(((xs - w / 2) / (w / 2)) ** 2 + ((ys - h / 2) / (h / 2)) ** 2)
    falloff = (1.0 - 0.18 * np.clip(d - 0.6, 0.0, 1.0))[..., None]
    arr[..., :3] *= falloff
    return save_png(arr, path)


def make_vsm_texture(path: str | Path, w: int = 512, h: int = 800) -> Path:
    """The illuminated Viable System Model diagram, stylized: the operations
    column of cream blobs on the left, the management spine of red/green nodes on
    the right, blue channels weaving between them, System 5 as the diamond on top."""
    arr = _canvas(w, h, INK_BLACK)
    blob_x, spine_x = w * 0.30, w * 0.68
    top, bottom = h * 0.16, h * 0.94
    n = 5
    step = (bottom - top) / n
    # Vertical command channel down the spine.
    _rect(arr, int(spine_x) - 2, int(top - step * 0.5), 4, int(bottom - top + step * 0.4), BLUE)
    # System 5 diamond crowning the spine.
    _diamond(arr, spine_x, top - step * 0.75, w * 0.055, RED)
    _ellipse(arr, spine_x, top - step * 0.75, w * 0.028, w * 0.028, INK_BLACK)
    for i in range(n):
        cy = top + (i + 0.5) * step
        # Operational unit: cream blob with a darker core.
        _ellipse(arr, blob_x, cy, w * 0.13, step * 0.30, CREAM)
        _ellipse(arr, blob_x, cy, w * 0.075, step * 0.17, (0.55, 0.50, 0.40, 1.0))
        # Management node: alternating red/green squares on the spine.
        node = GREEN if i % 2 == 0 else RED
        s = int(w * 0.05)
        _rect(arr, int(spine_x) - s, int(cy) - s, 2 * s, 2 * s, node)
        # Horizontal channels blob <-> spine, slightly offset in pairs.
        yy = int(cy - step * 0.08)
        _rect(arr, int(blob_x), yy, int(spine_x - blob_x), 3, BLUE)
        _rect(arr, int(blob_x), yy + int(step * 0.16), int(spine_x - blob_x), 3, BLUE)
    return save_png(arr, path)


def make_datafeed_texture(path: str | Path, w: int = 640, h: int = 480) -> Path:
    """The Datafeed index board: rows of navy inserts with red/blue selector
    squares along the right edge."""
    arr = _canvas(w, h, CREAM)
    rows, margin = 6, int(h * 0.05)
    row_h = (h - 2 * margin) // rows
    for i in range(rows):
        y = margin + i * row_h + row_h // 6
        bar_h = row_h - row_h // 3
        _rect(arr, margin, y, int(w * 0.62), bar_h, NAVY)
        _rect(arr, margin + 8, y + bar_h // 3, int(w * 0.62) - 60 - 24 * i, bar_h // 3, PALE)
        s = bar_h // 2
        _rect(arr, int(w * 0.72), y + bar_h // 4, s, s, RED if i % 3 else BLUE)
        _rect(arr, int(w * 0.82), y + bar_h // 4, s, s, BLUE)
    return save_png(arr, path)


def make_status_texture(path: str | Path, w: int = 768, h: int = 512) -> Path:
    """The status/futures board: red-outlined rows holding yellow and white bars
    of varying length (production levels)."""
    arr = _canvas(w, h, CREAM)
    rows, margin = 5, int(h * 0.05)
    row_h = (h - 2 * margin) // rows
    lengths = (0.85, 0.55, 0.70, 0.40, 0.62)  # fixed, deterministic "data"
    for i in range(rows):
        y = margin + i * row_h + row_h // 8
        box_h = row_h - row_h // 4
        _frame(arr, margin, y, w - 2 * margin, box_h, 4, RED)
        inner_y = y + box_h // 4
        bar_h = box_h // 2
        full = w - 2 * margin - 32
        _rect(arr, margin + 16, inner_y, int(full * lengths[i]), bar_h,
              YELLOW if i % 2 == 0 else PALE)
    return save_png(arr, path)


def make_big_screen_texture(path: str | Path, w: int = 640, h: int = 480) -> Path:
    """The large dark display, idle: near-black with a faint warm center bloom."""
    arr = _canvas(w, h, (0.02, 0.02, 0.03, 1.0))
    ys, xs = np.ogrid[:h, :w]
    d = np.sqrt(((xs - w / 2) / (w / 2)) ** 2 + ((ys - h / 2) / (h / 2)) ** 2)
    glow = np.clip(0.05 * (1.0 - d), 0.0, 1.0)[..., None]
    arr[..., :3] += glow * np.array([1.0, 0.8, 0.5], dtype=np.float32)
    _scanlines(arr, every=2, dim=0.9)
    return save_png(arr, path)


def make_crt_texture(path: str | Path, variant: int = 0, w: int = 512, h: int = 384) -> Path:
    """A Cyberstride chart on green phosphor: faint grid, one indicator line per
    variant, scanlines. Variants differ only in their (fixed) data."""
    arr = _canvas(w, h, CRT_BG)
    for gx in range(8):
        _rect(arr, int(w * (gx + 1) / 9), int(h * 0.08), 1, int(h * 0.84), CRT_DIM)
    for gy in range(5):
        _rect(arr, int(w * 0.05), int(h * (gy + 1) / 6), int(w * 0.90), 1, CRT_DIM)
    series = (
        (0.70, 0.55, 0.60, 0.35, 0.45, 0.25, 0.30),
        (0.40, 0.45, 0.35, 0.55, 0.50, 0.70, 0.65),
        (0.55, 0.50, 0.65, 0.60, 0.40, 0.50, 0.35),
    )
    data = series[variant % len(series)]
    xs = np.linspace(w * 0.05, w * 0.95, len(data))
    ys = np.array(data) * h * 0.8 + h * 0.08
    _polyline_columns(arr, xs, ys, CRT_GREEN, thickness=2)
    # Threshold line — the algedonic alert level.
    _rect(arr, int(w * 0.05), int(h * 0.30), int(w * 0.90), 1, (0.6, 0.5, 0.1, 1.0))
    _scanlines(arr)
    return save_png(arr, path)


# --- Registry -----------------------------------------------------------------

TEXTURE_BUILDERS = {
    "projection": make_projection_texture,
    "vsm": make_vsm_texture,
    "datafeed": make_datafeed_texture,
    "status": make_status_texture,
    "big": make_big_screen_texture,
    "crt_0": lambda path: make_crt_texture(path, variant=0),
    "crt_1": lambda path: make_crt_texture(path, variant=1),
    "crt_2": lambda path: make_crt_texture(path, variant=2),
}


def generate_textures(out_dir: str | Path) -> dict[str, Path]:
    """Write every screen texture into ``out_dir`` as ``<key>.png``; return the
    paths keyed like :data:`TEXTURE_BUILDERS` (and ``Screen_<key>`` materials)."""
    out_dir = Path(out_dir)
    return {key: fn(out_dir / f"{key}.png") for key, fn in TEXTURE_BUILDERS.items()}


# --- Tyre atlas ---------------------------------------------------------------
#
# One tiling atlas for a whole tyre, painted in *profile space*: a column is an
# angle around the axle (so the image wraps seamlessly left-to-right and the tread
# repeats ``repeats`` times around), a row is a position along the tyre's profile
# from one rim centre, out over the sidewall and shoulder, across the tread and
# back down the other side. :mod:`modelgen.generators.tire` unwraps the mesh the
# same way, so the two agree by construction.

RUBBER = 0.048
RUBBER_GROOVE = 0.012
RIM_METAL = 0.17


def tire_profile_bands(radius: float, width: float, shoulder: float, sidewall: float,
                       bead: float) -> dict[str, tuple[float, float]]:
    """Where each part of the tyre lies along the profile coordinate ``p`` (metres
    from the tread centre, mirrored on both sides): tread → shoulder → sidewall →
    bead lip → rim disc. ``p`` runs to ``width/2 + radius`` at the rim centre."""
    half = width / 2.0
    tread = half - shoulder
    return {
        "tread": (0.0, tread),
        "shoulder": (tread, half + shoulder),
        "sidewall": (half + shoulder, half + shoulder + sidewall),
        "bead": (half + shoulder + sidewall, half + shoulder + sidewall + bead),
        "rim": (half + shoulder + sidewall + bead, half + radius),
    }


def _blur(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    """A small separable box blur; columns wrap (the image tiles in U)."""
    out = arr
    for _ in range(passes):
        out = (out + np.roll(out, 1, axis=1) + np.roll(out, -1, axis=1)) / 3.0
        rows = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = (rows[:-2] + rows[1:-1] + rows[2:]) / 3.0
    return out


def _normal_from_height(height: np.ndarray, strength: float) -> np.ndarray:
    """Tangent-space normal map (OpenGL / glTF convention: +X toward +U, +Y toward
    +V) from a height field whose rows run top-to-bottom (V decreasing)."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / 2.0
    rows = np.pad(height, ((1, 1), (0, 0)), mode="edge")
    gy_down = (rows[2:] - rows[:-2]) / 2.0  # slope toward larger row index = -V
    nx, ny, nz = -gx * strength, gy_down * strength, np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    out = np.empty(height.shape + (4,), dtype=np.float32)
    out[..., 0] = nx / length * 0.5 + 0.5
    out[..., 1] = ny / length * 0.5 + 0.5
    out[..., 2] = nz / length * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def make_tire_textures(out_dir: str | Path, *, radius: float = 0.3, width: float = 0.32055,
                       shoulder: float = 0.035, sidewall: float = 0.05, bead: float = 0.008,
                       repeats: int = 32, w: int = 1024, h: int = 512,
                       stem: str = "tire") -> dict[str, Path]:
    """Paint the tyre's base-colour and normal maps into ``out_dir`` and return
    ``{"base_color": path, "normal": path}``. Directional tread: two pairs of
    circumferential grooves and chevron lugs that run over the shoulder, a
    rim-protector rib and a dashed lettering band on the sidewall, a bead crease,
    and a dark brushed rim disc inside it."""
    out_dir = Path(out_dir)
    bands = tire_profile_bands(radius, width, shoulder, sidewall, bead)
    p_max = width / 2.0 + radius

    rows = np.arange(h, dtype=np.float32)
    cols = np.arange(w, dtype=np.float32)
    v = 1.0 - (rows + 0.5) / h                       # V of each row (row 0 is the top)
    p = np.abs(v - 0.5) * 2.0 * p_max                 # profile distance from the tread centre
    P = p[:, None] * np.ones((1, w), dtype=np.float32)
    u = (cols + 0.5) / w
    block = (u * repeats) % 1.0                        # position within one tread block
    B = np.ones((h, 1), dtype=np.float32) * block[None, :]

    def band(name: str) -> np.ndarray:
        lo, hi = bands[name]
        return (P >= lo) & (P < hi)

    tread_hi = bands["tread"][1]
    shoulder_hi = bands["shoulder"][1]
    rubber = band("tread") | band("shoulder") | band("sidewall")

    # --- Height field (1 = tread top) ----------------------------------------
    height = np.full((h, w), 0.86, dtype=np.float32)
    height[band("tread") | band("shoulder")] = 1.0
    height[band("sidewall")] = 0.88
    height[band("bead")] = 0.55
    height[band("rim")] = 0.80

    groove = np.zeros((h, w), dtype=bool)
    # Circumferential grooves: a wide pair beside the centre rib, a narrow pair outboard.
    for centre, half_w in ((0.032, 0.0045), (0.092, 0.0030)):
        groove |= (np.abs(P - centre) < half_w) & band("tread")
    # Chevron lugs: one lateral groove per block, sweeping half a block across the
    # outer rib and on over the shoulder (both sides mirror, so they meet as a V).
    lug_lo = 0.036
    sweep = (P - lug_lo) / (shoulder_hi - lug_lo) * 0.5
    lateral = np.abs(((B - sweep) % 1.0) - 0.5) < 0.045
    groove |= lateral & (P >= lug_lo) & (P < shoulder_hi - 0.004)
    # …and a finer sipe between each pair of lugs, outer rib only.
    fine = (np.abs(((B - sweep) % 1.0)) < 0.018) & (P >= 0.045) & (P < tread_hi - 0.01)
    # Fine sipes on the centre rib.
    sipe = (np.abs(B - 0.5) < 0.02) & (P < 0.022)
    height[groove] = 0.0
    height[sipe] = 0.7
    height[fine] = 0.6

    rib = (P >= bands["sidewall"][0] + 0.006) & (P < bands["sidewall"][0] + 0.018)
    height[rib] = 0.96
    # Lettering: two dashed arcs on the sidewall, upper- and lower-case rhythm.
    letters_v = (P >= bands["sidewall"][0] + 0.026) & (P < bands["sidewall"][0] + 0.042)
    dash = ((u * 48) % 1.0 < 0.62)[None, :]
    arc = ((u > 0.04) & (u < 0.46)) | ((u > 0.54) & (u < 0.96))
    letters = letters_v & dash & arc[None, :]
    height[letters] = 0.93
    lip = (P >= bands["rim"][0]) & (P < bands["rim"][0] + 0.010)
    height[lip] = 0.92

    # --- Colour --------------------------------------------------------------
    rng = np.random.default_rng(7)
    grain = _blur(rng.random((h, w), dtype=np.float32), passes=1) - 0.5
    color = np.full((h, w), RUBBER, dtype=np.float32)
    color[groove] = RUBBER_GROOVE
    color[sipe] = RUBBER * 0.7
    color[fine] = RUBBER * 0.6
    color[rib] = RUBBER * 1.5
    color[letters] = RUBBER * 2.1
    color[band("bead")] = RUBBER * 0.5
    brushed = rng.random((1, w), dtype=np.float32) * np.ones((h, 1), dtype=np.float32)  # radial streaks
    rim = band("rim")
    color[rim] = RIM_METAL * (0.85 + 0.3 * brushed[rim])
    color[lip] = RIM_METAL * 1.6
    # Slight tone variation on the rubber and a little cavity darkening in grooves.
    color[rubber] *= 1.0 + 0.16 * grain[rubber]
    color *= 0.75 + 0.25 * _blur(height, passes=1)

    base = np.empty((h, w, 4), dtype=np.float32)
    base[..., 0] = color
    base[..., 1] = color
    base[..., 2] = color * 1.03 + 0.002  # a cold cast keeps the black from reading as brown
    base[..., 3] = 1.0
    # Rim: a hint of warm steel instead of neutral.
    base[rim, 0] = color[rim] * 1.04
    base[rim, 2] = color[rim] * 0.98
    np.clip(base, 0.0, 1.0, out=base)

    normal = _normal_from_height(_blur(height, passes=2), strength=6.0)

    return {
        "base_color": save_png(base, out_dir / f"{stem}_base_color.png"),
        "normal": save_png(normal, out_dir / f"{stem}_normal.png"),
    }


# --- Rim atlas ----------------------------------------------------------------
#
# The alloy rim's atlas, painted in the same profile space as the tyre's but
# along :meth:`modelgen.generators.rim.RimSpec.profile`: a row is an arc length
# along that polyline (barrel → lip → dish wall → spoke → hub boss → hub face),
# a column is the angle around the axle from straight down. Geometry carries the
# silhouette; this carries the machining, the lug nuts, the centre cap and the
# white marker spoke.
#
# Note the PNG writer stores these floats as raw bytes, which renderers then
# decode as sRGB — so the greys below are *display* values, not linear.

ALLOY_LIGHT = 0.74
ALLOY_DARK = 0.46
NUT_STEEL = 0.30
CAP_DARK = 0.12
MARKER_WHITE = 0.95


def rim_profile_bands(profile, weights=None) -> dict[str, tuple[float, float]]:
    """(Weighted) arc-length span of each part of the rim along ``profile`` (the
    polyline from :meth:`RimSpec.profile`, whose segments are in a fixed order)."""
    from modelgen.uv import profile_lengths

    cum = profile_lengths(profile, weights)
    names = ("barrel", "lip", "wall", "spoke_out", "spoke", "spoke_in", "boss", "hub")
    return {name: (float(cum[i]), float(cum[i + 1])) for i, name in enumerate(names)}


def make_rim_textures(out_dir: str | Path, *, profile, weights=None, spoke_count: int = 5,
                      spoke_half_angle: float = math.pi / 15.0, hub_radius: float = 0.075,
                      w: int = 1024, h: int = 512, stem: str = "rim") -> dict[str, Path]:
    """Paint the rim's base-colour and normal maps into ``out_dir`` and return
    ``{"base_color": path, "normal": path}``. Turned finish (fine concentric
    rings) on the face, a machined groove on the lip, a darker well, a slight
    crown down each spoke, five domed lug nuts between the spokes, a dark
    centre cap with a bright bezel, and spoke 0 (straight up) painted white as
    the once-per-revolution marker."""
    from modelgen.uv import sample_profile

    out_dir = Path(out_dir)
    bands = rim_profile_bands(profile, weights)
    p_max = bands["hub"][1]

    rows = np.arange(h, dtype=np.float32)
    cols = np.arange(w, dtype=np.float32)
    v = 1.0 - (rows + 0.5) / h
    p = np.abs(v - 0.5) * 2.0 * p_max
    _, r_row = sample_profile(profile, p, weights)     # radius from the axle at each row
    R = r_row.astype(np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    P = p[:, None] * np.ones((1, w), dtype=np.float32)
    theta = (cols + 0.5) / w * 2.0 * np.pi              # angle from straight down
    step = 2.0 * np.pi / spoke_count
    # Angular distance to the nearest spoke centre (spoke 0 is straight up, theta = pi).
    d_spoke = np.abs(((theta - np.pi + step / 2.0) % step) - step / 2.0)
    nearest = np.round((theta - np.pi) / step) % spoke_count
    D = np.ones((h, 1), dtype=np.float32) * d_spoke[None, :].astype(np.float32)
    K = np.ones((h, 1), dtype=np.float32) * nearest[None, :].astype(np.float32)
    # Distance to the nearest lug nut, which sit between the spokes.
    d_nut = np.abs(((theta - np.pi) % step) - step / 2.0)
    DN = np.ones((h, 1), dtype=np.float32) * d_nut[None, :].astype(np.float32)

    def band(*names) -> np.ndarray:
        m = np.zeros((h, w), dtype=bool)
        for name in names:
            lo, hi = bands[name]
            m |= (P >= lo) & (P < hi)
        return m

    rng = np.random.default_rng(11)
    turned = _blur(rng.random((h, 1), dtype=np.float32) * np.ones((1, w), dtype=np.float32), passes=1) - 0.5
    grain = _blur(rng.random((h, w), dtype=np.float32), passes=1) - 0.5

    # --- Height (1 = highest) and colour, band by band -----------------------
    height = np.full((h, w), 0.80, dtype=np.float32)
    color = np.full((h, w), ALLOY_LIGHT, dtype=np.float32)

    barrel = band("barrel")
    color[barrel] = ALLOY_DARK
    lip = band("lip")
    groove = lip & (np.abs(P - (bands["lip"][0] + 0.004)) < 0.0012)
    height[groove] = 0.62
    color[lip] = ALLOY_LIGHT + 0.06 * turned[lip]
    color[groove] = ALLOY_DARK
    wall = band("wall")
    color[wall] = ALLOY_DARK - 0.06
    height[wall] = 0.7

    spoke = band("spoke_out", "spoke", "spoke_in")
    on_spoke = spoke & (D < spoke_half_angle)
    # Lateral distance from the spoke centre line, in metres, for a soft crown.
    lateral = R * D
    half_w = R * spoke_half_angle
    crown = np.clip(1.0 - (lateral / np.maximum(half_w, 1e-4)) ** 2, 0.0, 1.0)
    height[on_spoke] = 0.80 + 0.12 * crown[on_spoke]
    color[on_spoke] = ALLOY_LIGHT - 0.04 + 0.05 * grain[on_spoke] + 0.05 * crown[on_spoke]
    window = spoke & ~on_spoke
    color[window] = 0.10  # unseen: the window faces are deleted
    height[window] = 0.5
    marker = on_spoke & (K == 0)
    color[marker] = MARKER_WHITE + 0.03 * grain[marker]

    boss = band("boss")
    color[boss] = ALLOY_DARK + 0.04 * grain[boss]
    height[boss] = 0.85

    hub = band("hub")
    color[hub] = ALLOY_LIGHT - 0.03 + 0.08 * turned[hub]
    height[hub] = 0.86
    # Lug nuts: domed circles on the hub face, radius 9 mm at r = 0.7 * hub_radius.
    nut_r, nut_rho = 0.7 * hub_radius, 0.009
    d = np.sqrt((R - nut_r) ** 2 + (nut_r * DN) ** 2)
    nut = hub & (d < nut_rho)
    dome = np.clip(1.0 - (d / nut_rho) ** 2, 0.0, 1.0)
    height[nut] = 0.86 + 0.14 * np.sqrt(dome[nut])
    color[nut] = NUT_STEEL + 0.25 * dome[nut]
    seat = hub & (d >= nut_rho) & (d < nut_rho + 0.0025)
    height[seat] = 0.80
    color[seat] = ALLOY_DARK
    # Centre cap: a dark disc behind a bright bezel.
    cap_r = 0.42 * hub_radius
    cap = hub & (R < cap_r)
    bezel = hub & (R >= cap_r) & (R < cap_r + 0.004)
    color[cap] = CAP_DARK + 0.06 * (R[cap] / cap_r)
    height[cap] = 0.78
    color[bezel] = ALLOY_LIGHT + 0.12
    height[bezel] = 1.0

    color *= 0.9 + 0.1 * _blur(height, passes=1)

    base = np.empty((h, w, 4), dtype=np.float32)
    base[..., 0] = color * 0.99
    base[..., 1] = color
    base[..., 2] = color * 1.03 + 0.01  # a cool cast, so the alloy reads as aluminium not bronze
    base[..., 3] = 1.0
    np.clip(base, 0.0, 1.0, out=base)
    normal = _normal_from_height(_blur(height, passes=1), strength=5.0)
    return {
        "base_color": save_png(base, out_dir / f"{stem}_base_color.png"),
        "normal": save_png(normal, out_dir / f"{stem}_normal.png"),
    }
