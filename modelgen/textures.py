"""Texture painters — the graphic content of the Opsroom's screens and boards.

Each ``make_<key>_texture`` deterministically paints a float32 RGBA array with
numpy (Blender ships numpy but not Pillow) and writes a PNG via
:func:`modelgen.sheet.save_png`. The panels UV-map these onto their screen faces
through ``Screen_<key>`` materials, which a game runtime can later swap for live
render targets — so every texture here is just the static stand-in for a feed.

Arrays follow the sheet.py convention: row 0 at the top, values in 0..1.
"""

from __future__ import annotations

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
