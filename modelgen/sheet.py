"""Sheet — paste rendered panels onto one page.

Blender's Python has numpy but not Pillow, so the compositing is a few array ops
and ``bpy.data.images`` does the PNG reading/writing. Arrays are float32 RGBA in
0..1 with row 0 at the **top** (image convention); Blender's bottom-up pixel
buffer is flipped at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np


@dataclass(frozen=True)
class Cell:
    name: str
    x: int
    y: int
    w: int
    h: int

    def as_dict(self) -> dict:
        return {"name": self.name, "x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass
class SheetLayout:
    width: int
    height: int
    cells: list[Cell] = field(default_factory=list)
    background: tuple[float, float, float, float] = (0.93, 0.92, 0.90, 1.0)
    divider: tuple[float, float, float, float] = (0.70, 0.68, 0.65, 1.0)
    ground_line: tuple[float, float, float, float] = (0.55, 0.53, 0.50, 1.0)
    padding: int = 16


def layout_rows(rows: list[list[str]], *, cell: int = 512, padding: int = 16,
                spans: dict[str, int] | None = None) -> SheetLayout:
    """Lay panels out in rows of equal square cells. ``spans`` lets a panel take
    ``n`` cells of width and height (a portrait at 2×2, say); such a panel is laid
    at its row's left edge and the rows it spans are shifted right."""
    spans = spans or {}
    cells: list[Cell] = []
    y = padding
    row_offsets: dict[int, int] = {}  # row index -> x offset reserved by a taller span
    for r, names in enumerate(rows):
        x = padding + row_offsets.get(r, 0)
        for n in names:
            s = spans.get(n, 1)
            size = s * cell + (s - 1) * padding
            cells.append(Cell(n, x, y, size, size))
            for extra in range(1, s):
                row_offsets[r + extra] = row_offsets.get(r + extra, 0) + size + padding
            x += size + padding
        y += cell + padding
    width = max(c.x + c.w for c in cells) + padding
    height = max(c.y + c.h for c in cells) + padding
    return SheetLayout(width, height, cells, padding=padding)


# --- Image I/O via bpy --------------------------------------------------------


def load_rgba(path: str | Path) -> np.ndarray:
    img = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    try:
        w, h = img.size
        arr = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        return arr.reshape(h, w, 4)[::-1].copy()  # bottom-up -> top-down
    finally:
        bpy.data.images.remove(img)


def save_png(arr: np.ndarray, path: str | Path) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr.shape[:2]
    img = bpy.data.images.new("sheet", w, h, alpha=True, float_buffer=False)
    try:
        img.pixels.foreach_set(np.ascontiguousarray(arr[::-1], dtype=np.float32).ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


# --- Compositing --------------------------------------------------------------


def fit(panel: np.ndarray, w: int, h: int) -> np.ndarray:
    """Nearest-neighbour resample ``panel`` to fit inside ``w``×``h`` (aspect kept)."""
    ph, pw = panel.shape[:2]
    scale = min(w / pw, h / ph)
    nw, nh = max(1, int(pw * scale)), max(1, int(ph * scale))
    ys = (np.arange(nh) * (ph / nh)).astype(int)
    xs = (np.arange(nw) * (pw / nw)).astype(int)
    return panel[ys][:, xs]


def alpha_over(page: np.ndarray, panel: np.ndarray, x: int, y: int) -> None:
    h, w = panel.shape[:2]
    dst = page[y : y + h, x : x + w]
    a = panel[..., 3:4]
    dst[..., :3] = panel[..., :3] * a + dst[..., :3] * (1 - a)
    dst[..., 3:4] = a + dst[..., 3:4] * (1 - a)


def compose(panels: dict[str, np.ndarray], layout: SheetLayout, *, ground: dict[str, float] | None = None) -> np.ndarray:
    """Page = background, then each panel fitted and centred in its cell, thin
    dividers between cells, and — for cells named in ``ground`` — a floor line at
    that fraction of the panel's height (feet on one line across the turnaround)."""
    page = np.empty((layout.height, layout.width, 4), dtype=np.float32)
    page[:] = layout.background
    for cell in layout.cells:
        panel = panels.get(cell.name)
        if panel is None:
            continue
        inner_w, inner_h = cell.w - 2, cell.h - 2
        fitted = fit(panel, inner_w, inner_h)
        fh, fw = fitted.shape[:2]
        ox = cell.x + 1 + (inner_w - fw) // 2
        oy = cell.y + 1 + (inner_h - fh) // 2
        if ground and cell.name in ground:
            gy = oy + int(round(ground[cell.name] * fh))
            page[gy : gy + 1, cell.x : cell.x + cell.w] = layout.ground_line
        alpha_over(page, fitted, ox, oy)
        # border
        page[cell.y, cell.x : cell.x + cell.w] = layout.divider
        page[cell.y + cell.h - 1, cell.x : cell.x + cell.w] = layout.divider
        page[cell.y : cell.y + cell.h, cell.x] = layout.divider
        page[cell.y : cell.y + cell.h, cell.x + cell.w - 1] = layout.divider
    return page
