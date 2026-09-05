import tempfile
import unittest
from pathlib import Path

import numpy as np

from modelgen.sheet import compose, fit, layout_rows, load_rgba, save_png


def _panel(h, w, rgb):
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = (*rgb, 1.0)
    return arr


class SheetTests(unittest.TestCase):
    def test_layout_rows_and_spans(self):
        layout = layout_rows([["a", "b"], ["p", "c"]], cell=100, padding=10, spans={"p": 2})
        cells = {c.name: c for c in layout.cells}
        self.assertEqual((cells["a"].x, cells["a"].y), (10, 10))
        self.assertEqual(cells["b"].x, 120)
        self.assertEqual((cells["p"].w, cells["p"].h), (210, 210))
        self.assertEqual(cells["c"].x, 230)
        self.assertEqual(layout.width, 340)
        self.assertEqual(layout.height, 10 + 100 + 10 + 210 + 10)

    def test_fit_keeps_aspect(self):
        out = fit(np.zeros((200, 100, 4), dtype=np.float32), 50, 50)
        self.assertEqual(out.shape[:2], (50, 25))

    def test_compose_places_panels(self):
        layout = layout_rows([["a", "b"]], cell=64, padding=8)
        page = compose({"a": _panel(32, 32, (1, 0, 0)), "b": _panel(32, 32, (0, 0, 1))}, layout,
                       ground={"a": 0.9})
        self.assertEqual(page.shape, (80, 152, 4))
        ca = layout.cells[0]
        centre = page[ca.y + ca.h // 2, ca.x + ca.w // 2]
        self.assertTrue(np.allclose(centre[:3], (1, 0, 0)), centre)
        self.assertTrue(np.allclose(page[0, 0], layout.background))
        cb = layout.cells[1]
        self.assertTrue(np.allclose(page[cb.y + cb.h // 2, cb.x + cb.w // 2][:3], (0, 0, 1)))
        ground_row = page[ca.y + 1 + int(round(0.9 * 62)), ca.x + 2]
        self.assertTrue(np.allclose(ground_row, layout.ground_line))

    def test_png_round_trip(self):
        page = _panel(40, 60, (0.2, 0.6, 0.9))
        with tempfile.TemporaryDirectory() as d:
            path = save_png(page, Path(d) / "p.png")
            back = load_rgba(path)
        self.assertEqual(back.shape, page.shape)
        self.assertTrue(np.allclose(back[20, 30], page[20, 30], atol=0.02))
        self.assertTrue(np.allclose(back[0, 0], page[0, 0], atol=0.02))
