"""The harbour kit: pieces that meet, a sheet that wraps, a file that is one draw list.

Each check is also shown something broken, because a seam test that passes a quay
with a cell missing is worth nothing.
"""

import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from modelgen.asset import BUDGETS
from modelgen.form import Form, FormError
from modelgen.gamecheck import read_glb
from modelgen.generators.quay import ISLAND, SEA, build_quay, quay_forms
from modelgen.kit import gaps
from modelgen.scene import reset_scene
from modelgen.trim import BANDS, SHEET, Field, masonry, paint_harbour, quad, wall


class QuayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.forms = quay_forms()

    def test_pieces_are_sound_and_cheap(self):
        for name, form in self.forms.items():
            self.assertEqual(form.problems(), [], name)
            self.assertLessEqual(form.triangles, BUDGETS["kit"].triangles, name)

    def test_the_island_closes(self):
        self.assertEqual([str(g) for g in gaps(self.forms, ISLAND, above=SEA)], [])

    def test_a_broken_island_does_not(self):
        nudged = [replace(p, y=p.y + 0.02) if n == 1 else p for n, p in enumerate(ISLAND)]
        turned = [replace(p, turns=1) if n == 3 else p for n, p in enumerate(ISLAND)]
        for what, places in (("nudged", nudged), ("turned", turned), ("missing", ISLAND[:5] + ISLAND[6:])):
            self.assertTrue(gaps(self.forms, places, above=SEA), what)

    def test_stones_run_on_round_the_rim(self):
        """Where two pieces share a rim point facing the same way, they show the same texel."""
        seen = defaultdict(set)
        for n, place in enumerate(ISLAND):
            if place.piece not in ("edge", "corner"):
                continue
            form = self.forms[place.piece]
            for f in form.faces:
                if not f.part.startswith(("rim", "side")):
                    continue
                at = place.move([form.points[v] for v in f.verts])
                out = np.cross(at[1] - at[0], at[2] - at[0])
                out /= np.linalg.norm(out)
                for p, (u, v) in zip(at, f.uv):
                    seen[(f.part[-1], *np.round(p, 3) + 0.0, *np.round(out, 2) + 0.0)].add((n, round(u % 1.0, 3) % 1.0, round(v, 3)))
        shared = {k: v for k, v in seen.items() if len({n for n, _u, _v in v}) > 1}
        self.assertGreater(len(shared), 40)
        for key, looks in shared.items():
            self.assertEqual(len({look[1:] for look in looks}), 1, key)

    def test_faces_stay_on_their_band(self):
        form = Form("bad")
        with self.assertRaises(FormError):
            quad(form, "x", "iron", [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(0, 0), (1, 0), (1, 1), (0, 1)])
        tall = Form("tall")
        wall(tall, "w", "rubble", (0, 0), (2, 0), 0.0, 2.5)
        self.assertEqual(len(tall.faces), 3)          # cut where the band runs out

    def test_the_sheet_wraps_and_fills(self):
        maps = paint_harbour(512)
        rows = maps["basecolor"].astype(float)
        across = np.abs(rows[:, 0] - rows[:, -1]).mean()
        inside = np.abs(np.diff(rows, axis=1)).mean()
        self.assertLess(across, inside * 2.0)
        for label, pixels in maps.items():
            self.assertTrue(np.isfinite(pixels).all(), label)
            self.assertTrue(0 <= pixels.min() and pixels.max() <= 1, label)
        self.assertAlmostEqual(sum(b.height for b in BANDS.values()), SHEET)
        with self.assertRaises(ValueError):
            masonry(Field(64), BANDS["setts"], (0.1, 0.1), (0.2, 0.3), joint=0.01, bevel=0.02, wander=0.0)

    def test_ships_one_mesh_a_piece_and_one_sheet(self):
        reset_scene()
        with tempfile.TemporaryDirectory() as out:
            made = build_quay(out)
            self.assertTrue(made.report.ok, made.report.summary())
            gltf, _ = read_glb(made.glb)
            self.assertEqual(len(gltf["meshes"]), len({p.piece for p in ISLAND}))
            self.assertEqual(len(gltf["images"]), 3)
            uses = Counter(n["mesh"] for n in gltf["nodes"] if "mesh" in n)
            self.assertEqual(sum(uses.values()), len(ISLAND))
            prefab = made.prefab.read_text(encoding="utf-8")
            self.assertIn('shape = "mesh"', prefab)


if __name__ == "__main__":
    unittest.main()
