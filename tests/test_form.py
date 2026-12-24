"""Named geometry: surfaces face outward, keep their names, and share one texture."""

from __future__ import annotations

import math
import unittest

import numpy as np

from modelgen.asset import BUDGETS, AssetSpec, texture_mib
from modelgen.form import Form, FormError, arc, bent_path, keep_shape
from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.scene import reset_scene

CUP = [(0.0, 0.0), (0.05, 0.0), (0.06, 0.10), (0.05, 0.10), (0.04, 0.02), (0.0, 0.02)]


def volume(form: Form) -> float:
    """Signed: positive when every face looks outward."""
    total = 0.0
    for f in form.faces:
        p = [form.points[v] for v in f.verts]
        total += sum(p[0] @ np.cross(p[i], p[i + 1]) for i in range(1, len(p) - 1)) / 6.0
    return total


class SurfaceTests(unittest.TestCase):
    def test_solids_face_outward_and_hold_their_volume(self):
        form = Form("cylinder")
        side = form.lathe("side", [(0.5, 0.0), (0.5, 2.0)], sides=64, region="a")
        form.disc("bottom", side.ring(0), region="a", facing=(0, 0, -1))
        form.disc("top", side.ring(-1), region="a", facing=(0, 0, 1))
        self.assertEqual(form.problems(), [])
        self.assertAlmostEqual(volume(form), math.pi * 0.25 * 2.0, delta=0.01)

        for chamfer, expect in ((0.0, 6.0), (0.05, None)):
            box = Form("box")
            box.box("block", (1, 2, 3), region="a", center=(4, 5, 6), chamfer=chamfer)
            self.assertEqual(box.problems(), [])
            if expect:
                self.assertAlmostEqual(volume(box), expect, places=9)
            else:
                self.assertEqual(box.triangles, 12 + 24 + 8)
                self.assertTrue(5.9 < volume(box) < 6.0)

        bar = Form("bar")
        bar.tube("bar", [(0, 0, 0), (0, 1, 0), (1, 1, 0)], radius=0.1, sides=8, region="a")
        self.assertEqual(bar.problems(), [])
        self.assertGreater(volume(bar), 0.0)
        torus = Form("torus")
        torus.tube("torus", arc((0, 0, 0), 1.0, 0, 360, 48)[:-1], radius=0.1, sides=24, region="a", closed=True)
        self.assertEqual(torus.problems(), [])
        self.assertAlmostEqual(volume(torus), 2 * math.pi**2 * 0.01, delta=0.01)

    def test_a_profile_that_folds_back_makes_an_inner_wall(self):
        cup = Form("cup")
        cup.lathe("cup", CUP, sides=48, region="a")
        self.assertEqual(cup.problems(), [])
        self.assertTrue(0.0 < volume(cup) < math.pi * 0.06**2 * 0.10)

    def test_corners_are_hard_and_curves_are_not(self):
        form = Form("cup")
        cup = form.lathe("cup", CUP, sides=12, region="a")
        rim = {tuple(sorted(pair)) for pair in zip(cup.ring(2), cup.ring(2)[1:])}
        self.assertTrue(rim <= form.hard)
        ball = Form("ball")
        ball.lathe("ball", [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 13)], sides=12, region="a")
        self.assertEqual(ball.hard, set())

    def test_two_parts_can_be_one_skin(self):
        form = Form("bottle")
        body = form.lathe("body", [(0.1, 0.0), (0.1, 0.2)], sides=10, region="a")
        neck = form.lathe("neck", [(0.1, 0.2), (0.03, 0.3)], sides=10, region="b", first=body.ring(-1))
        self.assertEqual(neck.ring(0), body.ring(-1))
        self.assertEqual(form.part_of[neck.ring(-1)[0]], "neck")
        with self.assertRaises(FormError):
            form.lathe("odd", [(0.03, 0.3), (0.0, 0.4)], sides=7, region="b", first=neck.ring(-1))

    def test_a_name_is_used_once(self):
        """The second would take the first one's place in ``grids``, and with it its weights."""
        form = Form("two arms")
        form.lathe("arm", [(0.1, 0.0), (0.1, 0.2)], sides=6, region="a")
        with self.assertRaises(FormError):
            form.lathe("arm", [(0.2, 0.0), (0.2, 0.2)], sides=6, region="a")

    def test_unsound_surfaces_are_refused(self):
        form = Form("bad")
        a, b, c, d, e = (form.point(p, "p") for p in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)))
        uv = [(0, 0), (1, 0), (0, 1)]
        form.chart("p", 1, 1)
        for tri in ((a, b, c), (a, b, d), (a, b, e)):
            form.face(tri, "p", "a", "p", uv)
        self.assertTrue(any("shared by 3" in p for p in form.problems()))
        with self.assertRaises(FormError):
            form.build({"a": None})

    def test_paths_spend_their_segments_on_the_bends(self):
        path = bent_path([(0, 0, 0), (0, 0, 1), (0, 0, 2), (0.3, 0, 2.3), (1, 0, 2.3), (2, 0, 2.3)], 0.004)
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.assertGreater(steps.max(), 5 * steps.min())
        self.assertEqual(keep_shape([(0, 0), (1, 0), (2, 0), (3, 1)], 0.01), [0, 2, 3])


class LayoutTests(unittest.TestCase):
    def test_charts_do_not_overlap_and_share_a_density(self):
        form = Form("parts")
        rng = np.random.default_rng(3)
        for i in range(30):
            form.box(f"b{i}", rng.uniform(0.02, 0.4, 3), region="a", chamfer=0.005 if i % 2 else 0.0)
        layout = form.pack(512)
        rects = list(layout.rects.values())
        for x, y, w, h, _ in rects:
            self.assertTrue(x >= 0 and y >= 0 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9)
        for i, (x, y, w, h, _) in enumerate(rects):
            for X, Y, W, H, _ in rects[i + 1:]:
                self.assertFalse(x < X + W and X < x + w and y < Y + H and Y < y + h)
        self.assertGreater(layout.fill, 0.6)
        for name, (_x, _y, w, h, turned) in layout.rects.items():
            chart = form.charts[name]
            self.assertAlmostEqual((h if turned else w) * 512 / chart.width, layout.texels_per_metre, delta=1.0)

    def test_lighter_levels_address_the_same_texels(self):
        """A band painted at a height stays at that height when stations go."""
        near, far = Form("n"), Form("f")
        profile = [(0.10, 0.0), (0.101, 0.1), (0.10, 0.2), (0.03, 0.3)]
        near.lathe("p", profile, sides=24, region="a")
        far.lathe("p", profile, sides=8, region="a", tolerance=0.005)
        self.assertLess(far.triangles, near.triangles / 3)

        def heights(form):
            return {round(t[1], 6): round(form.points[v][2], 6) for f in form.faces for v, t in zip(f.verts, f.uv)}

        fine = heights(near)
        for v, z in heights(far).items():
            self.assertAlmostEqual(fine[v], z)

    def test_built_object_carries_names_edges_and_weights(self):
        reset_scene()
        form = Form("cup")
        cup = form.lathe("cup", CUP, sides=12, region="a")
        for v in cup.ring(2):
            form.weights[v] = {"lip": 1.0}
        obj = form.build({"a": make_material_from_spec("clay", MaterialSpec((0.5, 0.5, 0.5, 1)))}, form.pack(256))
        self.assertEqual(list(obj["parts"]), ["cup"])
        self.assertEqual({a.name for a in obj.data.attributes} & {"station", "around", "part"}, {"station", "around", "part"})
        self.assertEqual(sum(1 for v in obj.data.vertices if v.groups), 12)
        self.assertGreaterEqual(sum(e.use_edge_sharp for e in obj.data.edges), 12)
        self.assertEqual(len(obj.data.polygons), len(form.faces))

    def test_a_surface_can_be_told_how_to_shade(self):
        reset_scene()
        form = Form("cup")
        cup = form.lathe("cup", CUP, sides=12, region="a")
        told = {v: (0.0, 0.0, -1.0) for v in cup.ring(2)}
        form.harden(cup.ring(2))
        form.look([*cup.ring(1), *cup.ring(2)], told)
        obj = form.build({"a": make_material_from_spec("clay", MaterialSpec((0.5, 0.5, 0.5, 1)))}, form.pack(256))
        ups = [[], []]
        for f, poly in zip(form.faces, obj.data.polygons):
            within = set(f.verts) <= {*cup.ring(1), *cup.ring(2)}
            for v, loop in zip(f.verts, poly.loop_indices):
                if v in told:
                    ups[within].append(obj.data.corner_normals[loop].vector.z)
        self.assertLess(max(ups[1]), -0.999)          # told
        self.assertGreater(min(ups[0]), 0.9)          # the rim beyond the edge keeps its own


class BudgetTests(unittest.TestCase):
    def test_specs_know_their_kind(self):
        self.assertEqual(AssetSpec("Crate", "prop").limits, BUDGETS["prop"])
        self.assertTrue(AssetSpec("Wall", "kit").tiling)
        self.assertEqual(AssetSpec("Crate", "prop").allowing(triangles=10).limits.triangles, 10)
        with self.assertRaises(KeyError):
            AssetSpec("Ghost", "spirit")

    def test_video_memory_is_counted_uncompressed(self):
        self.assertAlmostEqual(texture_mib([(2048, 2048)] * 3), 64.0)


if __name__ == "__main__":
    unittest.main()
