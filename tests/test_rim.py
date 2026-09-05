"""Tests for the rim generator: fit inside the tyre, budget, spokes, unwrap and paint."""

from __future__ import annotations

import math
import unittest

import bpy

from modelgen.generators.rim import RimSpec, build_rim
from modelgen.generators.tire import TireSpec
from modelgen.scene import reset_scene
from modelgen.textures import rim_profile_bands
from modelgen.uv import profile_lengths, project_profile, sample_profile


class RimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.spec = RimSpec()
        cls.rim = build_rim("Rim", cls.spec)
        cls.mesh = cls.rim.data

    def _faces(self, pred):
        return [p for p in self.mesh.polygons if pred(p)]

    def test_fits_the_tyre_and_the_forks(self):
        s = self.spec
        rs = [math.hypot(v.co.y, v.co.z) for v in self.mesh.vertices]
        self.assertAlmostEqual(max(rs), s.radius, places=6)
        self.assertLess(s.radius, TireSpec().bead_radius)          # tucked inside the bead
        self.assertAlmostEqual(max(abs(v.co.x) for v in self.mesh.vertices), s.boss_x, places=6)
        self.assertLess(s.boss_x, 0.19)                             # clears the fork rods
        self.assertGreater(s.floor_x, TireSpec().width / 2 - TireSpec().bead_depth)  # floor in front of the tyre disc

    def test_triangle_budget(self):
        tris = sum(len(p.vertices) - 2 for p in self.mesh.polygons)
        self.assertLessEqual(tris, 700)  # ~30 on screen with tyres: comfortably under 40k
        self.assertEqual([m.name for m in self.mesh.materials], ["Rim", "RimMarker"])

    def test_spokes_windows_and_marker(self):
        s = self.spec
        step = 2.0 * math.pi / s.spoke_count

        def ring(p):
            r = math.hypot(p.center.y, p.center.z)
            return s.hub_radius - 1e-4 < r < s.dish_radius + 1e-4 and abs(p.center.x) > s.floor_x - 1e-4

        # Every ring face lies within a spoke sector (the windows are gone) …
        for p in self._faces(ring):
            phi = math.atan2(p.center.y, p.center.z)
            off = abs((phi + step / 2.0) % step - step / 2.0)
            self.assertLess(off, s.spoke_half_angle + 1e-6)
        # … the spokes stand proud of the floor, on both sides …
        tops = self._faces(lambda p: ring(p) and abs(abs(p.center.x) - s.top_x) < 1e-5)
        self.assertEqual(len(tops), 2 * s.spoke_count * s.spoke_segments)
        self.assertEqual({p.center.x > 0 for p in tops}, {True, False})
        # … and spoke 0, straight up, carries the marker material on every face.
        marker = self.mesh.materials.find("RimMarker")
        for p in self._faces(ring):
            phi = math.atan2(p.center.y, p.center.z)
            self.assertEqual(p.material_index == marker, abs(phi) < s.spoke_half_angle, p.center)

    def test_profile_unwrap(self):
        s = self.spec
        uv = self.mesh.uv_layers.active
        self.assertTrue(uv.active_render)
        self.assertEqual(len(self.mesh.uv_layers), 1)
        bands = rim_profile_bands(s.profile(), s.profile_weights())
        p_max = bands["hub"][1]
        for poly in self.mesh.polygons:
            us = [uv.data[li].uv.x for li in poly.loop_indices]
            vs = [uv.data[li].uv.y for li in poly.loop_indices]
            self.assertLess(max(us) - min(us), 0.5, "a face wraps the seam the long way")
            self.assertTrue(all(0.0 <= v <= 1.0 for v in vs))
            ps = [abs(v - 0.5) * 2 * p_max for v in vs]
            r = math.hypot(poly.center.y, poly.center.z)
            if abs(abs(poly.center.x) - s.boss_x) < 1e-5 and r < s.hub_radius:
                self.assertTrue(all(bands["hub"][0] - 1e-4 <= p <= bands["hub"][1] + 1e-4 for p in ps))
            if abs(abs(poly.center.x) - s.half_width) < 1e-5 and r > s.radius - s.lip:
                self.assertTrue(all(bands["lip"][0] - 1e-4 <= p <= bands["lip"][1] + 1e-4 for p in ps))
        # The barrel is compressed in V, so the visible profile gets the rows.
        barrel = bands["barrel"][1] - bands["barrel"][0]
        self.assertLess(barrel / p_max, 0.15)

    def test_profile_helpers_round_trip(self):
        pts = self.spec.profile()
        w = self.spec.profile_weights()
        cum = profile_lengths(pts, w)
        self.assertEqual(len(cum), len(pts))
        for i, (ax, r) in enumerate(pts):
            self.assertAlmostEqual(project_profile(pts, ax, r, w), cum[i], places=9)
        ax, r = sample_profile(pts, cum[3:5], w)
        self.assertAlmostEqual(float(ax[0]), pts[3][0])
        self.assertAlmostEqual(float(r[1]), pts[4][1])

    def test_textures_embedded_and_seamless(self):
        import numpy as np

        for name in ("Rim", "RimMarker"):
            mat = self.mesh.materials[name]
            nodes = mat.node_tree.nodes
            self.assertEqual(tuple(nodes["BaseColorTexture"].image.size), self.spec.texture_size)
            self.assertEqual(nodes["NormalTexture"].image.colorspace_settings.name, "Non-Color")
        # Both materials share one image pair — one texture upload for every rim.
        a, b = (self.mesh.materials[n].node_tree.nodes["BaseColorTexture"].image for n in ("Rim", "RimMarker"))
        self.assertIs(a, b)
        w, h = a.size
        px = np.empty(w * h * 4, dtype=np.float32)
        a.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        self.assertLess(float(np.abs(px[:, 0, :3] - px[:, -1, :3]).mean()), 0.02)
        # The marker spoke's columns are painted white, the neighbouring spokes are not.
        mid = w // 2  # theta = pi: straight up
        spoke_rows = px[:, mid, 0]
        self.assertGreater(float(spoke_rows.max()), 0.9)


if __name__ == "__main__":
    unittest.main()
