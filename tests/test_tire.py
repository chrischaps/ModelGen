"""Tests for the tyre generator: contact radius, budget, unwrap and textures."""

from __future__ import annotations

import math
import unittest

import bpy

from modelgen.generators.tire import TireSpec, build_tire
from modelgen.scene import lowest_world_z, reset_scene
from modelgen.textures import tire_profile_bands


class TireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.spec = TireSpec()
        cls.tire = build_tire("Tire", cls.spec)
        cls.mesh = cls.tire.data

    def test_contact_radius_is_exact(self):
        # The physics rolls on wheel_radius: the crown must be at exactly that
        # radius and a vertex must sit on the ground at rest.
        rs = [math.hypot(v.co.y, v.co.z) for v in self.mesh.vertices]
        self.assertAlmostEqual(max(rs), self.spec.radius, places=6)
        self.assertAlmostEqual(lowest_world_z(self.tire), -self.spec.radius, places=6)
        self.assertAlmostEqual(max(abs(v.co.x) for v in self.mesh.vertices), self.spec.width / 2, places=6)

    def test_profile_has_shoulder_sidewall_and_bead(self):
        rs = sorted({round(math.hypot(v.co.y, v.co.z), 4) for v in self.mesh.vertices})
        s = self.spec
        for want in (s.radius, s.radius - s.shoulder, s.radius - s.shoulder - s.sidewall, 0.0):
            self.assertTrue(any(abs(r - want) < 1e-3 for r in rs), (want, rs))
        xs = {round(abs(v.co.x), 4) for v in self.mesh.vertices}
        self.assertTrue(any(abs(x - (s.width / 2 - s.bead_depth)) < 1e-3 for x in xs), xs)

    def test_triangle_budget(self):
        tris = sum(len(p.vertices) - 2 for p in self.mesh.polygons)
        self.assertLessEqual(tris, 700)  # ~30 on screen: comfortably under 25k
        self.assertEqual(len(self.mesh.materials), 1)
        self.assertEqual(self.mesh.materials[0].name, "Tire")

    def test_profile_unwrap(self):
        uv = self.mesh.uv_layers.active
        self.assertTrue(uv.active_render)
        self.assertEqual(len(self.mesh.uv_layers), 1)
        s = self.spec
        bands = tire_profile_bands(s.radius, s.width, s.shoulder, s.sidewall, s.bead)
        p_max = s.width / 2 + s.radius
        for poly in self.mesh.polygons:
            us = [uv.data[li].uv.x for li in poly.loop_indices]
            vs = [uv.data[li].uv.y for li in poly.loop_indices]
            self.assertLess(max(us) - min(us), 0.5, "a face wraps the seam the long way")
            self.assertTrue(all(0.0 <= u <= 1.0 + 1.0 / s.segments + 1e-6 for u in us))
            self.assertTrue(all(0.0 <= v <= 1.0 for v in vs))
            r = math.hypot(poly.center.y, poly.center.z)
            if abs(poly.normal.x) < 1e-3 and r > s.radius - 1e-4:  # a tread quad
                p = [abs(v - 0.5) * 2 * p_max for v in vs]
                self.assertLessEqual(max(p), bands["tread"][1] + 1e-6)

    def test_textures_embedded_and_seamless(self):
        mat = self.mesh.materials[0]
        nodes = mat.node_tree.nodes
        base, normal = nodes["BaseColorTexture"].image, nodes["NormalTexture"].image
        self.assertEqual(tuple(base.size), self.spec.texture_size)
        self.assertEqual(tuple(normal.size), self.spec.texture_size)
        self.assertEqual(normal.colorspace_settings.name, "Non-Color")
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        self.assertTrue(bsdf.inputs["Base Color"].is_linked)
        self.assertTrue(bsdf.inputs["Normal"].is_linked)
        # Tiles in U: the first and last columns match closely.
        import numpy as np

        w, h = base.size
        px = np.empty(w * h * 4, dtype=np.float32)
        base.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        self.assertLess(float(np.abs(px[:, 0, :3] - px[:, -1, :3]).mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
