"""Tests for the Opsroom chair generator."""

from __future__ import annotations

import unittest

import bpy

from modelgen.generators.opsroom_chair import (
    build_opsroom_chair,
    chair_anchors,
    chair_proportions,
)
from modelgen.preview import character_bounds
from modelgen.scene import reset_scene


class OpsroomChairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.p = chair_proportions()
        cls.obj = build_opsroom_chair()
        cls.bounds = character_bounds(cls.obj)

    def test_single_mesh_on_the_floor(self):
        self.assertEqual(self.obj.type, "MESH")
        self.assertAlmostEqual(self.bounds.lo.z, 0.0, delta=1e-3)

    def test_overall_dimensions(self):
        p = self.p
        self.assertAlmostEqual(self.bounds.size.x, p.shell_width, delta=0.06)
        self.assertGreater(self.bounds.hi.z, p.pan_top + p.back_height * 0.8)
        self.assertLess(self.bounds.hi.z, p.pan_top + p.back_height * 1.3)
        # The armrests sweep past the seat front.
        self.assertGreater(self.bounds.hi.y, p.front_y + p.arm_reach * 0.8)

    def test_roughly_symmetric_in_x(self):
        self.assertAlmostEqual(self.bounds.lo.x, -self.bounds.hi.x, delta=0.02)

    def test_material_slots(self):
        names = {m.name for m in self.obj.data.materials if m}
        self.assertIn("cream", names)
        self.assertIn("burnt_orange", names)
        self.assertIn("brushed_metal", names)
        # Cream is the base coat.
        self.assertEqual(self.obj.data.materials[0].name, "cream")

    def test_panel_and_tray_are_asymmetric(self):
        """Orange faces only on the right armrest, metal only on the left."""
        mats = [m.name if m else "" for m in self.obj.data.materials]
        orange, metal = mats.index("burnt_orange"), mats.index("brushed_metal")
        p = self.p
        # Faces out on the armrests (beyond the seat pan) split cleanly by side:
        # orange (buttons) only right of centre, metal (tray) only left.
        panel_faces = [f for f in self.obj.data.polygons
                       if f.material_index == orange and f.center.x > p.inner_half]
        tray_faces = [f for f in self.obj.data.polygons if f.material_index == metal]
        self.assertTrue(panel_faces, "no button panel on the right arm")
        self.assertTrue(tray_faces, "no tray on the left arm")
        for f in self.obj.data.polygons:
            if f.material_index == orange:
                self.assertGreater(f.center.x, -p.inner_half - 1e-4,
                                   "orange strayed onto the left arm")
        for f in tray_faces:
            self.assertLess(f.center.x, -p.inner_half + 1e-4,
                            "tray strayed off the left arm")

    def test_budget_and_no_reference_leak(self):
        tris = sum(len(f.vertices) - 2 for f in self.obj.data.polygons)
        self.assertLess(tris, 6000)
        for o in bpy.context.scene.objects:
            self.assertNotRegex(o.name, r"(?i)reference|cybersyn")

    def test_anchors_inside_bounds(self):
        for name, (x, y, z) in chair_anchors(self.p).items():
            self.assertGreaterEqual(z, -1e-4, name)
            self.assertLessEqual(abs(x), self.bounds.hi.x + 1e-3, name)

    def test_invalid_args_rejected(self):
        for kwargs in (
            {"shell_width": -1.0},
            {"seat_height": 0.0},
            {"back_tilt_deg": 60.0},
        ):
            with self.assertRaises(ValueError):
                chair_proportions(**kwargs)


if __name__ == "__main__":
    unittest.main()
