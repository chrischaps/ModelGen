"""Tests for the full Opsroom assembly."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import bpy

from modelgen.export import export_gltf
from modelgen.generators.opsroom import CHAIR_RING_RADIUS, PANEL_LAYOUT, build_opsroom
from modelgen.preview import character_bounds
from modelgen.scene import reset_scene


class OpsroomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.root = build_opsroom()

    def _chairs(self):
        return [o for o in bpy.context.scene.objects
                if o.type == "MESH" and o.name.startswith("OpsroomChair")]

    def test_root_is_empty_with_children(self):
        self.assertEqual(self.root.type, "EMPTY")
        self.assertGreater(len(self.root.children_recursive), 8)

    def test_seven_chairs_share_one_mesh(self):
        chairs = self._chairs()
        self.assertEqual(len(chairs), 7)
        self.assertEqual(len({c.data for c in chairs}), 1)

    def test_chairs_on_the_ring_facing_centre(self):
        for c in self._chairs():
            x, y, z = c.location
            self.assertAlmostEqual(math.hypot(x, y), CHAIR_RING_RADIUS, delta=1e-3)
            self.assertAlmostEqual(z, 0.0, delta=1e-6)
            # Authored facing +Y: after Rz(a) forward is (-sin a, cos a); it
            # should point back at the origin.
            a = c.rotation_euler.z
            fx, fy = -math.sin(a), math.cos(a)
            dot = (fx * -x + fy * -y) / math.hypot(x, y)
            self.assertGreater(dot, 0.99)

    def test_panels_present_per_layout(self):
        names = {o.name.split(".")[0] for o in bpy.context.scene.objects
                 if o.type == "MESH"}
        for expected in ("ProjectionScreen", "VsmPanel", "DatafeedBoard",
                         "StatusBoard", "BigScreen", "CrtCluster"):
            self.assertIn(expected, names)
        screens = [o for o in bpy.context.scene.objects
                   if o.name.startswith("ProjectionScreen")]
        self.assertEqual(len(screens), 2)
        self.assertEqual(len({o.data for o in screens}), 1)  # linked pair

    def test_panels_inside_the_room(self):
        self.assertEqual(len(PANEL_LAYOUT), 7)
        prefixes = ("ProjectionScreen", "VsmPanel", "DatafeedBoard", "StatusBoard",
                    "BigScreen", "CrtCluster")
        placed = [o for o in bpy.context.scene.objects
                  if o.type == "MESH" and o.name.startswith(prefixes)]
        self.assertEqual(len(placed), len(PANEL_LAYOUT))
        for o in placed:
            # Inside the hex: on the wall plane, short of the 5.77 m corners.
            self.assertLess(math.hypot(o.location.x, o.location.y), 5.6, o.name)

    def test_no_reference_leak_and_bounds(self):
        for o in bpy.context.scene.objects:
            self.assertNotRegex(o.name, r"(?i)reference|cybersyn")
        bounds = character_bounds(self.root)
        self.assertAlmostEqual(bounds.size.y, 10.0, delta=0.1)
        self.assertAlmostEqual(bounds.lo.z, 0.0, delta=0.01)

    def test_glb_export_smokes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_gltf(Path(tmp) / "opsroom.glb", glb=True)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 50_000)

    def test_invalid_args_rejected(self):
        with self.assertRaises(ValueError):
            build_opsroom(chairs=0)


if __name__ == "__main__":
    unittest.main()
