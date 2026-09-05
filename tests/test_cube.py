import unittest

import bpy

from modelgen.generators.cube import build_cube
from modelgen.scene import reset_scene


class CubeTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_cube_topology(self):
        obj = build_cube()
        self.assertEqual(len(obj.data.vertices), 8)
        self.assertEqual(len(obj.data.polygons), 6)
        self.assertTrue(all(len(p.vertices) == 4 for p in obj.data.polygons))

    def test_size_and_name(self):
        obj = build_cube(size=4.0, name="Crate")
        self.assertEqual(obj.name, "Crate")
        self.assertEqual(obj.data.name, "Crate")
        for v in obj.data.vertices:
            self.assertTrue(all(abs(c) == 2.0 for c in v.co))

    def test_is_active_and_linked(self):
        obj = build_cube()
        self.assertIs(bpy.context.active_object, obj)
        self.assertIn(obj.name, bpy.context.scene.objects)

    def test_invalid_size_rejected(self):
        with self.assertRaises(ValueError):
            build_cube(size=0)
