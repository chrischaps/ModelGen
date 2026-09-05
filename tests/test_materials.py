"""Tests for the Opsroom palette materials and screen texture painters."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import bpy

from modelgen.materials import (
    PALETTE,
    assign,
    assign_to_selection,
    make_material,
    make_screen_material,
)
from modelgen.scene import ensure_edit_mode, reset_scene, select_faces_by_normal
from modelgen.sheet import load_rgba
from modelgen.textures import TEXTURE_BUILDERS, generate_textures


class TestMakeMaterial(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_idempotent(self):
        a = make_material("cream")
        count = len(bpy.data.materials)
        b = make_material("cream")
        self.assertIs(a, b)
        self.assertEqual(len(bpy.data.materials), count)

    def test_palette_reaches_bsdf_and_viewport(self):
        mat = make_material("burnt_orange")
        spec = PALETTE["burnt_orange"]
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for got, want in zip(bsdf.inputs["Base Color"].default_value, spec.color):
            self.assertAlmostEqual(got, want, places=5)
        for got, want in zip(mat.diffuse_color, spec.color):
            self.assertAlmostEqual(got, want, places=5)
        self.assertAlmostEqual(mat.roughness, spec.roughness, places=5)

    def test_metallic_and_emission_plumbed(self):
        metal = make_material("brushed_metal")
        self.assertAlmostEqual(metal.metallic, 1.0, places=5)
        glow = make_material("crt_glow")
        bsdf = next(n for n in glow.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        self.assertGreater(bsdf.inputs["Emission Strength"].default_value, 0.0)

    def test_unknown_key_raises(self):
        with self.assertRaises(KeyError):
            make_material("chartreuse")

    def test_assign_returns_stable_slot(self):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        i = assign(obj, "cream")
        j = assign(obj, "walnut")
        self.assertEqual(assign(obj, "cream"), i)
        self.assertNotEqual(i, j)
        self.assertEqual(len(obj.data.materials), 2)

    def test_assign_to_selection_marks_faces(self):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        assign(obj, "cream")  # slot 0 base coat
        ensure_edit_mode(obj)
        n = select_faces_by_normal(obj, (0, 0, 1))
        self.assertEqual(n, 1)
        idx = assign_to_selection(obj, "burnt_orange")
        bpy.ops.object.mode_set(mode="OBJECT")
        marked = [f for f in obj.data.polygons if f.material_index == idx]
        self.assertEqual(len(marked), 1)

    def test_assign_to_selection_requires_edit_mode(self):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        with self.assertRaises(RuntimeError):
            assign_to_selection(bpy.context.active_object, "cream")


class TestScreenMaterials(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_screen_material_wires_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = TEXTURE_BUILDERS["crt_0"](Path(tmp) / "crt_0.png")
            mat = make_screen_material("crt_0", png)
            self.assertEqual(mat.name, "Screen_crt_0")
            tex = mat.node_tree.nodes.get("ScreenTexture")
            self.assertIsNotNone(tex)
            self.assertIsNotNone(tex.image)
            again = make_screen_material("crt_0", png)
            self.assertIs(mat, again)

    def test_missing_image_raises(self):
        with self.assertRaises(FileNotFoundError):
            make_screen_material("vsm", "no/such/file.png")


class TestTextures(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_generate_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_textures(tmp)
            self.assertEqual(set(paths), set(TEXTURE_BUILDERS))
            for key, path in paths.items():
                self.assertTrue(path.exists(), key)
                arr = load_rgba(path)
                self.assertGreaterEqual(arr.min(), 0.0, key)
                self.assertLessEqual(arr.max(), 1.0, key)
                self.assertEqual(arr.shape[2], 4, key)

    def test_vsm_is_tall_and_dark(self):
        with tempfile.TemporaryDirectory() as tmp:
            arr = load_rgba(TEXTURE_BUILDERS["vsm"](Path(tmp) / "vsm.png"))
            self.assertGreater(arr.shape[0], arr.shape[1])  # portrait
            self.assertLess(arr[..., :3].mean(), 0.35)  # mostly black field

    def test_textures_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = load_rgba(TEXTURE_BUILDERS["status"](Path(tmp) / "a.png"))
            b = load_rgba(TEXTURE_BUILDERS["status"](Path(tmp) / "b.png"))
            self.assertTrue((a == b).all())


if __name__ == "__main__":
    unittest.main()
