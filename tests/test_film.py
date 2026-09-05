"""Tests for the film pipeline — configuration only, no rendering."""

from __future__ import annotations

import math
import unittest

import bpy

from modelgen.animation import action_fcurves
from modelgen.film import (
    enrich_for_film,
    film_look,
    light_for_film,
    orbit_rig,
    setup_cycles,
)
from modelgen.materials import PALETTE, make_material
from modelgen.scene import reset_scene


class OrbitRigTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_orbit_loops_linearly(self):
        cam, pivot = orbit_rig(frames=360)
        self.assertIs(cam.parent, pivot)
        self.assertIs(bpy.context.scene.camera, cam)
        fcs = [fc for fc in action_fcurves(pivot.animation_data.action)
               if fc.data_path == "rotation_euler" and fc.array_index == 2]
        self.assertEqual(len(fcs), 1)
        fc = fcs[0]
        self.assertEqual(len(fc.keyframe_points), 2)
        self.assertTrue(all(kp.interpolation == "LINEAR" for kp in fc.keyframe_points))
        self.assertEqual(fc.extrapolation, "LINEAR")
        self.assertAlmostEqual(fc.evaluate(1), 0.0, places=6)
        self.assertAlmostEqual(fc.evaluate(361), math.tau, places=5)
        # Constant speed: quarter of the way round at a quarter of the frames.
        self.assertAlmostEqual(fc.evaluate(91), math.tau / 4, places=5)
        self.assertEqual(bpy.context.scene.frame_end, 360)

    def test_dof_configured(self):
        cam, _pivot = orbit_rig(fstop=2.8, focus_distance=3.2)
        self.assertTrue(cam.data.dof.use_dof)
        self.assertAlmostEqual(cam.data.dof.aperture_fstop, 2.8, places=5)


class CyclesSetupTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_settings_applied(self):
        device = setup_cycles(samples=64, use_gpu=False)
        scene = bpy.context.scene
        self.assertEqual(device, "CPU")
        self.assertEqual(scene.render.engine, "CYCLES")
        self.assertEqual(scene.cycles.samples, 64)
        self.assertTrue(scene.cycles.use_denoising)
        self.assertAlmostEqual(scene.cycles.sample_clamp_indirect, 3.0, places=5)
        self.assertTrue(scene.render.use_persistent_data)
        self.assertTrue(scene.render.use_motion_blur)
        self.assertAlmostEqual(scene.render.motion_blur_shutter, 0.5, places=5)


class FilmLookTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_grade_tree_built(self):
        film_look()
        scene = bpy.context.scene
        self.assertEqual(scene.view_settings.view_transform, "AgX")
        tree = scene.compositing_node_group
        self.assertIsNotNone(tree)
        types = {n.bl_idname for n in tree.nodes}
        for expected in ("CompositorNodeGlare", "CompositorNodeLensdist",
                         "CompositorNodeEllipseMask", "NodeGroupOutput"):
            self.assertIn(expected, types)

    def test_rebuild_does_not_duplicate(self):
        film_look()
        n = len(bpy.context.scene.compositing_node_group.nodes)
        film_look()
        self.assertEqual(len(bpy.context.scene.compositing_node_group.nodes), n)


class EnrichTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        for key in PALETTE:
            make_material(key)

    def test_enrich_idempotent(self):
        enrich_for_film()
        counts = {m.name: len(m.node_tree.nodes) for m in bpy.data.materials}
        enrich_for_film()
        after = {m.name: len(m.node_tree.nodes) for m in bpy.data.materials}
        self.assertEqual(counts, after)

    def test_walnut_gets_grain(self):
        enrich_for_film()
        walnut = bpy.data.materials["walnut"]
        types = {n.bl_idname for n in walnut.node_tree.nodes}
        self.assertIn("ShaderNodeTexWave", types)
        self.assertIn("ShaderNodeBump", types)

    def test_carpet_gets_fabric(self):
        enrich_for_film()
        bsdf = next(n for n in bpy.data.materials["carpet"].node_tree.nodes
                    if n.type == "BSDF_PRINCIPLED")
        self.assertAlmostEqual(bsdf.inputs["Sheen Weight"].default_value, 0.4, places=5)


class LightRigTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        make_material("downlight_warm")

    def test_lights_added(self):
        light_for_film()
        spots = [o for o in bpy.context.scene.objects if o.name.startswith("FilmSpot")]
        fills = [o for o in bpy.context.scene.objects if o.name.startswith("FilmFill")]
        self.assertEqual(len(spots), 15)
        self.assertEqual(len(fills), 2)
        for fill in fills:
            self.assertFalse(fill.visible_camera)
        self.assertIsNotNone(bpy.context.scene.world)


if __name__ == "__main__":
    unittest.main()
