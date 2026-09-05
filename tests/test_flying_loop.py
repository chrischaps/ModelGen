import unittest

import bpy
from mathutils import Vector

from modelgen.animation import action_fcurves
from modelgen.animations.flying_loop import FlyingBones, build_flying_loop
from modelgen.generators.stick_figure import (
    build_stick_figure,
    stick_figure_joints,
    stick_figure_proportions,
)
from modelgen.rigging import build_humanoid_armature, rig_humanoid
from modelgen.scene import reset_scene


def _world_tail(arm, bone):
    bpy.context.view_layer.update()
    return arm.matrix_world @ arm.pose.bones[bone].tail


def _world_head(arm, bone):
    bpy.context.view_layer.update()
    return arm.matrix_world @ arm.pose.bones[bone].head


def _evaluated_coords(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    return [obj.matrix_world @ v.co for v in mesh.vertices]


def _snapshot(arm):
    return {
        pb.name: (pb.location.copy(), pb.rotation_euler.copy(), pb.scale.copy())
        for pb in arm.pose.bones
    }


class FlyingLoopTests(unittest.TestCase):
    FRAMES = 72

    def setUp(self):
        reset_scene()
        self.joints = stick_figure_joints(stick_figure_proportions())

    def _fly(self, **kw):
        arm = build_humanoid_armature(self.joints)
        action = build_flying_loop(arm, frames=self.FRAMES, **kw)
        return arm, action

    def test_bare_armature_flies_without_a_mesh(self):
        arm, action = self._fly(fps=24, samples=8)
        self.assertEqual(action.name, "FlyingLoop")
        self.assertIs(arm.animation_data.action, action)
        scene = bpy.context.scene
        self.assertEqual((scene.frame_start, scene.frame_end, scene.render.fps), (1, 72, 24))
        curves = action_fcurves(action)
        self.assertTrue(curves)
        expected = sorted({1 + round(72 * i / 7) for i in range(8)})
        for fc in curves:
            self.assertEqual([k.co.x for k in fc.keyframe_points], [float(f) for f in expected])
            self.assertTrue(all(k.interpolation == "BEZIER" for k in fc.keyframe_points))
            self.assertIn("CYCLES", [m.type for m in fc.modifiers])

    def test_pose_is_prone_facing_forward(self):
        arm, _ = self._fly()
        bpy.context.scene.frame_set(1)
        hips, head = _world_head(arm, "hips"), _world_tail(arm, "head")
        torso = (Vector(self.joints["head_top"]) - Vector(self.joints["hips"])).length
        self.assertGreater(head.y - hips.y, 0.8 * torso, "head is forward (+Y) of the hips")
        self.assertLess(abs(head.z - hips.z), 0.35 * torso, "body lies roughly level")
        self.assertLess(_world_tail(arm, "foot.R").y, hips.y, "feet trail behind")

    def test_lead_fist_forward_trail_arm_back_and_sides_swap(self):
        for lead, trail in (("R", "L"), ("L", "R")):
            with self.subTest(lead=lead):
                reset_scene()
                arm, _ = self._fly(lead_side=lead)
                bpy.context.scene.frame_set(1)
                hips_y = _world_head(arm, "hips").y
                fist = _world_tail(arm, f"hand.{lead}")
                furthest = max(_world_tail(arm, b.name).y for b in arm.data.bones)
                self.assertAlmostEqual(fist.y, furthest, places=6, msg="the lead fist is the foremost point")
                self.assertLess(_world_tail(arm, f"hand.{trail}").y, hips_y, "trail hand is behind the hips")

    def test_no_root_motion(self):
        arm, _ = self._fly()
        self.assertEqual(tuple(arm.location), (0.0, 0.0, 0.0))
        self.assertEqual(tuple(arm.rotation_euler), (0.0, 0.0, 0.0))
        locs = []
        for f in range(1, self.FRAMES + 1):
            bpy.context.scene.frame_set(f)
            locs.append(arm.pose.bones["hips"].location.copy())
        mean = sum(locs, Vector()) / len(locs)
        self.assertLess(mean.length, 1e-3, "hover bob nets to zero over a cycle")
        self.assertGreater(max(v.length for v in locs), 1e-3, "...but it does bob")
        bpy.context.scene.frame_set(1)
        z1 = _world_head(arm, "hips").z
        bpy.context.scene.frame_set(1 + self.FRAMES // 4)
        self.assertGreater(_world_head(arm, "hips").z, z1 + 0.01, "the bob is vertical")

    def test_loop_is_seamless_and_cycles_past_the_end(self):
        arm, _ = self._fly()
        bpy.context.scene.frame_set(1)
        first = _snapshot(arm)
        for frame in (1 + self.FRAMES, 1 + 2 * self.FRAMES):
            bpy.context.scene.frame_set(frame)
            for name, (loc, rot, scl) in _snapshot(arm).items():
                self.assertLess((loc - first[name][0]).length, 1e-5, name)
                self.assertLess((Vector(rot) - Vector(first[name][1])).length, 1e-5, name)
        bpy.context.scene.frame_set(1 + self.FRAMES // 4 + self.FRAMES)
        self.assertGreater(arm.pose.bones["hips"].location.length, 1e-3, "second cycle still moves")

    def test_body_is_alive_with_layered_out_of_phase_motion(self):
        arm, _ = self._fly()
        bpy.context.scene.frame_set(1)
        base = _snapshot(arm)
        bpy.context.scene.frame_set(1 + self.FRAMES // 4)
        quarter = _snapshot(arm)
        d = {n: quarter[n][1].x - base[n][1].x for n in base}
        self.assertGreater(abs(d["thigh.R"]), 1e-3)
        self.assertLess(d["thigh.R"] * d["thigh.L"], 0.0, "legs scissor out of phase")
        self.assertNotAlmostEqual(quarter["head"][1].z, base["head"][1].z, places=3, msg="head scans")
        self.assertGreater(abs(d["upper_arm.L"]) + abs(d["forearm.L"]), 1e-3, "trail arm buffets")

    def test_intensity_zero_is_a_frozen_pose(self):
        arm, _ = self._fly(intensity=0.0)
        bpy.context.scene.frame_set(1)
        first = _snapshot(arm)
        bpy.context.scene.frame_set(1 + self.FRAMES // 3)
        for name, (loc, rot, _) in _snapshot(arm).items():
            self.assertLess((loc - first[name][0]).length, 1e-6, name)
            self.assertLess((Vector(rot) - Vector(first[name][1])).length, 1e-6, name)
        self.assertLess(arm.pose.bones["hips"].location.length, 1e-6)

    def test_skinned_mesh_follows(self):
        obj = build_stick_figure()
        arm = rig_humanoid(obj, self.joints)
        build_flying_loop(arm, frames=self.FRAMES)
        bpy.context.scene.frame_set(1)
        coords = _evaluated_coords(obj)
        ys = [c.y for c in coords]
        zs = [c.z for c in coords]
        self.assertGreater(max(ys) - min(ys), max(zs) - min(zs), "the mesh lies along Y, not Z")

    def test_missing_roles_are_skipped_and_names_are_configurable(self):
        arm = build_humanoid_armature(self.joints)
        bones = FlyingBones(hips=None, head="nope", left_arm=("upper_arm.L", None, "hand.L"))
        present = bones.present(arm)
        self.assertNotIn("head", present.all())
        self.assertNotIn("hips", present.all())
        self.assertEqual(present.left_arm, ("upper_arm.L", None, "hand.L"))
        build_flying_loop(arm, bones, frames=24, name="Hover")
        self.assertEqual(arm.animation_data.action.name, "Hover")
        bpy.context.scene.frame_set(7)
        self.assertEqual(arm.pose.bones["head"].rotation_euler.x, 0.0)
        self.assertEqual(arm.pose.bones["hips"].location.length, 0.0)
        self.assertEqual(arm.pose.bones["forearm.L"].rotation_euler.x, 0.0)

    def test_invalid_arguments(self):
        arm = build_humanoid_armature(self.joints)
        for kw in ({"frames": 3}, {"samples": 2}, {"intensity": -1.0}, {"lead_side": "X"}):
            with self.assertRaises(ValueError, msg=kw):
                build_flying_loop(arm, **kw)
        with self.assertRaises(ValueError):
            build_flying_loop(arm, FlyingBones(None, None, None, None, None, (), (None,) * 3, (None,) * 3, (None,) * 3, (None,) * 3))
