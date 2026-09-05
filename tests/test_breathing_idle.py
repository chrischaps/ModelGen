import unittest

import bpy

from modelgen.animation import action_fcurves
from modelgen.animations.breathing_idle import BreathingBones, build_breathing_idle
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


def _evaluated_coords(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    return [obj.matrix_world @ v.co for v in mesh.vertices]


class BreathingIdleTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.joints = stick_figure_joints(stick_figure_proportions())

    def test_bare_armature_breathes_without_a_mesh(self):
        """The clip depends on bone names only, not on modelling or skinning."""
        arm = build_humanoid_armature(self.joints)
        action = build_breathing_idle(arm, frames=48, fps=24)
        self.assertEqual(action.name, "BreathingIdle")
        self.assertIs(arm.animation_data.action, action)
        scene = bpy.context.scene
        self.assertEqual((scene.frame_start, scene.frame_end, scene.render.fps), (1, 48, 24))

        curves = action_fcurves(action)
        self.assertTrue(curves)
        for fc in curves:
            self.assertEqual([k.co.x for k in fc.keyframe_points], [1.0, 21.0, 49.0])
            self.assertTrue(all(k.interpolation == "BEZIER" for k in fc.keyframe_points))
            self.assertIn("CYCLES", [m.type for m in fc.modifiers])

    def test_inhale_lifts_chest_and_both_shoulders_symmetrically(self):
        arm = build_humanoid_armature(self.joints)
        build_breathing_idle(arm, frames=48)
        bpy.context.scene.frame_set(1)
        rest = {b: _world_tail(arm, b).copy() for b in ("chest", "shoulder.R", "shoulder.L", "hips")}
        bpy.context.scene.frame_set(21)  # inhale peak
        self.assertLess(_world_tail(arm, "chest").y, rest["chest"].y - 1e-4, "chest opens (leans back)")
        self.assertGreater(_world_tail(arm, "hips").z, rest["hips"].z, "body floats up")
        dz_r = _world_tail(arm, "shoulder.R").z - rest["shoulder.R"].z
        dz_l = _world_tail(arm, "shoulder.L").z - rest["shoulder.L"].z
        self.assertGreater(dz_r, 1e-4)
        self.assertAlmostEqual(dz_r, dz_l, places=5)
        self.assertGreater(arm.pose.bones["chest"].scale.x, 1.0)

    def test_arms_hang_at_the_sides_with_soft_elbows(self):
        arm = build_humanoid_armature(self.joints)
        build_breathing_idle(arm, frames=48)
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        shoulder_r = arm.matrix_world @ arm.pose.bones["upper_arm.R"].head
        hand_r, hand_l = _world_tail(arm, "hand.R"), _world_tail(arm, "hand.L")
        self.assertLess(hand_r.z, shoulder_r.z - 0.3, "the hand hangs well below the shoulder")
        self.assertLess(abs(hand_r.x), abs(self.joints["hand_tip.R"][0]) * 0.5, "no longer out to the side")
        self.assertAlmostEqual(hand_r.z, hand_l.z, places=4)
        self.assertAlmostEqual(hand_r.x, -hand_l.x, places=4)
        self.assertAlmostEqual(hand_r.y, hand_l.y, places=4, msg="elbows bend the same way on both sides")
        # The T-pose idle is still available for scenes that want it.
        build_breathing_idle(arm, frames=48, arm_hang=0.0, elbow_bend=0.0, name="TPose")
        bpy.context.scene.frame_set(1)
        self.assertLess(arm.pose.bones["upper_arm.R"].rotation_euler.to_quaternion().angle, 1e-5)

    def test_loop_is_seamless_and_cycles_past_the_end(self):
        arm = build_humanoid_armature(self.joints)
        build_breathing_idle(arm, frames=48)
        bpy.context.scene.frame_set(1)
        stance = {pb.name: (pb.rotation_euler.to_quaternion(), pb.location.copy()) for pb in arm.pose.bones}
        # The torso is settled at rest; only the arms hold a pose (hanging at the sides).
        for pb in arm.pose.bones:
            if not pb.name.startswith(("upper_arm", "forearm")):
                self.assertLess(pb.rotation_euler.to_quaternion().angle, 1e-5, pb.name)
            self.assertLess(pb.location.length, 1e-6)
        for frame in (49, 97):  # loop point, one full cycle later
            bpy.context.scene.frame_set(frame)
            for pb in arm.pose.bones:
                rot, loc = stance[pb.name]
                self.assertLess(pb.rotation_euler.to_quaternion().rotation_difference(rot).angle, 1e-5)
                self.assertLess((pb.location - loc).length, 1e-6)
        bpy.context.scene.frame_set(21 + 48)  # peak of the *second* cycle
        self.assertGreater(arm.pose.bones["chest"].rotation_euler.x, 1e-3)

    def test_skinned_mesh_moves_with_the_breath(self):
        obj = build_stick_figure()
        arm = rig_humanoid(obj, self.joints)
        build_breathing_idle(arm, frames=48, depth=2.0)
        bpy.context.scene.frame_set(1)
        before = _evaluated_coords(obj)
        bpy.context.scene.frame_set(21)
        after = _evaluated_coords(obj)
        torso = [i for i, c in enumerate(before) if 1.0 < c.z < 1.4]
        self.assertTrue(torso)
        self.assertGreater(max((before[i] - after[i]).length for i in torso), 1e-3)

    def test_missing_roles_are_skipped_and_names_are_configurable(self):
        arm = build_humanoid_armature(self.joints)
        bones = BreathingBones(hips=None, spine="nope", shoulders=("shoulder.R",))
        self.assertEqual(
            bones.present(arm).all(),
            ["chest", "neck", "head", "shoulder.R", "upper_arm.R", "upper_arm.L", "forearm.R", "forearm.L"],
        )
        build_breathing_idle(arm, bones, frames=24, name="Breath")
        self.assertEqual(arm.animation_data.action.name, "Breath")
        bpy.context.scene.frame_set(11)
        self.assertEqual(arm.pose.bones["spine"].rotation_euler.x, 0.0)
        self.assertEqual(arm.pose.bones["hips"].location.length, 0.0)

    def test_invalid_arguments(self):
        arm = build_humanoid_armature(self.joints)
        with self.assertRaises(ValueError):
            build_breathing_idle(arm, frames=2)
        with self.assertRaises(ValueError):
            build_breathing_idle(arm, inhale_fraction=1.0)
        with self.assertRaises(ValueError):
            build_breathing_idle(arm, BreathingBones(None, None, None, None, None, (), (), ()))
