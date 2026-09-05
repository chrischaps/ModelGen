import unittest

import bpy
from mathutils import Vector

from modelgen.animation import action_fcurves
from modelgen.animations.walk_cycle import WalkBones, build_walk_cycle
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


def _assert_same_pose(tc, a, b, *, skip=()):
    for name, (loc, rot, _) in b.items():
        if name in skip:
            continue
        tc.assertLess((loc - a[name][0]).length, 1e-5, name)
        tc.assertLess((Vector(rot) - Vector(a[name][1])).length, 1e-5, name)


class WalkCycleTests(unittest.TestCase):
    FRAMES = 32

    def setUp(self):
        reset_scene()
        self.joints = stick_figure_joints(stick_figure_proportions())

    def _walk(self, **kw):
        arm = build_humanoid_armature(self.joints)
        action = build_walk_cycle(arm, frames=self.FRAMES, **kw)
        return arm, action

    def test_keys_are_blocked_on_sampled_frames_and_cycled(self):
        arm, action = self._walk(fps=24, samples=8)
        self.assertEqual(action.name, "WalkCycle")
        self.assertIs(arm.animation_data.action, action)
        scene = bpy.context.scene
        self.assertEqual((scene.frame_start, scene.frame_end, scene.render.fps), (1, 32, 24))
        curves = action_fcurves(action)
        self.assertTrue(curves)
        expected = sorted({1 + round(32 * i / 7) for i in range(8)})
        for fc in curves:
            self.assertEqual([k.co.x for k in fc.keyframe_points], [float(f) for f in expected])
            self.assertTrue(all(k.interpolation == "BEZIER" for k in fc.keyframe_points))
            self.assertIn("CYCLES", [m.type for m in fc.modifiers])

    def test_legs_scissor_and_arms_oppose_them(self):
        arm, _ = self._walk()
        bpy.context.scene.frame_set(1)
        pose = _snapshot(arm)
        self.assertGreater(pose["thigh.R"][1].x, 0.2, "right thigh swings forward at contact")
        self.assertLess(pose["thigh.R"][1].x * pose["thigh.L"][1].x, 0.0, "legs scissor out of phase")
        hips = _world_head(arm, "hips")
        self.assertGreater(_world_head(arm, "foot.R").y, hips.y + 0.2, "right foot is ahead")
        self.assertLess(_world_head(arm, "foot.L").y, hips.y - 0.2, "left foot is behind")
        self.assertLess(_world_tail(arm, "hand.R").y, hips.y, "right arm back when right leg is forward")
        self.assertGreater(_world_tail(arm, "hand.L").y, hips.y, "left arm forward")
        self.assertLess(_world_tail(arm, "hand.R").z, _world_head(arm, "hips").z, "arms hang, no T-pose")

    def test_feet_stay_on_or_above_the_floor_and_plant_flat(self):
        arm, _ = self._walk()
        lowest = 1.0
        for f in range(1, self.FRAMES + 1):
            bpy.context.scene.frame_set(f)
            for side in "RL":
                for what in (_world_head, _world_tail):
                    lowest = min(lowest, what(arm, f"foot.{side}").z)
        self.assertGreater(lowest, -0.02, "no foot pierces the floor")
        # Right foot at contact (frame 1) and mid-stance: sole flat on the floor.
        for f in (1, 1 + self.FRAMES // 4):
            bpy.context.scene.frame_set(f)
            self.assertLess(abs(_world_head(arm, "foot.R").z), 0.015, f"heel down at frame {f}")
            self.assertLess(abs(_world_tail(arm, "foot.R").z), 0.015, f"toe down at frame {f}")
        # Mid-swing the right foot is clearly off the ground.
        bpy.context.scene.frame_set(1 + 3 * self.FRAMES // 4)
        self.assertGreater(_world_head(arm, "foot.R").z, 0.05, "swing foot clears the floor")

    def test_hips_bob_twice_and_net_to_zero_vertically(self):
        arm, _ = self._walk()
        zs = []
        for f in range(1, self.FRAMES + 1):
            bpy.context.scene.frame_set(f)
            loc = arm.pose.bones["hips"].location
            self.assertLess(abs(loc.x) + abs(loc.z), 1e-6, "bob is purely vertical")
            zs.append(_world_head(arm, "hips").z)
        self.assertGreater(max(zs) - min(zs), 0.03)
        # Low at both contacts (frames 1 and 17), high at both passing positions.
        self.assertLess(zs[0], zs[self.FRAMES // 4] - 0.02)
        self.assertLess(zs[self.FRAMES // 2], zs[3 * self.FRAMES // 4] - 0.02)

    def test_in_place_has_no_root_motion_and_loops_seamlessly(self):
        arm, action = self._walk()
        self.assertEqual(action["stride_length"], 0.0)
        for f in range(1, 2 * self.FRAMES + 1):
            bpy.context.scene.frame_set(f)
            self.assertEqual(arm.pose.bones["root"].location.length, 0.0)
        bpy.context.scene.frame_set(1)
        first = _snapshot(arm)
        for frame in (1 + self.FRAMES, 1 + 2 * self.FRAMES):
            bpy.context.scene.frame_set(frame)
            _assert_same_pose(self, first, _snapshot(arm))

    def test_root_motion_travels_one_stride_per_cycle_and_keeps_going(self):
        arm, action = self._walk(root_motion=True)
        stride = action["stride_length"]
        self.assertGreater(stride, 0.3)
        bpy.context.scene.frame_set(1)
        first = _snapshot(arm)
        self.assertLess(first["root"][0].length, 1e-6)
        prev = -1.0
        for f in range(1, 2 * self.FRAMES + 2):
            bpy.context.scene.frame_set(f)
            y = arm.pose.bones["root"].location.y
            self.assertGreater(y, prev, "root only ever moves forward")
            prev = y
        for n in (1, 2):
            bpy.context.scene.frame_set(1 + n * self.FRAMES)
            self.assertAlmostEqual(arm.pose.bones["root"].location.y, n * stride, places=4)
            self.assertLess(abs(arm.pose.bones["root"].location.x), 1e-6)
            self.assertLess(abs(arm.pose.bones["root"].location.z), 1e-6)
            _assert_same_pose(self, first, _snapshot(arm), skip=("root",))
        # Root motion is forward in the world (+Y), and carries the whole body.
        self.assertGreater(_world_head(arm, "hips").y, 2 * stride - 0.01)
        for fc in action_fcurves(action):
            mods = [m for m in fc.modifiers if m.type == "CYCLES"]
            if fc.data_path == 'pose.bones["root"].location':
                self.assertEqual(mods[0].mode_after, "REPEAT_OFFSET")
                self.assertTrue(all(k.interpolation == "LINEAR" for k in fc.keyframe_points))
            else:
                self.assertEqual(mods[0].mode_after, "REPEAT")

    def test_root_motion_keeps_the_planted_foot_nearly_still(self):
        arm, action = self._walk(root_motion=True)
        stride = action["stride_length"]
        # Right foot is planted from contact (frame 1) to mid-stance and a bit past.
        ys = []
        for f in range(1, 1 + self.FRAMES // 2 - 2):
            bpy.context.scene.frame_set(f)
            ys.append(_world_tail(arm, "foot.R").y)
        self.assertLess(max(ys) - min(ys), 0.25 * stride, "planted toe slides little")

    def test_lead_side_swaps_the_legs(self):
        arm, _ = self._walk(lead_side="L")
        bpy.context.scene.frame_set(1)
        hips = _world_head(arm, "hips")
        self.assertGreater(_world_head(arm, "foot.L").y, hips.y + 0.2)
        self.assertLess(_world_head(arm, "foot.R").y, hips.y - 0.2)

    def test_intensity_zero_stands_still(self):
        arm, _ = self._walk(intensity=0.0)
        bpy.context.scene.frame_set(1)
        first = _snapshot(arm)
        bpy.context.scene.frame_set(1 + self.FRAMES // 3)
        _assert_same_pose(self, first, _snapshot(arm))
        self.assertEqual(first["thigh.R"][1].x, 0.0)
        self.assertLess(_world_tail(arm, "hand.R").z, 1.0, "arms still hang")

    def test_skinned_mesh_follows(self):
        obj = build_stick_figure()
        arm = rig_humanoid(obj, self.joints)
        build_walk_cycle(arm, frames=self.FRAMES, root_motion=True)
        bpy.context.scene.frame_set(1)
        y1 = sum(c.y for c in _evaluated_coords(obj))
        bpy.context.scene.frame_set(1 + self.FRAMES)
        y2 = sum(c.y for c in _evaluated_coords(obj))
        self.assertGreater(y2, y1 + 0.1 * len(_evaluated_coords(obj)), "the mesh travels with the root")

    def test_missing_roles_are_skipped_and_root_motion_needs_a_root(self):
        arm = build_humanoid_armature(self.joints)
        bones = WalkBones(head="nope", left_arm=("upper_arm.L", None, "hand.L"))
        present = bones.present(arm)
        self.assertNotIn("head", present.all())
        self.assertEqual(present.left_arm, ("upper_arm.L", None, "hand.L"))
        build_walk_cycle(arm, bones, frames=24, name="Stroll")
        self.assertEqual(arm.animation_data.action.name, "Stroll")
        bpy.context.scene.frame_set(7)
        self.assertEqual(arm.pose.bones["head"].rotation_euler.y, 0.0)
        self.assertEqual(arm.pose.bones["forearm.L"].rotation_euler.z, 0.0)
        with self.assertRaises(ValueError):
            build_walk_cycle(arm, WalkBones(root=None), root_motion=True)

    def test_invalid_arguments(self):
        arm = build_humanoid_armature(self.joints)
        for kw in ({"frames": 3}, {"samples": 2}, {"intensity": -1.0}, {"lead_side": "X"}, {"stride_length": -1.0}):
            with self.assertRaises(ValueError, msg=kw):
                build_walk_cycle(arm, **kw)
        with self.assertRaises(ValueError):
            build_walk_cycle(arm, WalkBones(None, None, None, None, None, None, (None,) * 3, (None,) * 3, (None,) * 3, (None,) * 3))
