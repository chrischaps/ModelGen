import math
import unittest

import bpy

from modelgen.animation import action_fcurves
from modelgen.animations.star_bones import StarBones
from modelgen.animations.star_breathing_idle import build_star_breathing_idle
from modelgen.animations.star_cower import build_star_cower, build_star_cower_in
from modelgen.animations.star_point import build_star_point
from modelgen.animations.star_ride import build_star_ride, build_star_ride_in
from modelgen.animations.star_shrug import build_star_shrug
from modelgen.animations.star_wave import build_star_wave
from modelgen.generators.stick_figure import (
    build_stick_figure,
    stick_figure_joints,
    stick_figure_proportions,
)
from modelgen.rigging import HUMANOID_BONES, build_humanoid_armature, rig_humanoid
from modelgen.scene import reset_scene

STAR_BONES = HUMANOID_BONES + (
    ("star", "star_base", "star_top", "head"),
    ("star_arm.R", "star_arm.R", "star_elbow.R", "star"),
    ("star_fore.R", "star_elbow.R", "star_arm_tip.R", "star_arm.R"),
)
STAR_NAMES = {"star", "star_arm.R", "star_arm.L", "star_fore.R", "star_fore.L"}
CLIPS = (build_star_breathing_idle, build_star_wave, build_star_shrug, build_star_point, build_star_cower, build_star_ride)


def _star_joints():
    """Stick-figure joints plus a synthetic star arm sticking out of the head."""
    joints = dict(stick_figure_joints(stick_figure_proportions()))
    hx, hy, hz = joints["head"]
    tx, ty, tz = joints["head_top"]
    zc = 0.5 * (hz + tz)
    joints["star_base"] = (0.0, 0.0, hz + 0.2 * (tz - hz))
    joints["star_top"] = (0.0, 0.0, tz)
    joints["star_arm.R"] = (0.0, 0.0, zc)
    joints["star_elbow.R"] = (0.05, 0.0, zc)
    joints["star_arm_tip.R"] = (0.1, 0.0, zc)
    return joints


def _bones_keyed(action):
    return {fc.data_path.split('"')[1] for fc in action_fcurves(action)}


def _snapshot(arm, names):
    return {n: arm.pose.bones[n].rotation_euler.copy() for n in names}


class StarClipTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.arm = build_humanoid_armature(_star_joints(), bones=STAR_BONES)

    def test_extended_bone_table_builds_both_star_arms(self):
        names = {b.name for b in self.arm.data.bones}
        self.assertIn("star_arm.R", names)
        self.assertIn("star_arm.L", names)
        self.assertEqual(len(self.arm.data.bones), 25)
        self.assertEqual(self.arm.data.bones["star_arm.L"].parent.name, "star")
        self.assertEqual(self.arm.data.bones["star"].parent.name, "head")
        self.assertEqual(self.arm.data.bones["star_fore.L"].parent.name, "star_arm.L")

    def test_rig_humanoid_forwards_bone_table(self):
        reset_scene()
        obj = build_stick_figure()
        arm = rig_humanoid(obj, _star_joints(), bones=STAR_BONES)
        self.assertIn("star_arm.R", {g.name for g in obj.vertex_groups})

    def test_clips_key_only_star_bones_and_loop(self):
        for build in CLIPS:
            with self.subTest(clip=build.__name__):
                action = build(self.arm, frames=24, samples=4)
                self.assertEqual(_bones_keyed(action), STAR_NAMES)
                for fc in action_fcurves(action):
                    self.assertTrue(any(m.type == "CYCLES" for m in fc.modifiers))
                scene = bpy.context.scene
                scene.frame_set(1)
                first = _snapshot(self.arm, ["star_arm.R", "star_arm.L"])
                scene.frame_set(25)
                last = _snapshot(self.arm, ["star_arm.R", "star_arm.L"])
                for n in first:
                    for a, b in zip(first[n], last[n]):
                        self.assertAlmostEqual(a, b, places=4)

    def test_clips_actually_move(self):
        action = build_star_wave(self.arm, frames=24, samples=6)
        values = set()
        for f in range(1, 25, 4):
            bpy.context.scene.frame_set(f)
            values.add(round(self.arm.pose.bones["star_arm.R"].rotation_euler.x, 3))
        self.assertGreater(len(values), 1)
        self.assertTrue(action.name.startswith("StarWave"))

    def test_missing_star_bones_raise(self):
        reset_scene()
        plain = build_humanoid_armature(stick_figure_joints(stick_figure_proportions()))
        for build in CLIPS:
            with self.assertRaises(ValueError):
                build(plain)
        reset_scene()
        arm = build_humanoid_armature(_star_joints(), bones=STAR_BONES)
        with self.assertRaises(ValueError):
            build_star_wave(arm, StarBones(None, None, None, None, None))

    def test_cower_in_lands_on_the_loop_first_frame(self):
        loop = build_star_cower(self.arm, frames=24, samples=8)
        bpy.context.scene.frame_set(1)
        first = _snapshot(self.arm, ["star_arm.R", "star_arm.L"])
        trans = build_star_cower_in(self.arm, frames=12, samples=5)
        self.assertEqual(_bones_keyed(trans), STAR_NAMES)
        self.assertFalse(any(m.type == "CYCLES" for fc in action_fcurves(trans) for m in fc.modifiers))
        bpy.context.scene.frame_set(13)
        last = _snapshot(self.arm, ["star_arm.R", "star_arm.L"])
        for n in first:
            for a, b in zip(first[n], last[n]):
                self.assertAlmostEqual(a, b, places=3)
        bpy.context.scene.frame_set(1)
        for n, rot in _snapshot(self.arm, sorted(STAR_NAMES)).items():
            for v in rot:
                self.assertAlmostEqual(v, 0.0, places=4)
        out = build_star_cower_in(self.arm, frames=12, samples=5, reverse=True)
        self.assertEqual(out.name, "StarCowerOut")
        self.assertIsNotNone(loop)

    def test_cower_elbows_keep_hands_apart(self):
        build_star_cower(self.arm, frames=24, samples=8)
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        r = self.arm.matrix_world @ self.arm.pose.bones["star_fore.R"].tail
        l = self.arm.matrix_world @ self.arm.pose.bones["star_fore.L"].tail
        self.assertGreater(r.x, l.x, "hands must not cross")
        self.assertGreater(r.y, 0.0, "hands come forward, in front of the face")
        self.assertNotEqual(round(self.arm.pose.bones["star_fore.R"].rotation_euler.z, 3), 0.0)

    def test_ride_in_lands_on_the_loop_first_frame(self):
        build_star_ride(self.arm, frames=24, samples=8)
        bpy.context.scene.frame_set(1)
        first = _snapshot(self.arm, sorted(STAR_NAMES))
        trans = build_star_ride_in(self.arm, frames=14, samples=6)
        self.assertEqual(_bones_keyed(trans), STAR_NAMES)
        self.assertFalse(any(m.type == "CYCLES" for fc in action_fcurves(trans) for m in fc.modifiers))
        bpy.context.scene.frame_set(15)
        last = _snapshot(self.arm, sorted(STAR_NAMES))
        for n in first:
            for a, b in zip(first[n], last[n]):
                self.assertAlmostEqual(a, b, places=3)
        bpy.context.scene.frame_set(1)
        for n, rot in _snapshot(self.arm, sorted(STAR_NAMES)).items():
            for v in rot:
                self.assertAlmostEqual(v, 0.0, places=4)
        self.assertEqual(build_star_ride_in(self.arm, reverse=True).name, "StarRideOut")

    def test_ride_hands_reach_forward_and_down_over_the_rim(self):
        build_star_ride(self.arm, frames=24, samples=8)
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        centre = self.arm.matrix_world @ self.arm.pose.bones["star_arm.R"].head
        r = self.arm.matrix_world @ self.arm.pose.bones["star_fore.R"].tail
        l = self.arm.matrix_world @ self.arm.pose.bones["star_fore.L"].tail
        self.assertGreater(r.x, l.x, "hands must not cross")
        for tip in (r, l):
            self.assertGreater(tip.y, centre.y + 0.05, "hands reach out in front")
            self.assertLess(tip.z, centre.z, "hands drop below the star's centre, onto the rim")
        self.assertAlmostEqual(r.x, -l.x, places=3)
        self.assertLess(self.arm.pose.bones["star"].rotation_euler.x, -0.2, "the star leans forward to brace")

    def test_ride_hands_stay_planted_while_the_body_moves(self):
        build_star_ride(self.arm, frames=24, samples=8)
        tips, leans = [], set()
        for f in (1, 4, 7, 10, 13, 19):
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            tips.append(tuple(self.arm.matrix_world @ self.arm.pose.bones[n].tail for n in ("star_fore.R", "star_fore.L")))
            leans.add(round(self.arm.pose.bones["star"].rotation_euler.x, 3))
        self.assertGreater(len(leans), 1, "the body should rock")
        for r, l in tips[1:]:
            self.assertLess((r - tips[0][0]).length, 0.003)
            self.assertLess((l - tips[0][1]).length, 0.003)

    def test_breathing_idle_peaks_early_and_is_subtle(self):
        build_star_breathing_idle(self.arm, frames=48, samples=12)
        scene = bpy.context.scene
        scene.frame_set(1)
        held = self.arm.pose.bones["star_arm.R"].rotation_euler.x
        self.assertLess(held, -math.radians(5), "arms rest a little below straight-out")
        self.assertGreater(held, -math.radians(45), "only slightly relaxed, not at the sides")
        lift = {}
        for f in range(1, 49, 4):
            scene.frame_set(f)
            lift[f] = self.arm.pose.bones["star_arm.R"].rotation_euler.x - held
        peak = max(lift, key=lift.get)
        self.assertLess(peak, 25, "inhale peak sits before the midpoint")
        self.assertLess(max(lift.values()), math.radians(6), "an idle should never shout")
        self.assertGreater(max(lift.values()), 0.0)
        scene.frame_set(peak)
        self.assertGreater(self.arm.pose.bones["star"].scale.y, 1.0, "the body swells on the inhale")

    def test_star_clip_does_not_key_body(self):
        build_star_shrug(self.arm, frames=24, samples=4)
        self.assertNotIn("head", _bones_keyed(self.arm.animation_data.action))


if __name__ == "__main__":
    unittest.main()
