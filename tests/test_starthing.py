import unittest
from pathlib import Path

import bpy

from modelgen.animation import rest_pose, rotate_bone
from modelgen.characters.starthing import rig_starthing, starthing_profile
from modelgen.generators.starthing import build_starthing
from modelgen.scene import reset_scene

GLB = Path(__file__).resolve().parent.parent / "output" / "starthing.glb"


def _evaluated_coords(obj):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    return [obj.matrix_world @ v.co for v in mesh.vertices]


@unittest.skipUnless(GLB.exists(), "needs output/starthing.glb")
class StarthingTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.obj = build_starthing(GLB)
        self.joints, self.bones = starthing_profile(self.obj)

    def test_star_joints_land_on_the_side_point(self):
        tip = self.joints["star_arm_tip.R"]
        self.assertTrue(0.09 <= tip[0] <= 0.14, tip)
        self.assertTrue(0.85 <= tip[2] <= 0.92, tip)
        self.assertGreater(self.joints["star_arm.R"][2], self.joints["head"][2])

    def test_rig_has_star_arms_that_move_only_the_star(self):
        arm = rig_starthing(self.obj)
        self.assertEqual(len(arm.data.bones), 25)
        self.assertEqual(arm.data.bones["star_fore.R"].parent.name, "star_arm.R")
        before = _evaluated_coords(self.obj)
        rotate_bone(arm, "star_arm.R", "X", 40.0)
        after = _evaluated_coords(self.obj)
        moved = [a for a, b in zip(before, after) if (a - b).length > 1e-3]
        self.assertTrue(moved, "star arm should deform something")
        self.assertTrue(all(p.z > 0.7 for p in moved), "only the star (z > 0.7) may move")
        self.assertTrue(any(p.x > 0.08 for p in moved), "the right point should move")
        rest_pose(arm)

    def test_star_body_leans_the_star_but_not_the_bowl(self):
        arm = rig_starthing(self.obj)
        before = _evaluated_coords(self.obj)
        rotate_bone(arm, "star", "X", -30.0)
        after = _evaluated_coords(self.obj)
        moved = [a for a, b in zip(before, after) if (a - b).length > 1e-3]
        self.assertTrue(moved, "the star body should deform something")
        self.assertTrue(all(p.z > self.joints["star_base"][2] - 1e-3 for p in moved), "only the star may move")
        self.assertTrue(any(p.z > 0.95 for p in moved), "the top point should move")
        rest_pose(arm)


if __name__ == "__main__":
    unittest.main()
