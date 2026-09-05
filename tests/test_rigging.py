import math
import unittest

import bpy

from modelgen.generators.stick_figure import (
    build_stick_figure,
    stick_figure_joints,
    stick_figure_proportions,
)
from modelgen.rigging import HUMANOID_BONES, build_humanoid_armature, rig_humanoid
from modelgen.scene import reset_scene


def _evaluated_coords(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    return [obj.matrix_world @ v.co for v in mesh.vertices]


class RiggingTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.joints = stick_figure_joints(stick_figure_proportions())

    def test_armature_is_symmetric_humanoid(self):
        arm = build_humanoid_armature(self.joints)
        self.assertEqual(arm.type, "ARMATURE")
        names = {b.name for b in arm.data.bones}
        for bone, *_ in HUMANOID_BONES:
            self.assertIn(bone, names)
            if bone.endswith(".R"):
                self.assertIn(bone[:-2] + ".L", names)
        r, l = arm.data.bones["hand.R"], arm.data.bones["hand.L"]
        self.assertAlmostEqual(r.head_local.x, -l.head_local.x, places=5)
        self.assertEqual(arm.data.bones["forearm.R"].parent.name, "upper_arm.R")
        self.assertEqual(arm.data.bones["hips"].parent.name, "root")
        root = arm.data.bones["root"]
        self.assertIsNone(root.parent)
        self.assertFalse(root.use_deform, "root is a motion bone, not a deform bone")
        self.assertGreater(root.tail_local.y, root.head_local.y, "root points forward (+Y)")
        self.assertEqual(len(arm.data.bones), 20)

    def test_missing_joint_rejected(self):
        joints = dict(self.joints)
        del joints["toe.R"]
        with self.assertRaises(ValueError):
            build_humanoid_armature(joints)

    def test_attach_adds_modifier_and_weights(self):
        obj = build_stick_figure()
        arm = rig_humanoid(obj, self.joints)
        self.assertIs(obj.parent, arm)
        self.assertEqual([m.type for m in obj.modifiers], ["MIRROR", "SUBSURF", "ARMATURE"])
        self.assertIs(obj.modifiers[-1].object, arm)
        self.assertTrue(obj.modifiers[0].use_mirror_vertex_groups)
        groups = {g.name for g in obj.vertex_groups}
        self.assertIn("thigh.R", groups)
        self.assertNotIn("root", groups, "non-deforming root gets no vertex group")
        unweighted = [v.index for v in obj.data.vertices if not any(g.weight > 0 for g in v.groups)]
        self.assertEqual(unweighted, [], "every vertex should be skinned")

    def test_posing_moves_both_feet(self):
        obj = build_stick_figure()
        arm = rig_humanoid(obj, self.joints)
        before = _evaluated_coords(obj)
        feet_before = [c for c in before if c.z < 0.05]
        self.assertTrue(any(c.x < 0 for c in feet_before) and any(c.x > 0 for c in feet_before))

        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="POSE")
        for side in ("R", "L"):
            arm.pose.bones[f"thigh.{side}"].rotation_mode = "XYZ"
            arm.pose.bones[f"thigh.{side}"].rotation_euler.x = math.radians(60)
        bpy.ops.object.mode_set(mode="OBJECT")

        after = _evaluated_coords(obj)
        # Both legs (mirrored side included) swing, thanks to mirrored vertex groups.
        for sign in (-1, 1):
            leg_idx = [i for i, c in enumerate(before) if c.z < 0.5 and sign * c.x > 0.02]
            self.assertTrue(leg_idx)
            mean_move = sum((before[i] - after[i]).length for i in leg_idx) / len(leg_idx)
            self.assertGreater(mean_move, 0.1)
        # The head stays put: only the thighs were posed.
        head_idx = [i for i, c in enumerate(before) if c.z > 1.5]
        self.assertLess(max((before[i] - after[i]).length for i in head_idx), 1e-3)
