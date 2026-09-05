import json
import os
import tempfile
import unittest
from pathlib import Path

import bpy

from modelgen.animation import (
    action_fcurves,
    remove_bone_channels,
    key_sampled_loop,
    layer_actions,
    new_action,
    push_down,
    rotate_bone,
    use_euler_rotation,
)
from modelgen.export import export_gltf
from modelgen.generators.stick_figure import stick_figure_joints, stick_figure_proportions
from modelgen.rigging import build_humanoid_armature
from modelgen.scene import reset_scene


def _bones_keyed(action):
    return {fc.data_path.split('"')[1] for fc in action_fcurves(action)}


class AnimationLayerTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.arm = build_humanoid_armature(stick_figure_joints(stick_figure_proportions()))

    def _clip(self, bone, degrees, name, bones=None):
        new_action(self.arm)
        use_euler_rotation(self.arm, [bone])
        key_sampled_loop(self.arm, 1, 25, 3, lambda p: rotate_bone(self.arm, bone, "X", degrees), bones=bones)
        action = self.arm.animation_data.action
        action.name = name
        return action

    def test_bones_filter_keys_only_those_bones(self):
        everything = self._clip("head", 30, "Body")
        self.assertIn("hand.R", _bones_keyed(everything))
        only_hand = self._clip("hand.R", 45, "Hand", bones=["hand.R"])
        self.assertEqual(_bones_keyed(only_hand), {"hand.R"})

    def test_push_down_makes_a_track_and_frees_the_action(self):
        action = self._clip("head", 30, "Body")
        strip = push_down(self.arm, action)
        ad = self.arm.animation_data
        self.assertIsNone(ad.action)
        self.assertEqual(len(ad.nla_tracks), 1)
        self.assertIs(strip.action, action)
        self.assertEqual(strip.blend_type, "REPLACE")
        self.assertFalse(strip.use_sync_length)

    def test_replace_layer_overrides_only_its_channels(self):
        body = self._clip("head", 30, "Body")
        overlay = self._clip("hand.R", 45, "Hand", bones=["hand.R"])
        layer_actions(self.arm, body, overlay, blend="REPLACE")
        bpy.context.scene.frame_set(10)
        pb = self.arm.pose.bones
        self.assertAlmostEqual(pb["head"].rotation_euler.x, 0.5236, places=2)
        self.assertAlmostEqual(pb["hand.R"].rotation_euler.x, 0.7854, places=2)

    def test_remove_bone_channels(self):
        body = self._clip("head", 30, "Body")
        self.assertIn("hand.R", _bones_keyed(body))
        removed = remove_bone_channels(body, ["hand.R", "hand.L"])
        self.assertGreater(removed, 0)
        self.assertNotIn("hand.R", _bones_keyed(body))
        self.assertIn("head", _bones_keyed(body))

    def test_gltf_actions_unsampled_keeps_layers_sparse(self):
        body = self._clip("head", 30, "Body")
        remove_bone_channels(body, ["hand.R"])
        overlay = self._clip("hand.R", 45, "Hand", bones=["hand.R"])
        layer_actions(self.arm, body, overlay, blend="REPLACE")
        with tempfile.TemporaryDirectory() as tmp:
            path = export_gltf(Path(tmp) / "sparse.gltf", animation_mode="ACTIONS", sampled=False)
            data = json.loads(path.read_text(encoding="utf-8"))
        nodes = data["nodes"]
        by_name = {
            a["name"]: {nodes[c["target"]["node"]]["name"] for c in a["channels"]}
            for a in data["animations"]
        }
        self.assertEqual(by_name["Hand"], {"hand.R"})
        self.assertIn("head", by_name["Body"])
        self.assertNotIn("hand.R", by_name["Body"])

    def test_gltf_nla_tracks_export_separate_or_baked(self):
        for blend, expected in (("REPLACE", 2), ("COMBINE", 1)):
            with self.subTest(blend=blend):
                self.setUp()
                body = self._clip("head", 30, "Body")
                overlay = self._clip("hand.R", 45, "Hand", bones=["hand.R"])
                layer_actions(self.arm, body, overlay, blend=blend)
                with tempfile.TemporaryDirectory() as tmp:
                    path = export_gltf(Path(tmp) / f"layers_{blend}.gltf", animation_mode="NLA_TRACKS")
                    data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(len(data.get("animations", [])), expected)


if __name__ == "__main__":
    unittest.main()
