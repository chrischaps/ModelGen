"""Tests for the Opsroom wall panel family.

One test walks every builder: ``reset_scene`` invalidates Blender objects, so
each panel is fully checked while its scene is still alive (subTest per key).
"""

from __future__ import annotations

import unittest

from modelgen.generators.opsroom_panels import PANEL_BUILDERS
from modelgen.preview import character_bounds
from modelgen.scene import reset_scene

# Declared width/height envelopes (generous: tilts and ledges add a little).
ENVELOPES = {
    "projection_screen": (2.5, 1.9),
    "vsm_panel": (1.4, 2.5),
    "datafeed_board": (1.8, 1.4),
    "status_board": (1.8, 1.3),
    "big_screen": (1.8, 1.4),
    "crt_cluster": (1.9, 0.7),
}


class OpsroomPanelTests(unittest.TestCase):
    def test_every_panel(self):
        for key, build in PANEL_BUILDERS.items():
            with self.subTest(panel=key):
                reset_scene()
                obj = build()
                bounds = character_bounds(obj)
                mats = list(obj.data.materials)

                # Convention: one mesh, base at z=0, back at y=0, facing +Y.
                self.assertEqual(obj.type, "MESH")
                self.assertAlmostEqual(bounds.lo.z, 0.0, delta=1e-3)
                self.assertAlmostEqual(bounds.lo.y, 0.0, delta=1e-3)
                self.assertGreater(bounds.hi.y, 0.0)
                self.assertAlmostEqual(bounds.lo.x, -bounds.hi.x, delta=0.02)

                # Dimensions inside the declared envelope.
                w, h = ENVELOPES[key]
                self.assertLess(bounds.size.x, w)
                self.assertLess(bounds.size.z, h)
                self.assertGreater(bounds.size.x, w * 0.5)

                # Swappable screen material with a wired image.
                screens = [m for m in mats if m and m.name.startswith("Screen_")]
                self.assertTrue(screens, f"{key} has no Screen_ material")
                for mat in screens:
                    tex = mat.node_tree.nodes.get("ScreenTexture")
                    self.assertIsNotNone(tex, f"{mat.name} missing ScreenTexture node")
                    self.assertIsNotNone(tex.image, mat.name)

                # Screen faces span most of the 0..1 UV square.
                self.assertTrue(obj.data.uv_layers, f"{key} has no UV layer")
                screen_idx = {i for i, m in enumerate(mats)
                              if m and m.name.startswith("Screen_")}
                uv = obj.data.uv_layers.active.data
                for f in obj.data.polygons:
                    if f.material_index in screen_idx:
                        us = [uv[li].uv[0] for li in f.loop_indices]
                        vs = [uv[li].uv[1] for li in f.loop_indices]
                        self.assertGreater(max(us) - min(us), 0.5)
                        self.assertGreater(max(vs) - min(vs), 0.5)

                if key == "crt_cluster":
                    names = {m.name for m in mats if m}
                    self.assertTrue(
                        {"Screen_crt_0", "Screen_crt_1", "Screen_crt_2"} <= names
                    )


if __name__ == "__main__":
    unittest.main()
