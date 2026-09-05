"""Tests for the Opsroom hexagonal shell."""

from __future__ import annotations

import unittest

from modelgen.generators.opsroom_shell import build_opsroom_shell
from modelgen.preview import character_bounds
from modelgen.scene import reset_scene


class OpsroomShellTests(unittest.TestCase):
    def test_hexagon_dimensions_and_materials(self):
        reset_scene()
        obj = build_opsroom_shell()
        bounds = character_bounds(obj)
        # Flat walls face +/-Y (across flats), corners on +/-X (across corners).
        self.assertAlmostEqual(bounds.size.y, 10.0, delta=0.02)
        self.assertAlmostEqual(bounds.size.x, 11.547, delta=0.05)
        self.assertAlmostEqual(bounds.hi.z, 3.2, delta=0.02)
        self.assertAlmostEqual(bounds.lo.z, 0.0, delta=1e-3)
        names = {m.name for m in obj.data.materials if m}
        for key in ("walnut", "carpet", "panel_black", "cream", "downlight_warm"):
            self.assertIn(key, names)

    def test_ceiling_can_be_omitted(self):
        reset_scene()
        obj = build_opsroom_shell(include_ceiling=False)
        names = {m.name for m in obj.data.materials if m}
        self.assertNotIn("downlight_warm", names)
        self.assertNotIn("cream", names)
        # Walls still reach full height.
        self.assertAlmostEqual(character_bounds(obj).hi.z, 3.2, delta=0.02)

    def test_invalid_args_rejected(self):
        reset_scene()
        for kwargs in ({"across_flats": 0.0}, {"height": -1.0}):
            with self.assertRaises(ValueError):
                build_opsroom_shell(**kwargs)


if __name__ == "__main__":
    unittest.main()
