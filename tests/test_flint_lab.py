"""The lab's scenes: what light an asset is looked at in."""

import sys
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import flint_lab as lab  # noqa: E402


class LightTests(unittest.TestCase):
    def setUp(self):
        self.scenes = {name: tomllib.loads(lab.surroundings(name)) for name in lab.LIGHT}

    def test_shade_is_written_where_flint_listens(self):
        """On the sky. An ``[environment]`` under a sky is not heard, and a sky that says nothing lights noon and night alike."""
        for name, scene in self.scenes.items():
            self.assertNotIn("environment", scene, name)
            sky = scene["entities"]["sky"]["sky"]
            self.assertEqual(sky["ambient_sky"][:3], list(lab.LIGHT[name]["shade"][0]))
            self.assertEqual(sky["ambient_ground"][:3], list(lab.LIGHT[name]["shade"][1]))
        day, dusk = (sum(self.scenes[n]["entities"]["sky"]["sky"]["ambient_sky"][:3]) for n in ("day", "dusk"))
        self.assertGreater(day, 2 * dusk)

    def test_dusk_has_light_that_shines_in_a_face(self):
        """From in front (-z) or beside, not only from overhead: shade has no shine, and dark skin is half shine."""
        lights = [e["light"] for e in self.scenes["dusk"]["entities"].values() if "light" in e]
        self.assertTrue(any(l["direction"][1] < 0.3 and l["direction"][2] < 0.1 and l["intensity"] > 1.0 for l in lights))
        self.assertLessEqual(len(lights), 4)            # as many directional lights as Flint draws


if __name__ == "__main__":
    unittest.main()
