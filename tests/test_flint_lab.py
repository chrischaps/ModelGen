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


class OrderTests(unittest.TestCase):
    def test_orders_become_a_script_and_balls_a_scene(self):
        import tempfile

        before = lab.OUTPUT, lab.LAB
        with tempfile.TemporaryDirectory() as folder:
            lab.OUTPUT, lab.LAB = Path(folder), Path(folder) / "flint"
            try:
                (lab.LAB / "scripts").mkdir(parents=True)
                entity = tomllib.loads(lab.orders("Helm=to_port,Gun=0.5"))
                said = (lab.LAB / "scripts" / entity["entities"]["lab_orders"]["script"]["source"]).read_text(encoding="utf-8")
                self.assertIn('part: "Helm", to: "to_port"', said)
                self.assertIn('part: "Gun", to: 0.5', said)
                (Path(folder) / "boat.parts.toml").write_text('[parts.Hull]\nnode = "Hull"\n[parts.Hull.points]\ndeck = [0, 1, 2]\n[parts.Oar]\nparent = "Hull"\n', encoding="utf-8")
                text, spots = lab.drop("boat", high=0.5)
                self.assertEqual(spots, {"ball_deck": (0, 1, 2)})
                self.assertEqual(tomllib.loads(text)["entities"]["ball_deck"]["transform"]["position"], [0, 1.5, 2])
                lab.height_of, real = (lambda _name: (10.0, 5.0)), lab.height_of
                try:
                    scene = tomllib.loads(Path(lab.walk("boat", "day")[2]).read_text(encoding="utf-8"))
                finally:
                    lab.height_of = real
                body = scene["entities"]["player"]
                feet = body["transform"]["position"][1] - body["collider"]["size"][1] / 2
                self.assertAlmostEqual(feet, 1.05)                                            # on the deck, not in it
                eye = body["transform"]["position"][1] + 0.85 * body["character_controller"]["height"] - feet
                self.assertAlmostEqual(eye, lab.EYE, places=2)                                # they stood 2.2 m tall
                self.assertTrue(all((lab.LAB / "input.toml").read_text(encoding="utf-8").count(k) == 1 for k in lab.KEYS.values()))
                self.assertNotIn("ASSET", (lab.LAB / "scripts" / "aboard.rhai").read_text(encoding="utf-8"))
            finally:
                lab.OUTPUT, lab.LAB = before


if __name__ == "__main__":
    unittest.main()
