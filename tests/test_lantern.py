"""The storm lantern: the first asset through the named-geometry pipeline, and the
checks that every asset now goes through."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np

from modelgen.gamecheck import check_asset, read_glb
from modelgen.generators.lantern import LanternSpec, build_lantern, lantern_form, lantern_spec
from modelgen.scene import reset_scene


def rewrite(source: Path, target: Path, change) -> Path:
    """A copy of a .glb with its JSON passed through ``change``."""
    data = source.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20: 20 + size])
    change(gltf)
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + size:]
    target.write_bytes(b"glTF" + struct.pack("<II", 2, 20 + len(text) + len(rest)) +
                       struct.pack("<I4s", len(text), b"JSON") + text + rest)
    return target


class LanternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.made = build_lantern(cls.out, size=128, samples=4)
        cls.gltf, cls.blob = read_glb(cls.made.glb)
        image = bpy.data.images.load(str(cls.made.atlas.metallic_roughness))
        flat = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(flat)
        cls.metal = flat.reshape(-1, 4)[:, 2]

    @classmethod
    def tearDownClass(cls):
        reset_scene()
        for image in list(bpy.data.images):
            bpy.data.images.remove(image)
        cls.tmp.cleanup()

    def loose_spec(self):
        return lantern_spec().allowing(texels_per_metre=(50, 5000))   # a small test atlas

    def test_every_level_is_sound_and_much_lighter(self):
        forms = [lantern_form(detail=d) for d in range(3)]
        for form in forms:
            self.assertEqual(form.problems(), [])
        tris = [f.triangles for f in forms]
        self.assertLessEqual(tris[0], 3000)
        self.assertLess(tris[1], tris[0] * 0.55)
        self.assertLess(tris[2], tris[1] * 0.35)

    def test_ships_inside_its_budget(self):
        report = check_asset(self.made.glb, self.loose_spec())
        self.assertTrue(report.ok, report.summary())
        self.assertEqual([m.materials for m in report.meshes], [2, 2, 2])
        self.assertEqual(self.made.switches, sorted(self.made.switches))

    def test_atlas_holds_metal_and_the_flame_glows(self):
        self.assertGreater((self.metal > 0.9).mean(), 0.05)     # brass and steel
        self.assertGreater((self.metal < 0.1).mean(), 0.3)      # enamel and wood
        body = next(m for m in self.gltf["materials"] if m["name"] == "Lantern")
        self.assertIn("emissiveTexture", body)
        self.assertAlmostEqual(body["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"], LanternSpec.glow)
        glass = next(m for m in self.gltf["materials"] if m["name"] == "Lantern_glass")
        self.assertEqual(glass["alphaMode"], "BLEND")

    def test_every_texture_has_its_own_name(self):
        names = [i["name"] for i in self.gltf["images"]]
        self.assertEqual(len(names), len(set(names)), names)

    def test_check_catches_the_blue_hero(self):
        """Images that share a name: the engine used the normal map as the skin."""
        def same_names(gltf):
            for image in gltf["images"]:
                image["name"] = "Hero.bake"

        report = check_asset(rewrite(self.made.glb, self.out / "blue.glb", same_names), self.loose_spec())
        self.assertIn("all named 'Hero.bake'", "\n".join(report.problems))

    def test_check_holds_the_budget(self):
        tight = self.loose_spec().allowing(triangles=500, materials=1, texture_mib=0.1, levels=4)
        text = "\n".join(check_asset(self.made.glb, tight).problems)
        for words in ("budget is 500", "2 materials", "MiB of textures", "needs 4"):
            self.assertIn(words, text)
        coarse = lantern_spec().allowing(texels_per_metre=(2000, 5000))
        self.assertIn("texels a metre", "\n".join(check_asset(self.made.glb, coarse).problems))

    def test_prefab_puts_the_light_in_the_flame(self):
        import tomllib

        prefab = tomllib.loads(self.made.prefab.read_text(encoding="utf-8"))
        self.assertEqual(prefab["entities"]["lantern"]["model"]["asset"], "lantern")
        self.assertAlmostEqual(prefab["entities"]["flame"]["transform"]["position"][1], LanternSpec().sockets["flame"][2])


if __name__ == "__main__":
    unittest.main()
