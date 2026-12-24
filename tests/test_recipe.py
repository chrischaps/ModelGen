"""Recipes: what is written down is who comes back."""

import tempfile
import unittest
from pathlib import Path

from modelgen.cast import CAST, dressed
from modelgen.recipe import COLOURS, PLAIN, Recipe, RecipeError, hexed, light_of


class RecipeTests(unittest.TestCase):
    def test_the_twelve_come_back_from_a_file_as_they_went(self):
        with tempfile.TemporaryDirectory() as folder:
            for seed, (name, face) in enumerate(CAST.items()):
                there = Recipe(name, dressed(face, seed), ("tip_size", "cap"))
                back = Recipe.read(there.write(folder))
                self.assertEqual(back.plain(), there.plain())
                self.assertEqual(Recipe.of(back.plain()).spec, back.spec)
                for control, value in face.given:
                    self.assertAlmostEqual(back.spec.face[control], value, places=3, msg=f"{name}: {control}")

    def test_a_recipe_says_only_what_was_changed(self):
        self.assertEqual(Recipe("Nobody").text().splitlines()[1:], ['name = "Nobody"'])

    def test_names_with_marks_and_quotes_survive(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, asset in (("Maren O’Dale", "MarenODale"), ('Zoë "Fish" Ågren', "ZoeFishAgren"), ("old nan", "OldNan")):
                path = Recipe(name).write(folder)
                self.assertEqual((Recipe.read(path).name, Recipe.read(path).asset, path.name), (name, asset, f"{asset.lower()}.toml"))

    def test_a_slip_of_the_pen_is_named(self):
        for plain, said in (({"face": {"nose_lenght": 1}}, "nose_lenght"), ({"body": {"wings": 1}}, "wings"), ({"colours": {"cap": "red"}}, "red"),
                            ({"face": {"age": "old"}}, "age"), ({"face": {"age": float("nan")}}, "age"), ({"locked": ["wings"]}, "wings"),
                            ({"wears": {"scarf": "red"}}, "scarf"), ({"wears": {"hat": "crown"}}, "souwester"), ({"wears": {"hat": ["watch"]}}, "watch"), ({"hat": 1}, "hat"), ({"body": {"beard": 1}}, "beard"), ({"name": "x" * 61}, "60")):
            with self.assertRaisesRegex(RecipeError, said):
                Recipe.of(plain)

    def test_recipes_from_before_there_was_a_choice_still_open(self):
        for old, now in ((True, "full"), (False, "none")):
            recipe = Recipe.of({"name": "Old", "locked": ["beard"], "body": {"beard": old}})
            self.assertEqual((recipe.spec.wears.beard, recipe.locked), (now, ("beard",)))
            self.assertNotIn("beard", recipe.plain()["body"])
            self.assertEqual(Recipe.of(recipe.plain()), recipe)

    def test_values_past_the_end_are_held_to_it(self):
        spec = Recipe.of({"face": {"nose_out": 9}, "body": {"height": 9}}).spec
        self.assertEqual((spec.face["nose_out"], spec.height), (1.0, 1.12))

    def test_no_name_leaves_the_folder(self):
        for name in ("", "...", "Con", "lpt1", "99", "!!!"):
            with self.assertRaises(RecipeError, msg=name):
                _ = Recipe(name).stem
        self.assertEqual(Recipe("../../Windows/x").stem, "windowsx")

    def test_colours_go_there_and_back(self):
        for text in ("#000000", "#ffffff", "#a5421f", "#0a0b0c"):
            self.assertEqual(hexed(light_of(text)), text)
        self.assertEqual(Recipe.of({"colours": {c: hexed(getattr(PLAIN, c)) for c in COLOURS}}).plain()["colours"], {})


if __name__ == "__main__":
    unittest.main()
