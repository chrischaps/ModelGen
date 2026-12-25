"""Complexion: freckles, blush and wrinkles lie on the skin of whoever has them, and change nobody's shape."""

import re
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from modelgen import cast  # noqa: E402
from modelgen.complexion import MOST, crease_colour, freckle_colour, lined, marks  # noqa: E402
from modelgen.face import Face  # noqa: E402
from modelgen.generators.keeper import SKIN, KeeperSpec, flushes, keeper_form  # noqa: E402
from modelgen.parts import BARE  # noqa: E402
from modelgen.recipe import Recipe, light_of  # noqa: E402
from modelgen.sitting import sit  # noqa: E402

COVERED = {"freckles": 1.0, "wrinkles": 1.0}


def strangers(n: int, **more):
    return [replace(KeeperSpec(face=cast.anybody(300 + k), wears=BARE), **more) for k in range(n)]


def off_the_skin(spec, ends) -> tuple[np.ndarray, np.ndarray]:
    """For each point, how far it is from the nearest of the face's surface, and whether that is skin rather than lip, lid or eye."""
    form = keeper_form(spec)
    p, tri, plain = np.array(form.points), [], []
    for f in form.faces:
        if f.part.split(".")[0] in ("head", "lids", "eye", "mouth", "ear", "brow"):
            for k in range(1, len(f.verts) - 1):
                tri.append((f.verts[0], f.verts[k], f.verts[k + 1]))
                plain.append(f.part == "head" or (f.part == "mouth" and f.region == "skin"))
    a, b, c = (p[np.array(tri)[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]
    out = []
    for e in ends:
        off = ((e - a) * n).sum(axis=1)
        q = e - off[:, None] * n
        inside = np.all([(np.cross(v - u, q - u) * n).sum(axis=1) >= -1e-12 for u, v in ((a, b), (b, c), (c, a))], axis=0)
        far = np.where(inside, np.abs(off), np.inf)
        for u, v in ((a, b), (b, c), (c, a)):
            t = np.clip(((e - u) * (v - u)).sum(axis=1) / np.maximum(((v - u) ** 2).sum(axis=1), 1e-15), 0, 1)
            far = np.minimum(far, np.linalg.norm(e - u - t[:, None] * (v - u), axis=1))
        out.append((far.min(), plain[int(far.argmin())]))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


class ComplexionTests(unittest.TestCase):
    def test_none_of_it_moves_a_vertex(self):
        plain = KeeperSpec(face=cast.CAST["pip"])
        for name, c in SKIN.items():
            for end in (c.low, c.high):
                self.assertTrue(np.array_equal(keeper_form(replace(plain, **{name: end})).points, keeper_form(plain).points), name)

    def test_every_control_does_something(self):
        spec = KeeperSpec(face=cast.CAST["clerk"], wears=BARE)
        look = lambda s: (marks(s)["freckle"].tobytes(), marks(s)["crease"].tobytes(), str(flushes(s)))                   # noqa: E731
        for name, c in SKIN.items():
            self.assertNotEqual(look(replace(spec, **{name: c.low})), look(replace(spec, **{name: c.high})), name)

    def test_freckles_are_on_the_face_and_not_on_an_eye_or_a_lip(self):
        for k, spec in enumerate(strangers(25, freckles=1.0)):
            far, skin = off_the_skin(spec, marks(spec)["freckle"][:, :3])
            self.assertGreater(len(far), 0.7 * MOST, k)
            self.assertLess(far.max(), 0.0004, k)
            self.assertTrue(skin.all(), f"stranger {k}: {(~skin).sum()} freckles on a lid or a lip")

    def test_a_freckle_stays_where_it_is_as_others_come(self):
        spec = KeeperSpec(face=cast.CAST["pip"])
        few, many = (marks(replace(spec, freckles=f))["freckle"] for f in (0.4, 1.0))
        self.assertLess(len(few), len(many))
        self.assertTrue(np.array_equal(few, many[: len(few)]))

    def test_wrinkles_come_with_years_and_not_to_children(self):
        def depth(age, wrinkles=0.0):
            return np.abs(marks(KeeperSpec(face=Face.of({"age": age}), wrinkles=wrinkles))["crease"][:, 7]).sum()
        ages = [depth(a) for a in (8, 25, 45, 65, 85)]
        self.assertEqual(ages[:2], [0.0, 0.0])
        self.assertEqual(ages, sorted(ages))
        self.assertGreater(ages[-1], 3 * ages[2])
        self.assertGreater(depth(45, 1.0), depth(45))
        self.assertLess(depth(85, -1.0), 0.5 * depth(85))
        self.assertLess(lined(KeeperSpec(face=Face.of({"age": 6}), wrinkles=1.0)), 0.15)

    def test_creases_follow_the_skin(self):
        for k, spec in enumerate(strangers(20, wrinkles=1.0)):
            rows = marks(spec)["crease"]
            if len(rows):                                   # each reaches about 2 mm to either side of its line, so this much off is still on somebody's face
                middle = (rows[:, :3] + rows[:, 3:6]) / 2
                far, _ = off_the_skin(spec, middle)
                self.assertLess(np.percentile(far, 90), 0.0014, k)
                self.assertLess(far.max(), 0.0034, k)

    def test_marks_show_on_any_skin_and_shout_on_none(self):
        for skin in map(light_of, cast.SKINS):
            for colour in (freckle_colour(skin), crease_colour(skin)):
                share = np.array(colour) / np.array(skin)
                self.assertTrue((share < 0.6).all() and (share > 0.2).all(), skin)

    def test_somebody_from_before_there_was_a_skin_table_is_as_they_were(self):
        old = {"name": "Old", "face": {"age": 40}, "colours": {"skin": "#93603f"}}
        spec = Recipe.of(old).spec
        self.assertEqual([getattr(spec, n) for n in SKIN], [0.0, 0.0, 0.0])
        self.assertEqual(Recipe.of(old).plain()["skin"], {})

    def test_the_skin_table_is_kept_held_and_can_be_locked(self):
        recipe = Recipe.of({"name": "A", "locked": ["freckles"], "skin": {"freckles": 9, "blush": -0.5}})
        self.assertEqual((recipe.spec.freckles, recipe.spec.blush, recipe.locked), (1.0, -0.5, ("freckles",)))
        self.assertEqual(recipe.plain()["skin"], {"freckles": 1.0, "blush": -0.5})
        self.assertIn("[skin]", recipe.text())

    def test_the_page_draws_the_marks_that_are_painted(self):
        spec = replace(cast.member("nan"), freckles=0.5)
        on, sitter = marks(spec), sit(spec, spec.wears)
        n = len(on["freckle"])
        self.assertTrue(np.array_equal(sitter.marks[:n], on["freckle"]))
        self.assertTrue(np.array_equal(sitter.marks[n:, :7], on["crease"][:, :7]))
        self.assertTrue((sitter.marks[:n, 7] > 0).all() and (sitter.marks[n:, 7] < 0).all())

    def test_the_page_has_room_for_them_all(self):
        """It keeps marks by the square of the face they are in, and counts them in a byte."""
        side, deep = map(int, re.search(r"SIDE = (\d+), DEEP = (\d+)", (REPO / "tools/creator_page/stage.js").read_text(encoding="utf-8")).groups())
        for spec in strangers(40, **COVERED):
            m = np.concatenate(list(marks(spec).values()))
            self.assertLess(len(m), 255)
            r = (1.6 * m[:, 6] + 0.0004)[:, None]
            low, high = np.minimum(m[:, [0, 2]], m[:, [3, 5]]) - r, np.maximum(m[:, [0, 2]], m[:, [3, 5]]) + r
            to = lambda v: np.minimum(side - 1, np.floor((v - low.min(axis=0)) * side / (high.max(axis=0) - low.min(axis=0)))).astype(int)      # noqa: E731,B023
            cells = np.zeros((side, side), int)
            for a, b in zip(to(low), to(high)):
                cells[a[0]:b[0] + 1, a[1]:b[1] + 1] += 1
            self.assertLessEqual(cells.max(), deep)


if __name__ == "__main__":
    unittest.main()
