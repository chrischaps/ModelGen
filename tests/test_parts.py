"""Parts: anything on one shelf goes with anything on another, on anybody's head."""

import unittest
from dataclasses import replace

import numpy as np

from modelgen.acting import range_of_motion
from modelgen.asset import BUDGETS
from modelgen.cast import CAST, anybody
from modelgen.face import Face
from modelgen.flex import FAR, Limits, flex
from modelgen.form import Form
from modelgen.generators.keeper import KeeperSpec, keeper_form, keeper_skeleton
from modelgen.head import head_of
from modelgen.parts import SHELF, STUFF, Fit, Wears, dressed_as, key_of, wear, wears_of
from modelgen.sculpt import eased
from modelgen.skeleton import Move, turn
from modelgen.skin import matrix

PEOPLE = {**CAST, **{f"stranger {k}": eased(anybody(k)) for k in (5, 22, 43, 52, 63, 66)}}         # the numbered ones were the hardest of seventy
BUSY = Wears(hat="straw", haircut="plaits", beard="full", brows="awnings", glasses="round")
CUTS = [c for c in SHELF["haircut"] if c != "none"]


def on(face: Face, detail: int = 0, only=None, **names) -> Fit:
    """An ordinary head with some things on it, and nothing else made."""
    fit = Fit(Form("part"), head_of(face), detail, wears_of(names, Wears(hat="none", haircut="none", beard="none")))
    wear(fit, only or list(names))
    return fit


def points(fit: Fit, part: str) -> np.ndarray:
    return np.array(fit.form.points)[fit.form.grids[part].ids]


def through_scalp(fit: Fit) -> float:
    """How near the middle of any face of the hair comes to the skin: below nothing, the scalp shows."""
    p = points(fit, "hair")[1:-1]                      # its first ring is under a hat or at the crown, its last goes in
    return float(fit.head.near((p[:-1, :-1] + p[:-1, 1:] + p[1:, 1:] + p[1:, :-1]) / 4).min())


def through_hat(fit: Fit) -> float:
    """How far hair above the hat line comes out past the hat, seen from the middle of the skull."""
    p = points(fit, "hair").reshape(-1, 3)
    p = p[p[:, 2] > fit.line(np.arctan2(p[:, 0], p[:, 1])) + 0.001]
    if not len(p):
        return 0.0
    hat = points(fit, "cap")[1:].reshape(-1, 3) - fit.head.middle
    far = np.linalg.norm(hat, axis=1)
    near = ((p - fit.head.middle) / np.linalg.norm(p - fit.head.middle, axis=1)[:, None]) @ (hat / far[:, None]).T
    return float((np.linalg.norm(p - fit.head.middle, axis=1) - far[near.argmax(axis=1)]).max())


class FitTests(unittest.TestCase):
    def test_every_part_is_sound_on_everybody(self):
        for who, face in PEOPLE.items():
            for detail in (0, 1):
                for kind, shelf in SHELF.items():
                    for name in shelf:
                        for hat in ("none", "watch") if kind == "haircut" else ("none",):
                            fit = on(face, detail, [kind], **{"hat": hat, kind: name})
                            self.assertEqual(fit.form.problems(), [], f"{who}: {name} {hat} at level {detail}")

    def test_hair_hides_the_scalp_and_hats_hide_the_hair(self):
        for who, face in PEOPLE.items():
            for cut in CUTS:
                self.assertGreater(through_scalp(on(face, haircut=cut)), 0.0002, f"{who}: {cut}")
                for hat in ("watch", "straw", "peaked"):
                    fit = on(face, hat=hat, haircut=cut)
                    self.assertGreater(through_scalp(fit), 0.0002, f"{who}: {cut} under {hat}")
                    self.assertLess(through_hat(fit), 0.0015, f"{who}: {cut} under {hat}")

    def test_those_checks_can_fail(self):
        fit = on(CAST["nan"], hat="watch", haircut="bob")
        ids, middle = fit.form.grids["hair"].ids, fit.head.middle
        for v in ids[1:3].ravel():
            fit.form.points[v] = middle + (fit.form.points[v] - middle) * 1.15
        self.assertGreater(through_hat(fit), 0.002)
        for v in ids[1:3].ravel():
            fit.form.points[v] = middle + (fit.form.points[v] - middle) * 0.75
        self.assertLess(through_scalp(fit), 0.0)

    def test_what_is_gathered_behind_stays_under_the_brim(self):
        for who, face in PEOPLE.items():
            for hat in ("straw", "souwester"):
                for cut, part in (("bun", "bun"), ("tail", "tail")):
                    fit = on(face, hat=hat, haircut=cut)
                    rings = points(fit, "cap")[1:4]
                    brim = np.concatenate([a + (b - a) * t for a, b in zip(rings, rings[1:]) for t in np.linspace(0, 1, 8)])
                    for p in points(fit, part).reshape(-1, 3):
                        away = np.linalg.norm(brim[:, :2] - p[:2], axis=1)
                        if away.min() < 0.010:
                            self.assertLess(p[2], brim[away.argmin(), 2] + 0.0005, f"{who}: {cut} through a {hat}")

    def test_a_bob_covers_the_ears(self):
        for who, face in PEOPLE.items():
            fit = on(face, haircut="bob")
            hair, head = points(fit, "hair")[:-1], fit.head
            ear = head.plan(head.ear_rings()[2:4].reshape(-1, 3))
            hang = hair.reshape(-1, 3)
            for side in (1, -1):
                tips = ear * (side, 1, 1)
                out = hang[np.sign(hang[:, 0]) == side]
                for tip in tips[::5]:
                    near = out[np.argsort(np.linalg.norm(out[:, 1:] - tip[1:], axis=1))[:4]]
                    self.assertGreater(np.abs(near[:, 0]).max(), abs(tip[0]) - 0.001, f"{who}'s ear shows")

    def test_glasses_touch_neither_skin_nor_eye(self):
        for who, face in PEOPLE.items():
            for style in ("round", "square", "half"):
                fit = on(face, glasses=style, brows="plain")
                for part in ("rim.R", "rim.L", "bridge"):
                    line = points(fit, part).mean(axis=1)
                    self.assertGreater(fit.head.near(line).min(), 0.0004, f"{who}: {style} {part}")
                    for side in (1, -1):
                        self.assertGreater(np.linalg.norm(line - fit.head.spot("eye", side), axis=1).min(), 1.05 * fit.head.ball, f"{who}: {style}")


class TogetherTests(unittest.TestCase):
    def test_the_heaviest_outfit_is_within_budget(self):
        for detail, most in ((0, BUDGETS["character"].triangles), (1, 0.35 * BUDGETS["character"].triangles)):
            heavy = {kind: max(shelf, key=lambda name: on(Face(), detail, [kind], **{"hat": "watch", kind: name}).form.triangles) for kind, shelf in SHELF.items()}
            form = keeper_form(KeeperSpec(face=Face(), wears=Wears(**heavy)), detail)
            self.assertLess(form.triangles, most, heavy)
            self.assertEqual(form.problems(), [])

    def test_everybody_in_one_outfit_has_one_mesh_and_one_set_of_weights(self):
        bones = keeper_skeleton().names
        for detail in (0, 1):
            a, b = (keeper_form(KeeperSpec(face=CAST[n], wears=BUSY), detail) for n in ("pip", "admiral"))
            self.assertEqual([f.verts for f in a.faces], [f.verts for f in b.faces])
            np.testing.assert_allclose(matrix(a, bones), matrix(b, bones), atol=1e-12)

    def test_every_point_that_is_worn_has_its_weights(self):
        for cut, beard, hat in zip(CUTS * 2, list(SHELF["beard"]) * 3, list(SHELF["hat"]) * 3):
            form = keeper_form(KeeperSpec(wears=Wears(hat=hat, haircut=cut, beard=beard, glasses="square")))
            total = matrix(form, keeper_skeleton().names)[sorted({v for f in form.faces for v in f.verts})].sum(axis=1)
            np.testing.assert_allclose(total, 1.0, atol=1e-9)

    def test_parts_go_through_the_range_of_motion_together(self):
        s = keeper_skeleton()
        poses = {n: p for n, p in range_of_motion(s).items() if n in ("looking up", "stooping", "twisting", "leaning")}
        pairs = [(cut, beard, hat) for cut, beard, hat in zip(CUTS * 2, list(SHELF["beard"]) * 3, list(SHELF["hat"]) * 3)]
        for cut, beard, hat in pairs:
            wears = Wears(hat=hat, haircut=cut, beard=beard, glasses="round")
            for detail, limits in enumerate((Limits(), FAR)):
                bad = [p for t in flex(keeper_form(KeeperSpec(wears=wears), detail), s, poses) for p in t.problems(limits)]
                self.assertEqual(bad, [], key_of(wears))

    def test_a_beard_opens_with_the_mouth(self):
        s = keeper_skeleton()
        shout = {"shouting": {"jaw": Move(turn("x", -14))}}
        for beard in ("full", "short", "chin", "chops"):
            for detail, limits in enumerate((Limits(), FAR)):
                form = keeper_form(KeeperSpec(wears=Wears(beard=beard)), detail)
                worn = [part for part in form.grids if part.startswith(("beard", "whiskers"))]
                shouting = flex(form, s, shout, parts=worn)[0]
                self.assertEqual(shouting.problems(limits), [], f"{beard} at level {detail}")
                ids = np.unique(np.concatenate([form.grids[p].ids.ravel() for p in worn]))
                moved = np.linalg.norm(shouting.points[ids] - np.array(form.points)[ids], axis=1)
                self.assertGreater(moved.max(), 0.004, beard)                            # it does go with the jaw
                if beard != "chin":                                                      # which is all on the jaw
                    self.assertLess(moved.min(), 0.002, beard)                           # and stays on the cheek


class ShelfTests(unittest.TestCase):
    def test_a_key_stands_for_one_outfit(self):
        self.assertEqual(dressed_as(key_of(BUSY)), BUSY)
        for shelf in SHELF.values():
            for name in shelf:
                self.assertRegex(name, "^[a-z]+$")
        for wrong in ("", "none", "none-none-none-none-monocle", None):
            with self.assertRaises(KeyError):
                dressed_as(wrong)

    def test_every_region_says_what_it_is_made_of(self):
        plain = set(on(Face(), haircut="none").form.regions)
        for kind, shelf in SHELF.items():
            for name in shelf:
                self.assertLessEqual(set(on(Face(), 0, [kind], **{kind: name}).form.regions) - plain, set(STUFF), name)

    def test_a_brow_can_be_changed_and_the_rest_left(self):
        self.assertEqual(wears_of({"brows": "fine"}, BUSY), replace(BUSY, brows="fine"))
        with self.assertRaisesRegex(KeyError, "watch"):
            wears_of({"hat": "crown"})


if __name__ == "__main__":
    unittest.main()
