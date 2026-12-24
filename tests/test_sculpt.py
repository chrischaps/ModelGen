"""Shaping by hand: a point goes where it is pulled, and what is locked stays put."""

import random
import unittest
from dataclasses import replace
from itertools import combinations, product

import numpy as np

from modelgen.cast import CAST
from modelgen.face import CONTROLS, Face
from modelgen.generators import keeper as K
from modelgen.generators.keeper import BODY, KeeperSpec
from modelgen.parts import BARE, CLOTHES, SHELF, Wears
from modelgen.sculpt import Grips, eased, faults, like, pull
from modelgen.sitting import dress_of, plan, sit, where

NOSE = ("nose_out", "nose_length", "nose_crook", "tip_angle", "tip_size", "nose_width")
MOUTH = ("mouth_width", "mouth_height", "mouth_corners", "mouth_out")
SIDE = (1.0, 0.0, 0.0)
SHAVEN = Wears(beard="none")
OUTFITS = (Wears(), SHAVEN, BARE, Wears("straw", "plaits", "chops", "awnings", "half"), Wears("none", "bob", "chin", "fine", "square"))


def folded() -> Face:
    """Everything at one end or the other, and too far for skin to bear."""
    for seed in range(60):
        dice = random.Random(seed)
        face = Face.of({n: dice.choice((c.low, c.high)) for n, c in CONTROLS.items()})
        if faults(face):
            return face
    raise AssertionError("no such face folds any more: find another way to test easing")


class PullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grips = Grips.measure(NOSE + MOUTH)
        cls.spec = KeeperSpec(face=CAST["singer"])
        cls.plan = plan(SHAVEN)
        nose = np.array(sit(cls.spec, SHAVEN).spots["nose"])
        cls.point = int(np.argmin([np.linalg.norm(p - nose) if h and h[0] == "head" else 9 for p, h in zip(sit(cls.spec, SHAVEN).points, cls.plan.handles)]))

    def _pulled(self, by, locked=()):
        at = where(self.spec, SHAVEN, self.point)
        to = at(self.spec.face) + np.array(by)
        face, *_ = pull(self.spec.face, self.plan.handles[self.point], to, at, self.grips, facing=SIDE, locked=locked, turns=3)
        return face, float(np.linalg.norm((at(face) - to)[1:]))

    def test_the_nose_goes_where_it_is_pulled(self):
        for by in ((0, 0.004, 0), (0, -0.003, 0), (0, 0.002, 0.003)):
            face, missed = self._pulled(by)
            self.assertLess(missed, 0.0006, by)
            moved = {n for n in CONTROLS if abs(face[n] - self.spec.face[n]) > 1e-6}
            self.assertTrue(moved & set(NOSE), moved)

    def test_a_lock_holds_against_a_pull(self):
        face, _ = self._pulled((0, 0.004, 0.002), locked=("nose_out", "tip_angle"))
        for name in ("nose_out", "tip_angle"):
            self.assertEqual(face[name], self.spec.face[name])
        self.assertNotEqual(face, self.spec.face)

    def test_nothing_is_pulled_past_its_end(self):
        face, _ = self._pulled((0, 0.2, 0.2))
        for name, control in CONTROLS.items():
            self.assertTrue(control.low <= face[name] <= control.high, name)


class EaseTests(unittest.TestCase):
    def test_a_folded_face_is_brought_back_and_a_sound_one_left(self):
        face = folded()
        self.assertEqual(faults(eased(face)), [])
        self.assertIs(eased(CAST["nan"]), CAST["nan"])

    def test_easing_leaves_what_is_locked(self):
        face = folded()
        back = eased(face, ("age", "ear_size"))
        self.assertEqual((back["age"], back["ear_size"]), (face["age"], face["ear_size"]))


class FamilyTests(unittest.TestCase):
    def test_relatives_differ_but_not_in_what_is_locked(self):
        nan = CAST["nan"]
        family = [like(nan, seed, wild=0.6, locked=("tip_size", "age")) for seed in range(9)]
        self.assertEqual(len(set(family)), 9)
        for one in family:
            self.assertEqual(faults(one), [])
            self.assertEqual((one["tip_size"], one["age"]), (nan["tip_size"], nan["age"]))
        self.assertEqual(like(nan, 4), like(nan, 4))

    def test_wilder_is_further(self):
        nan = CAST["nan"]
        far = lambda w: sum(abs(like(nan, s, wild=w)[n] - nan[n]) for s in range(4) for n in CONTROLS if n != "age")      # noqa: E731
        self.assertGreater(far(1.0), 1.5 * far(0.3))


class SittingTests(unittest.TestCase):
    def test_what_is_shown_is_what_ships(self):
        for name, wears in zip(("warden", "pip", "nan", "admiral", "fence"), OUTFITS):
            spec = KeeperSpec(face=CAST[name], wears=wears, height=0.9, girth=1.1)
            shown, shipped = sit(spec, dress_of(spec)), K.keeper_form(spec)
            self.assertEqual(len(shown.points), len(shipped.points))
            self.assertLess(np.abs(shown.points - np.array(shipped.points)).max(), 1e-9, name)
            p, faces = plan(dress_of(spec)), {}
            for f in shipped.faces:                                      # and in the same faces, of the same stuff
                faces[f.region] = faces.get(f.region, 0) + len(f.verts) - 2
            self.assertEqual({r: int((p.region[p.triangles[:, 0]] == k).sum()) for k, r in enumerate(p.regions)}, faces)
            self.assertEqual({tuple(sorted(t)) for t in p.vertex[p.triangles].tolist()},
                             {tuple(sorted((f.verts[0], f.verts[k], f.verts[k + 1]))) for f in shipped.faces for k in range(1, len(f.verts) - 1)}, name)

    def test_one_plan_fits_everybody(self):
        for dress in OUTFITS:
            p = plan(dress)
            self.assertEqual(int(p.triangles.max()) + 1, len(p.vertex))
            for name in ("nan", "pip"):
                s = sit(KeeperSpec(face=CAST[name]), dress)
                self.assertEqual((len(s.points), len(s.paint), s.blink.shape), (p.points, len(p.vertex), (2, len(p.lids), 3)))

    def test_a_blink_brings_the_lids_down(self):
        s = sit(KeeperSpec(), Wears())
        upper = s.points[plan(Wears()).lids]
        self.assertGreater((upper - s.blink[1])[:, 2].max(), 0.004)
        self.assertLess(np.abs((upper - s.blink[1])[:, 2]).min(), 0.001)

    def test_a_flush_on_dark_skin_is_not_powder(self):
        light = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]                # noqa: E731
        dark = (0.050, 0.020, 0.011)
        cheek = K.flushes(KeeperSpec(skin=dark))[0][0]
        self.assertLess(light(cheek), 1.6 * light(dark))
        self.assertEqual(K.flushes(KeeperSpec())[0][0], K.RED)

    def test_every_body_the_sliders_reach_is_sound(self):
        """Any three of them at any of their ends together, each time in other clothes: 64 bodies do for that, where all 512 took minutes."""
        outfits = list(product(*(SHELF[k] for k in CLOTHES)))
        seen = set()
        for run in range(64):
            a, b, c, d, e, f = (run >> k & 1 for k in range(6))
            ends = dict(zip(BODY, (a, b, c, d, e, f, a ^ b ^ c, c ^ d ^ e, a ^ d ^ f), strict=True))
            seen |= {tuple((n, ends[n]) for n in three) for three in combinations(BODY, 3)}
            wears = replace(Wears(), **dict(zip(CLOTHES, outfits[run * 37 % len(outfits)])))
            spec = KeeperSpec(face=CAST["boxer"], wears=wears, **{n: (BODY[n].high if up else BODY[n].low) for n, up in ends.items()})
            self.assertEqual(K.keeper_form(spec).problems(), [], (ends, wears))
        self.assertEqual(len(seen), 8 * len(list(combinations(BODY, 3))))


if __name__ == "__main__":
    unittest.main()
