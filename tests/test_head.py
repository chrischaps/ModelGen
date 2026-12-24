"""Heads: anybody at all, one plan, no folds, and eyes that stay behind their lids."""

import math
import unittest

import numpy as np

from modelgen.cast import CAST, anybody
from modelgen.face import BROAD, CONTROLS, FINE, GROUPS, Face
from modelgen.head import Head, bust

STRANGERS = 300


def surface(head: Head) -> np.ndarray:
    return np.concatenate([r.reshape(-1, 3) for r in (head.whole(), head.eye_rings(), head.mouth_rings(), head.ear_rings())])


class FaceTests(unittest.TestCase):
    def test_a_recipe_keeps_only_what_was_moved(self):
        face = Face.of(age=70, nose_length=5.0)
        self.assertEqual(face.given, (("age", 70.0), ("nose_length", 1.0)))          # held to the slider's end
        self.assertEqual(face.but(age=20)["nose_length"], 1.0)
        self.assertEqual(face["chin_out"], 0.0)

    def test_a_wrong_name_is_named(self):
        with self.assertRaisesRegex(KeyError, "nose_lenght"):
            Face.of(nose_lenght=0.2)

    def test_every_control_belongs_somewhere(self):
        self.assertEqual(set(BROAD) | set(FINE), set(CONTROLS))
        self.assertGreaterEqual(len(FINE), 60)
        self.assertEqual({c.group for c in CONTROLS.values()}, set(GROUPS))

    def test_a_child_is_not_a_small_adult(self):
        child, grown = Head(Face.of(age=6)), Head(Face.of(age=30))
        low = lambda h: h.long / (h.long + h.crown)                                  # noqa: E731  the share of the head below the eyes
        self.assertLess(low(child), low(grown) - 0.08)
        self.assertGreater(child.ball / child.long, 1.25 * grown.ball / grown.long)


class HeadTests(unittest.TestCase):
    def test_the_twelve_are_sound(self):
        for name, face in CAST.items():
            self.assertEqual(Head(face).faults(), [], name)
            for detail in (0, 1):
                self.assertEqual(bust(face, detail).problems(), [], f"{name} at level {detail}")

    def test_hundreds_of_strangers_are_sound(self):
        wrong = {seed: f for seed in range(STRANGERS) if (f := Head(anybody(seed)).faults())}
        self.assertEqual(wrong, {})

    def test_every_control_can_go_to_both_its_ends(self):
        for name, control in CONTROLS.items():
            for value in (control.low, control.high):
                self.assertEqual(Head(Face.of({name: value})).faults(), [], f"{name} at {value}")

    def test_every_control_does_something(self):
        plain = Head(Face())
        base = plain.askew(surface(plain))
        brows = np.array(bust(Face()).points)
        for name, control in CONTROLS.items():
            faces = [Face.of({name: v}) for v in (control.low, control.high)]
            if name.startswith("brow_") and name not in ("brow_ridge", "brow_height", "brow_crook"):
                moved = max(np.abs(np.array(bust(f).points) - brows).max() for f in faces)
            else:
                moved = max(np.abs(h.askew(surface(h)) - base).max() for h in map(Head, faces))
            self.assertGreater(moved, 0.0004, name)

    def test_everybody_has_the_same_plan(self):
        a, b = bust(CAST["pip"]), bust(CAST["admiral"])
        self.assertEqual([(f.verts, f.region, f.part) for f in a.faces], [(f.verts, f.region, f.part) for f in b.faces])
        self.assertEqual(a.weights, b.weights)

    def test_the_twelve_are_twelve(self):
        shapes = {}
        for name, face in CAST.items():
            head = Head(face)
            shapes[name] = head.right[5:22] / (head.long + head.crown)               # size apart
        names = list(shapes)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertGreater(np.linalg.norm(shapes[a] - shapes[b], axis=2).mean(), 0.012, f"{a} and {b} could be one person")


class TheChecksCanFail(unittest.TestCase):
    """A check that cannot fail is decoration."""

    def test_crossed_rows_are_seen(self):
        head = Head(Face())
        head.right[[13, 14], 6] = head.right[[14, 13], 6]
        self.assertTrue(any("skin folds" in f for f in head.faults()))

    def test_a_nose_turned_in_on_itself_is_seen(self):
        head = Head(Face())
        head.right[15, :2, 2] = head.right[13, :2, 2]
        self.assertTrue(any("skin folds" in f for f in head.faults()))

    def test_an_eye_through_its_lid_is_seen(self):
        head = Head(Face())
        head.ball *= 1.15                               # a bigger eye, in lids made for the old one
        lids = Head(Face()).eye_rings()
        head.eye_rings = lambda: lids
        self.assertTrue(any("through its lid" in f for f in head.faults()))

    def test_an_ear_in_the_skull_is_seen(self):
        head = Head(Face())
        head.ear_rings = lambda: Head.ear_rings(head) - (0.03, 0, 0)
        self.assertTrue(any("ear sinks" in f for f in head.faults()))


class BlinkTests(unittest.TestCase):
    def test_lids_close_and_the_eye_stays_behind_them(self):
        from modelgen.animations.keeper_clips import blink
        from modelgen.generators.keeper import KeeperSpec, keeper_form, keeper_skeleton
        from modelgen.skeleton import deform
        from modelgen.skin import matrix

        for name in ("nan", "pip", "admiral", "fence"):
            spec = KeeperSpec(face=CAST[name], head=1.0)
            skeleton, form = keeper_skeleton(spec), keeper_form(spec)
            points, weights = np.array(form.points), matrix(form, skeleton.names)
            for tag, side in ((".R", 1), (".L", -1)):
                lids = form.grids[f"lids{tag}"].ids
                eye, ball = np.array(skeleton[f"eye{tag}"].head), Head(CAST[name]).ball
                gaps = []
                for shut in np.linspace(0, 1, 6):
                    posed = deform(points, weights, skeleton.matrices(blink(skeleton, shut)))
                    for u in np.linspace(0, 1, 9):                                    # from the crease to the lashes, and between
                        ring = posed[lids[2]] * (1 - u) + posed[lids[3]] * u
                        for skin in (ring, (ring + np.roll(ring, -1, axis=0)) / 2):
                            near = np.linalg.norm(skin - eye, axis=1).min() / ball
                            self.assertGreater(near, 1.0, f"{name}{tag}: the eye shows through, {shut:.1f} shut")
                    edge = posed[lids[3]]
                    gaps.append(max(edge[k, 2] - edge[16 - k, 2] for k in range(1, 8)))
                self.assertGreater(gaps[0], 0.25 * ball, f"{name}{tag} is asleep")
                self.assertLess(gaps[-1], 0.0, f"{name}{tag} does not shut")
                self.assertTrue(math.isfinite(sum(gaps)))


if __name__ == "__main__":
    unittest.main()
