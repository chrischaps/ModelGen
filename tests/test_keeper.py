"""The keeper: one plan, several people, through their range of motion."""

import json
import math
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from modelgen.acting import HANG, arm, range_of_motion, stand
from modelgen.animations.keeper_clips import CLIPS, FACES, STANCE, stride, walk
from modelgen.asset import BUDGETS
from modelgen.feeling import BONES
from modelgen.flex import FAR, Limits, flex
from modelgen.form import Form
from modelgen.generators.keeper import PRESETS, build_keeper, keeper_form, keeper_skeleton
from modelgen.scene import reset_scene
from modelgen.skeleton import Move, Skeleton, Bone, deform, mirrored, partly, turn
from modelgen.skin import matrix


class SkeletonTests(unittest.TestCase):
    def test_partly_and_mirror(self):
        r = turn((0.3, 0.5, 0.2), 80)
        np.testing.assert_allclose(partly(r, 0.5) @ partly(r, 0.5), r, atol=1e-9)
        pose = {"hand.R": Move(turn("z", 30), np.array([0.1, 0.2, 0.3]))}
        back = mirrored(mirrored(pose))["hand.R"]
        np.testing.assert_allclose(back.rotate, pose["hand.R"].rotate, atol=1e-12)
        np.testing.assert_allclose(mirrored(pose)["hand.L"].shift, (-0.1, 0.2, 0.3))

    def test_helper_turns_half_as_far(self):
        s = Skeleton([Bone("a", None, (0, 0, 0), (0, 0, 1)), Bone("half", "a", (0, 0, 1), (0, 0, 1.1), follow=("part", "b", 0.5)),
                      Bone("b", "a", (0, 0, 1), (0, 0, 2))])
        m = s.matrices({"b": Move(turn("x", 90))})
        np.testing.assert_allclose(m[1][:3, :3], turn("x", 45), atol=1e-9)

    def test_parent_must_come_first(self):
        with self.assertRaises(ValueError):
            Skeleton([Bone("b", "a", (0, 0, 0), (0, 0, 1)), Bone("a", None, (0, 0, 0), (0, 0, 1))])

    def test_a_planted_foot_goes_where_it_is_put(self):
        for spec in PRESETS.values():
            s = keeper_skeleton(spec)
            hips = Move(turn("z", 8) @ turn("y", -3), np.array([0.01, 0.01, -0.03]))
            want = np.asarray(s["foot.R"].head) + (0.01, 0.05, 0.02)
            pose = {"hips": hips, **stand(s, hips, want, pitch=12)}
            np.testing.assert_allclose(s.at(pose, "foot.R", s["foot.R"].head), want, atol=1e-4)
            np.testing.assert_allclose(s.matrices(pose)[s.index["foot.R"]][:3, :3], turn("x", 12), atol=1e-9)

    def test_an_arm_points_where_it_is_told(self):
        s = keeper_skeleton()
        for toward in ((1, 0, 0), (0.2, 1, 0), (0.2, 0, 1), HANG):
            m = s.matrices(arm(s, toward))[s.index["upper_arm.R"]][:3, :3]
            np.testing.assert_allclose(m @ s["upper_arm.R"].direction, np.array(toward) / np.linalg.norm(toward), atol=1e-6)


class FormTests(unittest.TestCase):
    def test_an_inside_out_part_is_named(self):
        for flip in (False, True):
            form = Form("Can")
            t = np.arange(8) * math.tau / 8
            form.grid("wall", [np.c_[np.cos(t), np.sin(t), np.full(8, z)] for z in (0.0, 1.0)], region="tin", wrap=True, flip=flip)
            self.assertEqual(form.problems(), ["wall: inside out"] if flip else [])

    def test_a_point_that_is_nowhere_is_named(self):
        form = Form("Tail")
        form.tube("tail", [(0, 0, 0), (0, -1, 0), (0, -1, -1)], radius=0.1, sides=6, region="hair", up=(0, 1, 0))      # up is the way it sets off
        self.assertEqual(form.problems(), [])
        form.points[3] = np.array([np.nan, 0, 0])
        self.assertEqual(form.problems(), ["tail: a point that is not a number"])

    def test_a_hole_leaves_its_faces_out(self):
        form = Form("Wall")
        rows = [[(x, 0, z) for x in range(4)] for z in range(4)]
        form.grid("wall", rows, region=lambda i, j: None if (i, j) == (1, 1) else "brick")
        self.assertEqual(len(form.faces), 8)

    def test_every_figure_is_sound_and_light(self):
        for name, spec in PRESETS.items():
            forms = [keeper_form(spec, d) for d in (0, 1)]
            for form in forms:
                self.assertEqual(form.problems(), [], name)
            self.assertLess(forms[0].triangles, BUDGETS["character"].triangles)
            self.assertLess(forms[1].triangles, 0.35 * forms[0].triangles)
            self.assertLessEqual({f.chart for f in forms[1].faces}, {f.chart for f in forms[0].faces})

    def test_one_plan_means_one_set_of_weights(self):
        a, b = keeper_form(PRESETS["keeper"]), keeper_form(replace(PRESETS["mate"], wears=PRESETS["keeper"].wears))
        self.assertEqual([f.verts for f in a.faces], [f.verts for f in b.faces])
        # The mate's are not a copy: spread() measures edges on the plan, before it is reshaped.
        bones = keeper_skeleton().names
        np.testing.assert_allclose(matrix(a, bones), matrix(b, bones), atol=1e-12)

    def test_weights_are_what_an_engine_reads(self):
        form, bones = keeper_form(), keeper_skeleton().names
        used = sorted({v for f in form.faces for v in f.verts})
        w = matrix(form, bones)[used]
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-9)
        self.assertLessEqual(int((w > 0).sum(axis=1).max()), 4)


class MotionTests(unittest.TestCase):
    def test_range_of_motion(self):
        for name, spec in PRESETS.items():
            s = keeper_skeleton(spec)
            for detail, limits in enumerate((Limits(), FAR)):
                bad = [p for t in flex(keeper_form(spec, detail), s, range_of_motion(s)) for p in t.problems(limits)]
                self.assertEqual(bad, [], f"{name} at level {detail}")

    def test_the_test_can_fail(self):
        s, form = keeper_skeleton(), keeper_form()
        for v, w in form.weights.items():            # a sleeve that hears only one bone
            if form.part_of[v] == "sleeve.R":
                form.weights[v] = {"forearm.R": 1.0}
        found = [p for t in flex(form, s, range_of_motion(s)) for p in t.problems(FAR)]
        self.assertTrue(any("torn" in p for p in found), found)

    def test_clips_loop(self):
        s = keeper_skeleton()
        for name, (pose, _seconds) in CLIPS.items():
            np.testing.assert_allclose(s.matrices(pose(s, 0.0)), s.matrices(pose(s, 1.0)), atol=1e-6, err_msg=name)

    def test_walking_feet_hold_the_ground(self):
        for name, spec in PRESETS.items():
            s, form = keeper_skeleton(spec), keeper_form(spec)
            sole = sorted({v for f in form.faces if f.part == "sole.R" for v in f.verts})
            points, weights = np.array(form.points)[sole], matrix(form, s.names)[sole]
            touching = []
            for p in np.linspace(0, 1, 41)[:-1]:
                posed = deform(points, weights, s.matrices(walk(s, p)))
                self.assertGreater(posed[:, 2].min(), -0.004 * spec.height, f"{name} sinks at {p:.2f}")
                if 0.12 < p < 0.30:                  # the sole is flat: it must move back at the pace he walks at
                    touching.append((p, posed[:, 1].mean()))
            p, y = np.array(touching).T
            pace = -np.polyfit(p, y, 1)[0]
            self.assertAlmostEqual(pace, stride(s), delta=0.02 * stride(s), msg=name)
            self.assertLess(np.abs(y - np.polyval(np.polyfit(p, y, 1), p)).max(), 0.002, f"{name} skates")
        self.assertGreater(STANCE, 0.5)              # some of the time both feet are down: that is walking


    def test_a_walking_leg_is_nearly_straight_as_the_heel_lands(self):
        def bend(s, pose):
            m = s.matrices(pose)
            hip, knee, ankle = ((m[s.index[b]] @ np.r_[s[b].head, 1.0])[:3] for b in ("thigh.R", "shin.R", "foot.R"))
            a, b = knee - hip, ankle - knee
            return math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

        for name, spec in PRESETS.items():
            s = keeper_skeleton(spec)
            at_strike, taking_weight, passing = (bend(s, walk(s, p)) for p in (0.0, 0.10, 0.30))
            self.assertLess(at_strike, 10.0, f"{name} lands on a bent leg")
            self.assertGreater(taking_weight, at_strike + 5.0, f"{name}'s knee does not give")
            self.assertLess(passing, 12.0, f"{name} walks in a crouch")


def moved_by(file: Path) -> dict[str, set[str]]:
    """The bones each clip of an exported file has keys for."""
    data = Path(file).read_bytes()
    gltf = json.loads(data[20: 20 + struct.unpack_from("<I", data, 12)[0]])
    return {a["name"]: {gltf["nodes"][c["target"]["node"]]["name"] for c in a["channels"]} for a in gltf["animations"]}


class ShipTests(unittest.TestCase):
    def test_ships_within_budget(self):
        reset_scene()
        with tempfile.TemporaryDirectory() as tmp:
            made = build_keeper(Path(tmp), PRESETS["boy"], "Boy", size=128, samples=1)
            # A 128 texture is far below the texel budget; everything else must hold.
            left = [p for r in made.reports for p in r.problems if "texels a metre" not in p]
            self.assertEqual(left, [])
            self.assertEqual(len(made.files), 2)
            self.assertEqual(set(made.report.animations), {f"{made.spec.name}_{c}" for c in (*CLIPS, *FACES)})
            for file in made.files:                                                      # a face is laid over a walk, so in the file too it must leave the rest alone
                keyed = moved_by(file)
                for face in FACES:
                    self.assertLessEqual(keyed[f"Boy_{face}"], set(BONES), face)
                    self.assertGreater(len(keyed[f"Boy_{face}"]), 8, face)
                self.assertGreater(len(keyed["Boy_WalkCycle"] - set(BONES)), 20)
            self.assertLessEqual(made.report.bones, BUDGETS["character"].bones)


if __name__ == "__main__":
    unittest.main()
