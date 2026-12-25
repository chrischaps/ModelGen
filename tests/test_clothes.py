"""Clothes: anything on one shelf goes with anything on another, on any body, and stays on when they move."""

import sys
import unittest
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modelgen import cast  # noqa: E402
from modelgen.acting import range_of_motion  # noqa: E402
from modelgen.animations.keeper_clips import CLIPS  # noqa: E402
from modelgen.asset import BUDGETS  # noqa: E402
from modelgen.face import Face  # noqa: E402
from modelgen.flex import FAR, Limits, flex  # noqa: E402
from modelgen.generators.keeper import BODY, PRESETS, KeeperSpec, keeper_form, keeper_skeleton  # noqa: E402
from modelgen.parts import CLOTHES, HEAD, SHELF, STUFF, Wears  # noqa: E402
from modelgen.parts.stuff import STRIPE, stripes  # noqa: E402
from modelgen.recipe import Recipe  # noqa: E402
from modelgen.sitting import plan, sit  # noqa: E402

ROUND_ONE = {"belly": 1.0, "bust": 1.0, "hips": 1.0, "limbs": BODY["limbs"].high, "girth": BODY["girth"].high}
SLIGHT = {"hips": BODY["hips"].low, "limbs": BODY["limbs"].low, "girth": BODY["girth"].low, "shoulders": BODY["shoulders"].low}
FIGURES = {"the plan": {}, "round": ROUND_ONE, "slight": SLIGHT}


def pairs() -> list[Wears]:
    """Few enough outfits to try them all, in which every two things from different shelves are worn together."""
    everything = list(product(*(SHELF[k] for k in CLOTHES)))
    both = lambda w: {(a, b) for a in enumerate(w) for b in enumerate(w) if a < b}                 # noqa: E731
    left, out = set().union(*map(both, everything)), []
    while left:
        best = max(everything, key=lambda w: len(both(w) & left))
        out.append(best)
        left -= both(best)
    return [Wears(**dict(zip(CLOTHES, w))) for w in out]


OUTFITS = pairs()


def outside(form, points, parts, seen, *, near=0.09) -> np.ndarray:
    """How far each of ``seen`` stands out of the cloth of ``parts``, against its outer faces and the whole of each of them."""
    rest, tri = np.array(form.points), []
    for f in form.faces:
        if f.part in parts:
            p = rest[list(f.verts)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if n[:2] @ p.mean(axis=0)[:2] > 0 and abs(n[2]) < 0.75 * np.linalg.norm(n):         # not the lining
                tri += [(f.verts[0], f.verts[k], f.verts[k + 1]) for k in range(1, len(f.verts) - 1)]
    a, b, c = (points[np.array(tri)[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    shares = [(i / 4, j / 4, 1 - (i + j) / 4) for i in range(5) for j in range(5 - i)]
    on, facing = np.concatenate([i * a + j * b + k * c for i, j, k in shares]), np.tile(n, (len(shares), 1))
    out = []
    for p in seen:
        far = np.linalg.norm(on - p, axis=1)
        k = int(far.argmin())
        out.append((p - on[k]) @ facing[k] if far[k] < near else 0.0)
    return np.array(out)


def proud(form, part, ids, under="trunk") -> np.ndarray:
    """How far each face of ``part`` stands off the cloth straight behind it, at its middle and near its edges; below
    nought, that far inside it. ``under`` is a part, or the points of one side of it."""
    below = (lambda f: f.part == under) if isinstance(under, str) else set(under.ravel().tolist()).issuperset
    below = below if isinstance(under, str) else (lambda f, those=below: those(f.verts))
    points = np.array(form.points)
    tri = points[np.array([(f.verts[0], f.verts[k], f.verts[k + 1]) for f in form.faces if below(f) for k in range(1, len(f.verts) - 1)])]
    a, e, g = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    inside, out = set(ids.ravel().tolist()), []
    for f in form.faces:
        if f.part != part or not inside.issuperset(f.verts):
            continue
        p = points[list(f.verts)]
        n = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))
        way = -n / np.linalg.norm(n)
        h = np.cross(way, g)
        det = np.einsum("ij,ij->i", e, h)
        det = np.where(np.abs(det) < 1e-14, np.inf, det)
        middle = p.mean(axis=0)
        for spot in (middle, *(0.1 * middle + 0.45 * (p[i - 1] + p[i]) for i in range(len(p)))):
            s = spot - a
            u, q = np.einsum("ij,ij->i", s, h) / det, np.cross(s, e)
            v, t = q @ way / det, np.einsum("ij,ij->i", g, q) / det
            hit = t[(u >= 0) & (v >= 0) & (u + v <= 1) & np.isfinite(det)]
            if len(hit) and np.abs(hit).min() < 0.05:
                out.append(hit[np.abs(hit).argmin()])
    return np.array(out)


class ClothesTests(unittest.TestCase):
    def test_every_two_things_are_sound_together_on_any_figure(self):
        self.assertLess(len(OUTFITS), 45)
        for (name, figure), wears in product(FIGURES.items(), OUTFITS):
            spec = KeeperSpec(wears=wears, **figure)
            triangles = []
            for detail in (0, 1):
                form = keeper_form(spec, detail)
                with self.subTest(figure=name, wears=wears, detail=detail):
                    self.assertEqual(form.problems(), [])
                    for v in {v for f in form.faces for v in f.verts}:
                        self.assertAlmostEqual(sum(form.weights[v].values()), 1.0, 5, form.part_of[v])
                    self.assertLessEqual(set(form.regions) - {"skin", "lips", "eye", "inside", "teeth"}, set(STUFF))
                triangles.append(form.triangles)
            self.assertLess(triangles[1], 0.35 * triangles[0], wears)

    def test_there_is_somebody_all_the_way_down(self):
        """A jacket over a skirt once had nothing under it: every piece was sound, and one was not there. Look straight
        through them from the front and from behind, down the middle of each leg: the first thing met must be the outside of something."""
        for wears, detail in product(OUTFITS, (0, 1)):
            form = keeper_form(KeeperSpec(wears=wears), detail)
            points = np.array(form.points)
            tri = points[np.array([(f.verts[0], f.verts[k], f.verts[k + 1]) for f in form.faces for k in range(1, len(f.verts) - 1)])]
            tri = tri[(tri[:, :, 0].min(axis=1) < 0.1) & (tri[:, :, 0].max(axis=1) > 0.1)]
            a, e, g = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            toward = e[:, 2] * g[:, 0] - e[:, 0] * g[:, 2]                                         # how far each one faces the front
            safe = np.where(np.abs(toward) < 1e-12, np.inf, toward)
            for z in np.arange(0.10, 1.20, 0.0137):
                x, y = 0.1 - a[:, 0], z - a[:, 2]
                u, v = (y * g[:, 0] - x * g[:, 2]) / safe, (e[:, 2] * x - e[:, 0] * y) / safe
                met = np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1) & np.isfinite(safe))
                self.assertGreater(len(met), 1, (wears, detail, round(z, 2)))
                deep = (a[:, 1] + u * e[:, 1] + v * g[:, 1])[met]
                self.assertGreater(toward[met[deep.argmax()]], 0, (wears, detail, round(z, 2), "from the front"))
                self.assertLess(toward[met[deep.argmin()]], 0, (wears, detail, round(z, 2), "from behind"))

    def test_every_two_things_move_together(self):
        """The ticket's own words: any two parts that claim to fit pass the range of motion together."""
        skeleton = keeper_skeleton()
        poses = range_of_motion(skeleton)
        for wears, detail in product(OUTFITS, (0, 1)):
            for trial in flex(keeper_form(KeeperSpec(wears=wears), detail), skeleton, poses):
                self.assertEqual(trial.problems(FAR if detail else Limits()), [], (wears, detail))

    def test_the_heaviest_outfit_is_within_the_budget(self):
        count = lambda **w: keeper_form(KeeperSpec(wears=Wears(**w))).triangles                    # noqa: E731
        head = {kind: max(SHELF[kind], key=lambda n: count(**{kind: n})) for kind in HEAD}
        body = max(OUTFITS, key=lambda w: count(**{k: getattr(w, k) for k in CLOTHES}))
        worst = count(**head, **{k: getattr(body, k) for k in CLOTHES})
        self.assertLess(worst, BUDGETS["character"].triangles)
        self.assertGreater(worst, 0.9 * BUDGETS["character"].triangles, "a limit nobody comes near is not one")

    def test_a_new_outfit_needs_no_new_head_or_hands(self):
        """The ticket's other words. Point for point, whatever they have on below the neck."""
        def kept(wears):
            form = keeper_form(replace(PRESETS["mate"], wears=replace(PRESETS["mate"].wears, **wears)))
            mine = [p for p in form.grids if p.startswith(("palm", "thumb", "index", "middle", "ring", "pinky", "head", "ear", "lids", "beard", "brow"))]
            self.assertGreater(len(mine), 14)
            return {p: np.array([form.points[v] for v in form.grids[p].ids.ravel()]) for p in mine}
        first = kept({})
        for wears in OUTFITS[:12]:
            other = kept({k: getattr(wears, k) for k in CLOTHES})
            self.assertEqual(set(first), set(other))
            for part, points in first.items():
                np.testing.assert_allclose(other[part], points, atol=1e-9, err_msg=part)

    def test_legs_stay_under_what_hangs_over_them(self):
        """In every clip, on any figure. A squat in a long skirt is another matter."""
        for (name, figure), wears in product(FIGURES.items(), (Wears(over="oilskin"), Wears(over="pinafore", bottom="skirt"), Wears(top="shirt", bottom="skirt", shoes="boots"))):
            spec = KeeperSpec(wears=wears, **figure)
            form, skeleton = keeper_form(spec), keeper_skeleton(spec)
            cloth = [p for p in ("trunk", "skirt") if p in form.grids and (p == "skirt" or wears.over != "none")]
            rest = np.array(form.points)
            hem = min(rest[form.grids[p].ids.ravel(), 2].min() for p in cloth)
            legs = sorted({int(v) for p in ("leg.R", "leg.L", "bare_leg.R", "bare_leg.L") if p in form.grids for v in form.grids[p].ids.ravel() if rest[v][2] > hem + 0.02})
            self.assertGreater(len(legs), 20)
            poses = {f"{clip} {t}": CLIPS[clip][0](skeleton, t) for clip in CLIPS for t in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)}
            for trial in flex(form, skeleton, poses):
                with self.subTest(figure=name, wears=wears, pose=trial.name):
                    self.assertLess(outside(form, trial.points, cloth, trial.points[legs]).max(), 0.004)

    def test_what_is_sewn_on_lies_on_the_cloth(self):
        """The middle of every face too: a flat one can cut a round chest that all its corners clear."""
        worn = ((("bib", "brace.R", "brace.L"), Wears(bottom="dungarees", top="breton")), (("apron", "tape", "tie"), Wears(over="apron", top="rolled")), (("lapels",), Wears(over="jacket")))
        for (name, figure), (parts, wears), detail in product(FIGURES.items(), worn, (0, 1)):
            form = keeper_form(KeeperSpec(wears=wears, **figure), detail)
            for part in parts:
                ids = form.grids[part].ids
                ids = ids[1:4 if detail else 6, 1:-1] if part in ("bib", "apron") else ids[:, 1:-1]           # the edges are turned under; below that an apron hangs
                off = proud(form, part, ids)
                with self.subTest(figure=name, part=part, detail=detail):
                    self.assertGreater(len(off), 8)
                    self.assertGreater(off.min(), 0.0)

    def test_a_lining_stays_behind_what_it_lines(self):
        """The apron bends more across one face than it is thick: cut along the other diagonal, its lining came through."""
        for (name, figure), bottom, detail in product(FIGURES.items(), ("trousers", "skirt"), (0, 1)):
            form = keeper_form(KeeperSpec(wears=Wears(over="apron", bottom=bottom), **figure), detail)
            ids = form.grids["apron"].ids
            hem = len(ids) - (3 if detail else 6)
            off = proud(form, "apron", ids[hem - (2 if detail else 5):hem + 1], under=ids[hem:])
            with self.subTest(figure=name, bottom=bottom, detail=detail):
                self.assertGreater(len(off), 20)
                self.assertGreater(off.min(), 0.0)

    def test_no_two_things_share_a_strip_of_the_texture(self):
        """A bare arm once shared its name with an arm of a pair of spectacles, and was painted as both."""
        kinds = {"thumb", "index", "middle", "ring", "pinky"}
        for wears in (*OUTFITS, *(replace(w, glasses="round", hat="bobble", haircut="plaits") for w in OUTFITS)):
            using = defaultdict(set)
            for f in keeper_form(KeeperSpec(wears=wears)).faces:
                name = f.part.replace(".R", "").replace(".L", "").removesuffix("_start").removesuffix("_end")
                using[f.chart].add("finger" if name.removesuffix("_tip") in kinds else name)
            self.assertEqual({c: p for c, p in using.items() if len(p) > 1}, {}, wears)

    def test_a_bent_elbow_is_as_good_in_glasses(self):
        """The same mix-up took the helper joint out of a bare elbow."""
        for glasses in SHELF["glasses"]:
            form = keeper_form(KeeperSpec(wears=Wears(top="rolled", glasses=glasses)))
            elbow = [form.weights[int(v)].get("elbow_half.R", 0.0) for v in form.grids["bare_arm.R"].ids.ravel()]
            self.assertGreater(max(elbow), 0.3, glasses)

    def test_a_figure_is_a_push_on_the_space_it_stands_in(self):
        """So clothes and joints go with it, and nothing is moved that should not be."""
        plain, spec = KeeperSpec(), lambda **b: KeeperSpec(**b)                                     # noqa: E731
        front, hand, foot = (0, 0.16, 0.95), (0.52, 0.0, 0.88), (0.1, 0.2, 0.03)
        self.assertGreater(spec(belly=1).place(front)[0][1], plain.place(front)[0][1] + 0.06)
        for b in ({"belly": 1}, {"bust": 1}, {"hips": 1}, {"limbs": 1.18}):
            for p in (hand, foot):
                self.assertLess(np.abs(spec(**b).place(p) - plain.place(p)).max(), 0.004, (b, p))
            bones, before = (np.array([j.head for j in keeper_skeleton(s).bones]) for s in (spec(**b), plain))
            self.assertLess(np.abs(bones - before).max(), 0.02, b)
        chest = (0.07, 0.15, 1.13)
        child, grown = (Face.of(age=a) for a in (12, 30))
        self.assertGreater(spec(bust=1, face=grown).place(chest)[0][1], spec(face=grown).place(chest)[0][1] + 0.03)
        np.testing.assert_array_equal(spec(bust=1, face=child).place(chest), spec(face=child).place(chest))

    def test_the_page_draws_the_stripes_that_are_painted(self):
        """Its only paint: which stripe each point is in comes with the light."""
        self.assertAlmostEqual(stripes("breton", 0.865 + 3.5 * STRIPE, 0) * 20 % 1, 0.5)          # a stripe's middle, as the painter's wave has it
        wears = Wears(top="breton", hat="none", beard="none")
        p, sitter = plan(wears), sit(KeeperSpec(wears=wears), wears)
        form = keeper_form(KeeperSpec(wears=wears))
        mine = np.flatnonzero(p.region == p.regions.index("breton"))
        which = sitter.paint[mine, 3] / 255 * 20
        heights = sitter.points[p.vertex[mine], 2]
        self.assertEqual(len(form.points), p.points)
        slope = np.polyfit(heights[(which > 0) & (which < 16)], which[(which > 0) & (which < 16)], 1)[0]
        self.assertAlmostEqual(1 / slope, STRIPE, delta=0.001)

    def test_strangers_are_dressed_from_the_shelves(self):
        seen = defaultdict(set)
        for seed in range(160):
            face = cast.anybody(seed)
            spec = cast.dressed(face, seed)
            self.assertEqual(Recipe.of(Recipe("A", spec).plain()).spec.wears, spec.wears)
            for kind in CLOTHES:
                seen[kind].add(getattr(spec.wears, kind))
            if face["age"] < 18:
                self.assertEqual((spec.bust, spec.hips), (0.0, 0.0))
        self.assertEqual({k: v for k, v in seen.items()}, {k: set(SHELF[k]) for k in CLOTHES})
        self.assertGreater(len({cast.member(n).wears for n in cast.CAST}), 11)


if __name__ == "__main__":
    unittest.main()
