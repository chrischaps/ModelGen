"""Feelings: five faces that can be told apart on anybody, with nothing showing that should not."""

import sys
import unittest
from itertools import combinations
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modelgen import feeling as F  # noqa: E402
from modelgen.animations.keeper_clips import CLIPS, FACES  # noqa: E402
from modelgen.asset import BUDGETS  # noqa: E402
from modelgen.cast import CAST, anybody, member  # noqa: E402
from modelgen.generators.keeper import KeeperSpec, keeper_form, keeper_skeleton  # noqa: E402
from modelgen.head import Head  # noqa: E402
from modelgen.parts import BARE  # noqa: E402
from modelgen.skeleton import deform  # noqa: E402
from modelgen.skin import matrix  # noqa: E402

STRANGERS = 60
F_feel = F.feel
FACES_OF = {**CAST, **{f"stranger {k}": anybody(7000 + k) for k in range(STRANGERS)}}


class Somebody:
    """A bare head and its joints, to put faces on."""

    def __init__(self, face, spec=None):
        self.spec = spec or KeeperSpec(face=face, wears=BARE)
        self.form, self.skeleton = keeper_form(self.spec), keeper_skeleton(self.spec)
        self.rest, self.weights = np.array(self.form.points), matrix(self.form, self.skeleton.names)
        self.scale = self.spec.head * self.spec.height
        self.head = Head(face)
        self.tri = np.array([(f.verts[0], f.verts[k], f.verts[k + 1]) for f in self.form.faces if f.part in ("head", "mouth") and f.region in ("skin", "lips") for k in range(1, len(f.verts) - 1)])

    def pose(self, how, much=1.0, shut=None):
        pose = F.feel(self.skeleton, how, much) if how else {}
        return deform(self.rest, self.weights, self.skeleton.matrices(pose if shut is None else F.shut(self.skeleton, pose, shut)))

    def grid(self, points, name):
        return points[self.form.grids[name].ids]

    # --- what must not happen ---

    def eye_shows(self, points) -> float:
        """How close the lids come to the ball, as a share of it: under 1 the eye is through its lid."""
        near = 9.0
        for tag in (".R", ".L"):
            lids, eye = self.grid(points, f"lids{tag}"), np.array(self.skeleton[f"eye{tag}"].head)
            for u in np.linspace(0, 1, 9):
                ring = lids[2] * (1 - u) + lids[3] * u
                for skin in (ring, (ring + np.roll(ring, -1, axis=0)) / 2):
                    near = min(near, np.linalg.norm(skin - eye, axis=1).min() / (self.head.ball * self.scale))
        return near

    def folds(self, points, name=False):
        """Skin turned over: faces whose outside now looks the other way."""
        n = [np.cross(p[self.tri[:, 1]] - p[self.tri[:, 0]], p[self.tri[:, 2]] - p[self.tri[:, 0]]) for p in (self.rest, points)]
        size = [np.linalg.norm(k, axis=1) for k in n]
        bad = ((n[0] * n[1]).sum(axis=1) < -0.1 * size[0] * size[1]) & (size[0] > 4e-7)
        return [(self.form.part_of[v[0]], round(self.form.station[v[0]], 2), round(self.form.around[v[0]], 2)) for v in self.tri[bad]] if name else int(bad.sum())

    def teeth(self, points) -> tuple[float, float]:
        """The share of the teeth that can be seen between the lips, and the share that has come out through the face."""
        t = self.grid(points, "teeth")
        t = np.stack([t[0] * (1 - u) + t[1] * u for u in (0.0, 0.25, 0.5, 0.75, 1.0)])
        t = np.concatenate([t[:, :-1] * (1 - u) + t[:, 1:] * u for u in (0.0, 0.25, 0.5, 0.75)]).reshape(-1, 3)
        lips = self.grid(points, "mouth")[4]
        behind = np.array([0.0, lips[:, 1].max() - 0.045 * self.scale, 0.0])
        way = (t - behind) * (1, 1, 0)
        way /= np.linalg.norm(way, axis=1)[:, None]
        a, b, c = (points[self.tri[:, k]] for k in range(3))
        covered = np.array([_hit(p + 1e-6 * w, w, a, b, c) for p, w in zip(t, way)])
        flat = lips[:, [0, 2]]
        within = np.array([_inside(p[[0, 2]], flat) for p in t])
        round_ = np.array([_beside(p[[0, 2]], flat) for p in t]) < 0.0015 * self.scale             # a slit between closed lips is not a hole
        return float((~covered & within & ~round_).mean()), float((~covered & ~within & ~round_).mean())

    # --- and what somebody across the room can see ---

    def seen(self, points) -> dict[str, float]:
        """In shares of the mouth's width and of the eye."""
        mouth, wide, ball = self.grid(points, "mouth")[4], self.head.mouth_w * self.scale, self.head.ball * self.scale
        top, low, ends = mouth[5], mouth[15], (mouth[0] + mouth[10]) / 2
        lids = [self.grid(points, f"lids{t}")[3] for t in (".R", ".L")]
        brows = [points[self.form.grids[f"brow{t}"].ids].mean(axis=1) for t in (".R", ".L")]
        rest = [self.rest[self.form.grids[f"brow{t}"].ids].mean(axis=1) for t in (".R", ".L")]
        inner = np.mean([(b - r)[np.abs(r[:, 0]).argmin(), 2] for b, r in zip(brows, rest)])
        outer = np.mean([(b - r)[np.abs(r[:, 0]).argmax(), 2] for b, r in zip(brows, rest)])
        return {"corners": (ends[2] - top[2]) / wide, "wide": abs(mouth[0, 0] - mouth[10, 0]) / 2 / wide, "open": (top[2] - low[2]) / wide,
                "brows": (inner + outer) / 2 / ball, "worry": (inner - outer) / ball, "eyes": np.mean([l[:, 2].max() - l[:, 2].min() for l in lids]) / ball}


def _hit(p, way, a, b, c) -> bool:
    """Whether anything is in front of ``p``, going ``way``."""
    e, f = b - a, c - a
    h = np.cross(way, f)
    det = (e * h).sum(axis=1)
    good = np.abs(det) > 1e-14
    inv = np.where(good, 1 / np.where(good, det, 1), 0)
    s = p - a
    u = inv * (s * h).sum(axis=1)
    q = np.cross(s, e)
    v, t = inv * (q @ way), inv * (f * q).sum(axis=1)
    return bool((good & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)).any())


def _beside(p, ring) -> float:
    """How far ``p`` is from the line of ``ring``."""
    a, ab = ring, np.roll(ring, -1, axis=0) - ring
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-16), 0, 1)
    return float(np.linalg.norm(p - a - t[:, None] * ab, axis=1).min())


def _inside(p, ring) -> bool:
    a, b = ring, np.roll(ring, -1, axis=0)
    cross = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[:, 0] + (p[1] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return bool((cross & (p[0] < x)).sum() % 2)


def over_the_peak(spec) -> float:
    """How far somebody surprised lifts their brows above the peak of their cap, where there is peak above them."""
    form, s = keeper_form(spec), keeper_skeleton(spec)
    points = deform(np.array(form.points), matrix(form, s.names), s.matrices(F.feel(s, "surprised")))
    top = points[form.grids["peak_top"].ids]
    peak = np.concatenate([top[k] * (1 - u) + top[k + 1] * u for k in range(2) for u in np.linspace(0, 1, 9)])
    peak = np.concatenate([peak, (peak + np.roll(peak, -1, axis=0)) / 2])
    brows = np.concatenate([points[form.grids[f"brow{t}"].ids].reshape(-1, 3) for t in (".R", ".L")])
    near = np.linalg.norm(brows[:, None, :2] - peak[None, :, :2], axis=2)
    k = near.argmin(axis=1)
    under = near.min(axis=1) < 0.004
    return float((brows[:, 2] - peak[k, 2])[under].max())


def _unheld(skeleton):
    """Surprise, with brows lifted as far as they go under no hat at all."""
    pose = F_feel(skeleton, "surprised")
    for t, side in ((".R", 1), (".L", -1)):
        brow = skeleton[f"brow{t}"]
        ball = np.linalg.norm(np.subtract(skeleton[f"lid{t}"].tail, skeleton[f"eye{t}"].head))
        pose[f"brow{t}"] = F.Move(shift=0.62 * ball * brow.direction)
    return pose


PLAIN = {"corners": 0.12, "wide": 0.12, "open": 0.15, "brows": 0.15, "worry": 0.30, "eyes": 0.12}         # how much of each can be seen from across a room
UNDER_CHIN = 0.75               # how far down a head skin may be tucked away when a jaw drops


class FeelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people = {name: Somebody(face) for name, face in FACES_OF.items()}
        cls.posed = {(name, how): s.pose(how) for name, s in cls.people.items() for how in (None, *F.FEELINGS)}

    def test_the_five_can_be_told_apart_on_anybody(self):
        for name, s in self.people.items():
            seen = {how: s.seen(self.posed[name, how]) for how in (None, *F.FEELINGS)}
            for a, b in combinations(seen, 2):
                apart = [k for k, much in PLAIN.items() if abs(seen[a][k] - seen[b][k]) > much]
                self.assertGreaterEqual(len(apart), 2, f"{name}: {a} and {b} differ only in {apart}")

    def test_each_says_what_it_should(self):
        for name, s in self.people.items():
            was, now = s.seen(self.posed[name, None]), {how: s.seen(self.posed[name, how]) for how in F.FEELINGS}
            self.assertGreater(now["happy"]["corners"], was["corners"] + 0.05, name)
            for how in ("sad", "angry"):
                self.assertLess(now[how]["corners"], was["corners"] - 0.05, name)
            self.assertGreater(min(now["sad"]["worry"], now["afraid"]["worry"]), 0.3, name)
            self.assertLess(now["angry"]["worry"], -0.3, name)
            self.assertGreater(min(now["afraid"]["eyes"], now["surprised"]["eyes"]), was["eyes"], name)
            self.assertGreater(now["surprised"]["open"], 0.6, name)

    def test_eyes_stay_behind_their_lids_and_a_blink_still_shuts_them(self):
        for name, s in self.people.items():
            for how in (None, *F.FEELINGS):
                self.assertGreater(s.eye_shows(self.posed[name, how]), 1.0, f"{name}, {how}")
                for much in (0.4, 1.0):
                    points = s.pose(how, shut=much)
                    self.assertGreater(s.eye_shows(points), 1.0, f"{name}, {how}, {much} shut")
                for tag in (".R", ".L"):
                    edge = s.grid(points, f"lids{tag}")[3]
                    self.assertLess(max(edge[k, 2] - edge[16 - k, 2] for k in range(1, 8)), 0.0, f"{name}, {how}: {tag} does not shut")

    def test_teeth_are_seen_between_the_lips_and_nowhere_else(self):
        for (name, how), points in self.posed.items():
            seen, out = self.people[name].teeth(points)
            self.assertEqual(out, 0.0, f"{name}, {how}: teeth through the face")
            if how in (None, "sad", "angry"):
                self.assertEqual(seen, 0.0, f"{name}, {how}: teeth between closed lips")
            elif how == "happy":
                self.assertGreater(seen, 0.08, f"{name} smiles without any")

    def test_skin_creases_and_does_not_crumple(self):
        for (name, how), points in self.posed.items():
            turned = [f for f in self.people[name].folds(points, name=True) if f[0] != "head" or f[1] < UNDER_CHIN]
            self.assertLessEqual(len(turned), 9 if how else 0, f"{name}, {how}: {turned}")

    def test_great_brows_go_up_under_a_cap_and_not_through_it(self):
        spec = member("admiral")
        self.assertLess(over_the_peak(spec), 0.0)
        with mock.patch.object(F, "feel", lambda s, how: _unheld(s)):
            self.assertGreater(over_the_peak(spec), 0.0)                    # as far as anybody else's, they came out on top

    def test_less_of_a_feeling_is_less(self):
        s = self.people["nan"]
        held = s.weights.sum(axis=1) > 0
        moved = [np.linalg.norm(s.pose("happy", much) - s.rest, axis=1)[held].max() for much in (0.0, 0.3, 0.6, 1.0)]
        self.assertLess(moved[0], 1e-12)
        self.assertEqual(moved, sorted(moved))
        with self.assertRaisesRegex(KeyError, "grin"):
            F.feel(s.skeleton, {"grin": 1})


class TheChecksCanFail(unittest.TestCase):
    def setUp(self):
        self.nan = Somebody(CAST["nan"])

    def test_teeth_that_do_not_follow_the_cheek_are_seen(self):
        s = self.nan
        ids, head = s.form.grids["teeth"].ids, s.skeleton.index["head"]
        s.rest[ids] += (0, 0.012, 0)
        s.weights[ids] = 0
        s.weights[ids, head] = 1
        self.assertGreater(s.teeth(s.pose("surprised"))[1], 0.0)

    def test_wide_eyes_that_are_not_let_go_do_not_shut(self):
        s = self.nan
        with mock.patch.object(F, "partly", lambda r, much: r):
            lids = s.grid(s.pose("surprised", shut=1.0), "lids.R")[3]
        self.assertGreater(max(lids[k, 2] - lids[16 - k, 2] for k in range(1, 8)), 0.0)

    def test_a_crumpled_mouth_is_seen(self):
        self.assertGreater(self.nan.folds(self.nan.pose({"smile": 2.0, "wide": -1.5})), 9)


class ClipTests(unittest.TestCase):
    def test_a_character_has_joints_to_spare(self):
        for name in CAST:
            self.assertLessEqual(len(keeper_skeleton(member(name)).bones), BUDGETS["character"].bones, name)

    def test_a_face_touches_nothing_below_it(self):
        """A layer over a walk: a key on a hand would stop it swinging."""
        s = keeper_skeleton(member("nan"))
        self.assertEqual({k.lower() for k in FACES}, set(F.FEELINGS))
        self.assertFalse(set(FACES) & set(CLIPS))
        self.assertLessEqual(set(F.BONES), set(s.names))
        for name, (pose, _) in FACES.items():
            for phase in np.linspace(0, 1, 41):
                self.assertLessEqual(set(pose(s, phase)), set(F.BONES), name)

    def test_they_loop_and_are_alive(self):
        for who in ("nan", "pip"):
            s = Somebody(CAST[who])
            for name, (pose, _) in FACES.items():
                at = [deform(s.rest, s.weights, s.skeleton.matrices(pose(s.skeleton, t))) for t in (0.0, 1.0, *np.linspace(0, 1, 121))]
                self.assertLess(np.abs(at[0] - at[1]).max(), 1e-9, name)
                self.assertLess(np.abs(at[0] - s.pose(name.lower())).max(), 1e-9, name)         # it begins as the feeling itself
                lids = [s.grid(p, "lids.R")[3] for p in at[2:]]
                gaps = np.array([(l[4, 2] - l[12, 2]) / s.scale for l in lids])
                self.assertLess(gaps.min(), 0.0006, f"{who}, {name} never blinks")
                self.assertGreater(np.median(gaps), 0.003, f"{who}, {name} is asleep")
                self.assertGreater(min(s.eye_shows(p) for p in at[2:]), 1.0, f"{who}, {name}")


if __name__ == "__main__":
    unittest.main()
