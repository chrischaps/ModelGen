"""Queen Anne's Revenge, and the tools she was built with: timber, lines, hulls and moving parts.

Half of these break something first. A check that cannot fail is decoration."""

import tempfile
import tomllib
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from modelgen.asset import AssetSpec
from modelgen.form import Form, FormError
from modelgen.generators.queen_annes_revenge import MEANT_TO_MEET, SHROUDS, SPEC, QarSpec, far_off, ground, queen
from modelgen.moving import Assembly, AssemblyError, Joint, Line, engine
from modelgen.shipyard import PIED
from modelgen.shipyard.lines import smooth
from modelgen.shipyard.sheet import SHIP
from modelgen.timber import Wright
from modelgen.trim import SHEET_LAYOUT, Sheet

QUEEN = QarSpec()
SHIP_ = queen(QUEEN)


def block(size=(0.2, 0.2, 0.2), at=(0, 0, 0)) -> Form:
    form = Form("Block")
    Wright(form, SHIP).box("block", "oak", at, size)
    return form


class TimberTests(unittest.TestCase):
    def test_every_piece_faces_outward(self):
        w = Wright(Form("All"), SHIP)
        w.bar("bar", "oak", [(0, 0, 0), (1, 0.2, 0), (2, 0, 0.4)], 0.2, 0.1)
        w.round("spar", "spar", [(0, 2, 0), (3, 2, 1)], [0.1, 0.05])
        w.turn("post", "oak", [(0.0, 0.0), (0.2, 0.0), (0.1, 0.5), (0.0, 0.6)], at=(0, 4, 0))
        w.box("box", "deck", (0, 6, 0), (1, 2, 0.5))
        w.plate("plate", "black", [(0, 0), (1, 0), (1, 1), (0.5, 0.4), (0, 1)], 0.1, at=(0, 8, 0))
        self.assertEqual(w.form.problems(), [])

    def test_a_slanting_board_is_cut_once(self):
        """It was cut for ever: a strip that slants is always deeper than its band."""
        w = Wright(Form("Slant"), SHIP)
        w.face("wall", "red", [(0, 0, 0), (0.1, 0, 0), (3.1, 0, 2), (3.0, 0, 2)], along=(0, 0, 1))
        self.assertLess(w.form.triangles, 60)

    def test_a_long_turned_thing_keeps_its_grain(self):
        """Iron is a five-centimetre band. A gun shown it once from end to end is a smear."""
        w = Wright(Form("Gun"), SHIP)
        w.turn("barrel", "iron", [(0.15, 0.0), (0.12, 1.5)], sides=12)
        f = w.form.faces[0]
        p = np.array([w.form.points[v] for v in f.verts])
        uv = np.array(f.uv) * SHIP.metres
        real, drawn = np.linalg.norm(p[3] - p[0]), np.linalg.norm(uv[3] - uv[0])
        self.assertAlmostEqual(drawn / real, 1.0, delta=0.05)

    def test_a_sheet_is_full_and_no_more(self):
        self.assertLessEqual(max(b.high for b in SHIP.bands.values()), SHIP.metres + 1e-6)
        for name, (band, a, b) in SHIP.patches.items():
            self.assertTrue(0 <= a < b <= SHIP.metres and band in SHIP.bands, name)
        spans = sorted((a, b) for band, a, b in SHIP.patches.values() if band == "once")
        self.assertTrue(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])), "two pictures share a place")
        with self.assertRaises(ValueError):
            Sheet.stacked("Over", 1.0, {"a": 0.7, "b": 0.6})


class MovingTests(unittest.TestCase):
    def chest(self, wall: float = 0.6) -> Assembly:
        a = Assembly("Chest")
        a.add("Box", block((1, 1, 0.5)))
        a.add("Lid", block((1, 1, 0.05), (0, 0.5, 0.03)), at=(0, -0.5, 0.26), parent="Box", prompt="Open",
              joint=Joint("hinge", (1, 0, 0), (0, 100), {"shut": 0, "open": 100}))
        a.add("Wall", block((1, 0.1, 3), (0, -0.5 - wall, 0)))
        return a

    def test_a_clash_is_found_and_a_clear_lid_is_not_accused(self):
        self.assertEqual(self.chest(wall=1.2).clashes(), [])
        found = self.chest(wall=0.15).clashes()
        self.assertTrue(found and all(c.part == "Lid" and c.other == "Wall" for c in found), found)

    def test_what_a_part_waits_for_is_out_of_its_way(self):
        a = self.chest(wall=1.2)
        a.add("Bar", block((0.1, 0.1, 0.1), (0, 0.4, 0.50)), parent="Box", joint=Joint("slide", (1, 0, 0), (0, 2)))
        self.assertTrue(a.clashes(only=["Lid"]))
        a.parts["Lid"].waits = ("Bar", 2.0)
        self.assertEqual(a.clashes(only=["Lid"]), [])

    def test_a_follower_follows_and_a_child_rides(self):
        a = Assembly("Helm")
        a.add("Hull", block())
        a.add("Staff", block(), parent="Hull", joint=Joint("hinge", (0, 0, 1), (-50, 50)))
        a.add("Rudder", block(), at=(0, -2, 0), parent="Hull", joint=Joint("hinge", (0, 0, 1), (-15, 15)), follows=("Staff", 0.3))
        a.add("Tiller", block(), at=(0, -1, 0), parent="Rudder")
        end = a.where("Tiller", {"Staff": 50})[:3, 3]
        np.testing.assert_allclose(end, [-np.sin(np.radians(15)), -2 + np.cos(np.radians(15)), 0], atol=1e-9)

    def test_what_cannot_work_is_said(self):
        with self.assertRaises(ValueError):
            Joint("hinge", limits=(5, 20))
        with self.assertRaises(ValueError):
            Joint("hinge", limits=(0, 20), states={"open": 30})
        a = Assembly("Odd")
        a.add("Root", block())
        with self.assertRaises(AssemblyError):
            a.add("Two__Names", block())
        a.add("Flag", parent="Root", joint=Joint("swap", states={"Black": 0, "White": 1}))
        a.add("FlagBlack", block(), parent="Flag")
        a.add("Pins", parent="Root", joint=Joint("switch", states={"a": 0, "b": 1}))
        a.add("Knob", block(), parent="Root", prompt="Turn")
        a.lines.append(Line("Rope", ("Root", (0, 0, 0)), ("Nowhere", (0, 0, 1))))
        said = " ".join(a.problems())
        for part in ("FlagWhite", "works nothing", "Knob asks for a hand", "Nowhere"):
            self.assertIn(part, said)

    def test_the_whole_model_has_a_budget_too(self):
        """Every mesh was small, and there could have been ten thousand of them."""
        from modelgen.bake import make_atlas_material
        from modelgen.scene import reset_scene
        from modelgen.trim import HARBOUR, paint_harbour, write_sheet

        reset_scene()
        form = Form("Post")
        Wright(form, HARBOUR).box("post", next(iter(HARBOUR.bands)), (0, 0, 0), (0.3, 0.3, 1))
        a = Assembly("Row")
        a.add("First", form)
        for k in range(5):
            a.add(f"Post{k}", form, at=(k + 1, 0, 0), parent="First")
        with tempfile.TemporaryDirectory() as folder:
            material = make_atlas_material("Row", write_sheet(paint_harbour(64), Path(folder) / "t", "Row"))
            spec = AssetSpec("Row", "vessel").allowing(texels_per_metre=(1, 5000))
            made = a.ship(spec, material, SHEET_LAYOUT, folder, blend=False, far=a.merged("RowFar", dict.fromkeys(a.parts)), far_from=100.0)
            # The hull went at 450 m and its far mesh came at 480: thirty metres of masts and guns on an empty sea.
            home = tomllib.loads((Path(folder) / "row.prefab.toml").read_text(encoding="utf-8"))["entities"]
            self.assertEqual(home["row_far"]["lod"]["draw_distance"], 0)
            self.assertGreaterEqual(home["row"]["lod"]["draw_distance"], 100 + np.linalg.norm([5.3, 0.3, 1.0]))
            self.assertTrue(made.report.ok, made.report.problems)
            self.assertEqual((made.report.drawn_triangles, made.report.draws, len(made.report.meshes)), (72, 6, 1))
            from modelgen.gamecheck import check_asset
            self.assertIn("triangles in all", " ".join(check_asset(made.glb, spec.allowing(whole=71)).problems))
            self.assertIn("nodes that draw", " ".join(check_asset(made.glb, spec.allowing(draws=5)).problems))
            book = tomllib.loads((Path(folder) / "row.parts.toml").read_text(encoding="utf-8"))
            self.assertEqual(book["parts"]["Post2"]["node"], "First__Post2")
            self.assertIn("models/row.parts.toml", (Path(folder) / "row.rhai").read_text(encoding="utf-8"))


class LinesTests(unittest.TestCase):
    def test_a_fair_curve_goes_through_its_points_and_never_past_them(self):
        x, y = np.array([0, 1, 2, 4, 5.0]), np.array([0, 0.1, 1, 1, 0.4])
        np.testing.assert_allclose(smooth(x, y, x), y, atol=1e-12)
        between = smooth(x, y, np.linspace(0, 5, 200))
        self.assertTrue(between.min() >= -1e-9 and between.max() <= 1 + 1e-9)


class QueenTests(unittest.TestCase):
    def test_she_is_the_size_she_was(self):
        """Ninety French feet by twenty-five, which is what a ship of her tonnage was built to."""
        hull = SHIP_.parts["Hull"].form
        side = np.array([hull.points[v] for f in hull.faces if f.part.startswith("starboard_") for v in f.verts])
        frames = max(QUEEN.hull.lines.half(s, z) for s in np.linspace(-5, 8, 40) for z in np.linspace(0, 2, 9))
        self.assertAlmostEqual(frames * 2 / PIED, 25, delta=0.1)                     # over the frames, as it was measured
        self.assertTrue(25 < side[:, 0].max() * 2 / PIED < 26, "and planked")
        keel = np.array([hull.points[v] for f in hull.faces if f.part == "keel" for v in f.verts])
        self.assertAlmostEqual(np.ptp(keel[:, 1]) / PIED, 76, delta=3)
        sunk = QUEEN.hull.lines.displacement(0.0)
        self.assertTrue(330 < sunk < 460, sunk)             # tonnes, near enough: a 200 to 300 ton ship, laden

    def test_she_has_forty_guns_and_each_can_be_shut_in(self):
        kinds = Counter(p.kind for p in SHIP_.parts.values())
        self.assertEqual((kinds["gun"], kinds["swivel"], kinds["lid"]), (30, 10, 30))
        for name, part in SHIP_.parts.items():
            if part.kind == "lid":
                gun = SHIP_.parts[part.waits[0]]
                self.assertGreaterEqual(gun.joint.limits[1], part.waits[1], name)
                barrel = SHIP_.parts[f"{gun.name}Barrel"]
                self.assertIn("muzzle", barrel.points)

    def test_nothing_is_wrong_with_her(self):
        self.assertEqual(SHIP_.problems(), [])
        self.assertLessEqual(SHIP_.triangles, SPEC.limits.whole)

    def test_everything_that_moves_is_clear_of_everything_else(self):
        self.assertEqual([str(c) for c in SHIP_.clashes(ignore=MEANT_TO_MEET)], [])

    def test_and_would_be_caught_if_it_were_not(self):
        ship = replace(SHIP_, parts=dict(SHIP_.parts))
        door, lid = ship.parts["CabinDoor"], ship.parts["ChestLid"]
        ship.parts["ChestLid"] = replace(lid, at=(door.at[0] - 0.4, door.at[1] + 0.15, lid.at[2]))
        self.assertIn("ChestLid", {c.other for c in ship.clashes(only=["CabinDoor"], ignore=MEANT_TO_MEET)})

    def test_the_chest_is_in_the_cabin(self):
        """It stood half through the bulkhead: that leans with her lines, and the chest had been put by its station."""
        def spread(piece):
            form = SHIP_.parts["Hull"].form
            return np.array([form.points[v] for f in form.faces if f.part == piece for v in f.verts])
        chest, wall = spread("chest"), spread("cabin_aft")
        near = wall[wall[:, 2] < chest[:, 2].max()]
        self.assertLess(chest[:, 1].max(), near[:, 1].min() - 0.05)

    def test_no_shroud_comes_down_before_a_gun(self):
        for name, ports in (("Fore", QUEEN.upper_ports), ("Main", QUEEN.upper_ports), ("Mizzen", QUEEN.upper_ports)):
            for foot in SHROUDS[name]:
                self.assertTrue(all(abs(foot - port) > 0.30 for port in ports), f"{name} shroud at {foot}")

    def test_her_ground_keeps_a_body_in(self):
        """From the middle of the hold every way out is up through a hatch; take a side away and it is not."""
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        whole = ground(QUEEN, SHIP_)
        rng = np.random.default_rng(1)
        ways = rng.normal(size=(6000, 3))
        ways /= np.linalg.norm(ways, axis=1)[:, None]

        def out(form):
            tree = BVHTree.FromPolygons([tuple(p) for p in form.points], [list(f.verts) for f in form.faces])
            return [w for w in ways if tree.ray_cast(Vector((0.6, 0, -1.2)), Vector(w))[0] is None]

        self.assertTrue(all(w[2] > 0.4 for w in out(whole)))
        broken = whole.pieces({f.part for f in whole.faces} - {p for p in {f.part for f in whole.faces} if "starboard" in p})
        self.assertTrue(any(w[2] < 0 for w in out(broken)))
        with self.assertRaises(FormError):
            whole.pieces({"no such piece"})

    def test_every_way_begins_and_ends_on_something_to_stand_on(self):
        """The shrouds led up to tops with no floor, and down into the sea."""
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        whole = ground(QUEEN, SHIP_)

        def under(form, p):
            tree = BVHTree.FromPolygons([tuple(q) for q in form.points], [list(f.verts) for f in form.faces])
            hit = tree.ray_cast(Vector((*p[:2], p[2] + 0.5)), Vector((0, 0, -1)), 1.2)[0]
            return hit is not None

        for name, (foot, head, *step) in SHIP_.ways.items():
            self.assertTrue(under(whole, step[0] if step else foot), f"the foot of {name}")
            self.assertTrue(under(whole, head), f"the head of {name}")
        bare = whole.pieces({f.part for f in whole.faces if "_top_floor" not in f.part})
        self.assertFalse(under(bare, SHIP_.ways["main_shrouds_s"][1]))

    def test_far_off_she_is_one_light_mesh_of_the_same_size(self):
        far = far_off(QUEEN, SHIP_)
        self.assertLess(far.triangles, 26000)
        self.assertEqual(far.problems(), [])
        self.assertEqual(sum(f.part == "dark" for f in far.faces), 30)              # or the sea shows through her ports
        near = np.vstack([np.array(p.form.points) @ SHIP_.where(n)[:3, :3].T + SHIP_.where(n)[:3, 3] for n, p in SHIP_.parts.items() if p.form and not n.endswith("White")])
        used = np.array([far.points[v] for f in far.faces for v in f.verts])
        np.testing.assert_allclose(used.max(axis=0)[2], near.max(axis=0)[2], atol=0.4)
        np.testing.assert_allclose(used.min(axis=0)[1], near.min(axis=0)[1], atol=0.4)

    def test_the_manifest_is_whole(self):
        book = tomllib.loads(SHIP_.manifest())
        self.assertEqual(set(book["parts"]), set(SHIP_.parts))
        self.assertEqual(set(book["lines"]), {line.name for line in SHIP_.lines})
        for name, part in book["parts"].items():
            self.assertEqual(part["node"].split("__")[-1], name)
            self.assertEqual(len(part.get("states", [])), len(part.get("values", [])))
        self.assertEqual(engine((1, 2, 3)), [1.0, 3.0, -2.0])
        self.assertGreaterEqual(len(book["ways"]), 12)


if __name__ == "__main__":
    unittest.main()
