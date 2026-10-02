import unittest

import bpy

import modelgen.generators.rim as rim
import modelgen.generators.stick_figure as stick_figure
from modelgen.history import BuildHistory
from modelgen.scene import reset_scene


class BuildHistoryTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def record_stick_figure(self):
        with BuildHistory().record(stick_figure) as history:
            obj = stick_figure.build_stick_figure()
        return history, obj

    def test_records_every_verb_in_order(self):
        history, _ = self.record_stick_figure()
        verbs = history.verbs()
        self.assertEqual(verbs[0], "select_faces_by_normal")  # pick the torso's top face
        self.assertEqual(verbs[1], "extrude_faces")           # the shoulder band
        self.assertEqual(verbs[-2:], ["add_modifier", "add_modifier"])  # Mirror, Subdivision
        self.assertIn("to_sphere", verbs)
        self.assertEqual([s.index for s in history.steps], list(range(len(history))))

    def test_recording_restores_the_generator(self):
        originals = {n: getattr(stick_figure, n) for n in ("extrude_faces", "add_modifier")}
        history, _ = self.record_stick_figure()
        for name, fn in originals.items():
            self.assertIs(getattr(stick_figure, name), fn)
        n = len(history)
        reset_scene()
        stick_figure.build_stick_figure()  # unrecorded: the history must not grow
        self.assertEqual(len(history), n)

    def test_restores_even_when_the_build_fails(self):
        original = stick_figure.extrude_faces
        with self.assertRaises(ValueError):
            with BuildHistory().record(stick_figure):
                stick_figure.build_stick_figure(subdiv_levels=-1)
        self.assertIs(stick_figure.extrude_faces, original)

    def test_snapshots_keep_selection_and_growth(self):
        history, obj = self.record_stick_figure()
        first = history[0]
        self.assertFalse(first.evaluated)
        self.assertEqual(len(first.mesh.polygons), 6)  # still the squashed cube
        self.assertEqual(len(first.selected_faces), 1)  # with its top face picked
        self.assertGreater(len(history[1].mesh.polygons), 6)  # the extrude grew it
        last = history[-1]
        self.assertTrue(last.evaluated)  # modifier steps show their result
        self.assertGreater(len(last.mesh.polygons), len(history[-3].mesh.polygons) * 2)
        self.assertIsNot(last.mesh, obj.data)

    def test_new_faces_finds_the_extruded_walls(self):
        history, _ = self.record_stick_figure()
        new = history.new_faces(1)  # extrude of one face: four walls + the moved cap
        self.assertEqual(len(new), 5)
        # Every face the cap was before is gone; the camera-facing (+Y) wall is
        # among the new ones even though extrude reused an old face index for it.
        normals = [history[1].mesh.polygons[i].normal for i in new]
        self.assertTrue(any(n.y > 0.9 for n in normals))
        self.assertEqual(len(history.new_faces(0)), 6)

    def test_place_lights_the_new_geometry(self):
        history, _ = self.record_stick_figure()
        obj = history.place(1, location=(2.0, 0.0, 0.0))
        self.assertEqual(tuple(obj.location), (2.0, 0.0, 0.0))
        self.assertEqual([m.name for m in obj.data.materials], ["HistoryClay", "HistorySelected"])
        lit = {p.index for p in obj.data.polygons if p.material_index == 1}
        self.assertEqual(lit, set(history.new_faces(1)) | set(history[1].selected_faces))
        first = history.place(0)  # everything is new at step 0; only the pick is lit
        self.assertEqual(sum(p.material_index for p in first.data.polygons), 1)
        plain = history.place(1, highlight="none")
        self.assertFalse(any(p.material_index for p in plain.data.polygons))

    def test_works_on_another_generator(self):
        with BuildHistory().record(rim) as history:
            rim.build_rim()
        verbs = history.verbs()
        self.assertEqual(verbs[0], "select_faces_where")  # both caps
        self.assertEqual(verbs.count("inset_faces"), 5)  # lip, dish, spoke ring, boss, spokes
        self.assertIn("poke_selected_faces", verbs)
        self.assertIn("delete_selected_faces", verbs)  # the windows

    def test_clear_frees_the_snapshots(self):
        history, _ = self.record_stick_figure()
        names = [s.mesh.name for s in history.steps]
        history.clear()
        self.assertEqual(len(history), 0)
        self.assertFalse(any(n in bpy.data.meshes for n in names))

    def test_module_without_verbs_is_rejected(self):
        import modelgen.generators.cube as cube
        with self.assertRaises(ValueError):
            with BuildHistory().record(cube):
                pass


if __name__ == "__main__":
    unittest.main()
