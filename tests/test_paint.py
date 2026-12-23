import unittest


from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.paint import BIG, Painter
from modelgen.scene import reset_scene


def _bsdf(mat):
    return next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


class PainterTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.mat = make_material_from_spec("Canvas", MaterialSpec((0.5, 0.4, 0.3, 1.0), roughness=0.6))

    def test_untouched_canvas_is_left_alone(self):
        Painter(self.mat).finish()
        bsdf = _bsdf(self.mat)
        self.assertFalse(bsdf.inputs["Base Color"].is_linked)
        self.assertAlmostEqual(bsdf.inputs["Roughness"].default_value, 0.6, places=5)

    def test_marks_reach_the_shader(self):
        p = Painter(self.mat)
        cheek = p.spot((0.05, 0.0, 1.6), (0.04, BIG, 0.03))
        p.tint((0.8, 0.3, 0.25), cheek, 0.4)
        p.shade(p.remap(p.noise(30.0), 0.9, 1.1))
        p.roughness(0.4, cheek)
        p.bump(p.cells(400.0), 0.05)
        p.bump(p.radial((0.0, 0.0, 0.0), "z", 20.0), 0.3)
        p.finish()
        bsdf = _bsdf(self.mat)
        for socket in ("Base Color", "Roughness", "Normal"):
            self.assertTrue(bsdf.inputs[socket].is_linked, socket)
        # Two reliefs stack: the second bump reads the first one's normal.
        last = bsdf.inputs["Normal"].links[0].from_node
        self.assertEqual(last.type, "BUMP")
        self.assertEqual(last.inputs["Normal"].links[0].from_node.type, "BUMP")

    def test_painting_again_starts_from_a_clean_canvas(self):
        for _ in range(2):
            p = Painter(self.mat)
            p.tint((1.0, 0.0, 0.0), p.spot((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
            p.finish()
        kinds = [n.type for n in self.mat.node_tree.nodes]
        self.assertEqual(kinds.count("BSDF_PRINCIPLED"), 1)
        self.assertEqual(kinds.count("MIX"), 1)
        # The base colour the first coat was laid over is still the canvas's own.
        self.assertAlmostEqual(Painter(self.mat).base[0], 0.5, places=5)

    def test_mirrored_places_read_the_same_on_both_sides(self):
        p = Painter(self.mat)
        self.assertIsNot(p.position(True), p.position(False))
        self.assertIs(p.position(True), p.position(True))


if __name__ == "__main__":
    unittest.main()
