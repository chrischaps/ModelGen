import unittest

import bpy

from modelgen.generators.stick_figure import build_stick_figure
from modelgen.scene import reset_scene


def _evaluated_bounds(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))


class StickFigureTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_returns_linked_mesh_with_modifier_stack(self):
        obj = build_stick_figure()
        self.assertEqual(obj.type, "MESH")
        self.assertEqual(obj.mode, "OBJECT")
        self.assertIs(bpy.context.active_object, obj)
        self.assertIn(obj.name, bpy.context.scene.objects)
        self.assertEqual([m.type for m in obj.modifiers], ["MIRROR", "SUBSURF"])
        self.assertTrue(obj.modifiers[0].use_clip)
        self.assertEqual(obj.modifiers[1].levels, 2)

    def test_base_mesh_is_box_modelled(self):
        obj = build_stick_figure()
        polys = obj.data.polygons
        self.assertGreater(len(polys), 40)  # far more than the starting cube has
        # Extrusions stay quads; the bevel adds a few n-gons at corners, but quads dominate.
        quads = sum(1 for p in polys if len(p.vertices) == 4)
        self.assertGreater(quads / len(polys), 0.7)
        # half-model: nothing crosses the mirror plane
        self.assertGreaterEqual(min(v.co.x for v in obj.data.vertices), -1e-5)
        # the seam is open: no face lies on the mirror plane
        self.assertFalse(any(abs(p.center.x) < 1e-5 for p in polys))

    def test_proportions_and_symmetry(self):
        h = 2.0
        obj = build_stick_figure(height=h)
        (x0, x1), _, (z0, z1) = _evaluated_bounds(obj)
        self.assertAlmostEqual(z1 - z0, h, delta=0.1 * h)
        self.assertAlmostEqual(x0, -x1, delta=1e-3)
        self.assertGreater(x1, 0.3 * h)  # arms reach out sideways

    def test_arms_at_shoulder_height(self):
        h = 1.8
        obj = build_stick_figure(height=h)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = obj.evaluated_get(depsgraph).to_mesh()
        hand = [v.co for v in mesh.vertices if v.co.x > 0.45 * h]
        arm_z = sum(c.z for c in hand) / len(hand)
        torso_top = h - 0.34 - 0.05 * h  # height - head - neck
        self.assertGreater(arm_z, torso_top - 0.12 * h)

    def test_head_is_round_from_above(self):
        obj = build_stick_figure(height=1.8, head_size=0.34)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = obj.evaluated_get(depsgraph).to_mesh()
        zc = max(v.co.z for v in mesh.vertices) - 0.34 * 1.12 / 2.0  # head centre
        ring = [v.co for v in mesh.vertices if abs(v.co.z - zc) < 0.02]
        radii = [(c.x**2 + c.y**2) ** 0.5 for c in ring]
        self.assertGreater(len(ring), 8)
        self.assertLess(max(radii) / min(radii), 1.12, "head cross-section should be circular")

    def test_no_subdiv_option(self):
        obj = build_stick_figure(subdiv_levels=0)
        self.assertEqual([m.type for m in obj.modifiers], ["MIRROR"])

    def test_invalid_args_rejected(self):
        bad = ({"height": 0}, {"limb_thickness": -1}, {"head_size": 0}, {"subdiv_levels": -1})
        for kwargs in bad:
            with self.assertRaises(ValueError):
                build_stick_figure(**kwargs)
