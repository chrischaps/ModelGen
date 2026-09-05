"""Tests for the Trike vehicle generator."""

from __future__ import annotations

import math
import unittest

import bpy
from mathutils import Vector

from modelgen.generators.trike import TrikeSpec, build_trike, trike_geometry
from modelgen.scene import reset_scene

# The entity-name contract with the game script (`trick_test.rhai`).
ROOT_CHILDREN = {"BodyRing", "RearFrame", "FoldJoint", "SteerHead", "GimbalYaw"}
FOLD_CHILDREN = {"RearArm", "RearAxle", "RearWheelL", "RearWheelR"}
STEER_CHILDREN = {"Stem", "Frame", "ForkL", "ForkR", "HydraulicPiston"}
PISTON_CHILDREN = {"PistonRodL", "PistonRodR", "FrontAxle", "FrontWheel"}
GIMBAL_CHAIN = ["GimbalYaw", "GimbalPitch", "GimbalRoll"]
GIMBAL_ROLL_CHILDREN = {"Capsule", "Pilot"}
ALL_NODES = (1 + len(ROOT_CHILDREN) + len(FOLD_CHILDREN) + 1 + len(STEER_CHILDREN)
             + len(PISTON_CHILDREN) + (len(GIMBAL_CHAIN) - 1) + len(GIMBAL_ROLL_CHILDREN))
# (the lone "+ 1" is SteerPivot under SteerHead; GimbalYaw is a root child)

# The numbers the shipped sidecar carried before the steering-head rework
# (2026-09-05); everything behind the head must keep them.
LEGACY = {
    "wheel_radius": 0.3,
    "front_wheel": (0.300000, -1.487876),
    "rear_wheel_rest": (0.300000, 0.612124),
    "fold_joint": (0.765853, 0.297276),
}


def lowest_z(obj) -> float:
    """World Z of the lowest vertex (bound_box is the local box, which a raked
    node's corners drop below the tyre)."""
    return min((obj.matrix_world @ v.co).z for v in obj.data.vertices)


class TrikeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.spec = TrikeSpec()
        cls.root = build_trike(cls.spec)
        cls.objs = {o.name: o for o in bpy.data.objects}

    def test_hierarchy_contract(self):
        self.assertEqual(self.root.type, "EMPTY")
        self.assertEqual({c.name for c in self.root.children}, ROOT_CHILDREN)
        self.assertEqual({c.name for c in self.objs["FoldJoint"].children}, FOLD_CHILDREN)
        self.assertEqual([c.name for c in self.objs["SteerHead"].children], ["SteerPivot"])
        self.assertEqual({c.name for c in self.objs["SteerPivot"].children}, STEER_CHILDREN)
        self.assertEqual({c.name for c in self.objs["HydraulicPiston"].children}, PISTON_CHILDREN)
        for parent, child in zip(GIMBAL_CHAIN, GIMBAL_CHAIN[1:]):
            self.assertEqual([c.name for c in self.objs[parent].children], [child])
        self.assertEqual({c.name for c in self.objs["GimbalRoll"].children}, GIMBAL_ROLL_CHILDREN)
        self.assertEqual(len(bpy.data.objects), ALL_NODES)

    def test_pilot_rides_the_gimbal_inside_the_pod(self):
        pilot = self.objs["Pilot"]
        self.assertEqual(pilot.parent.name, "GimbalRoll")
        self.assertAlmostEqual(pilot.location.length, 0.0)  # seated on the gimbal centre
        centre = Vector(self.spec.capsule)
        reach = max((pilot.matrix_world @ v.co - centre).length for v in pilot.data.vertices)
        self.assertLess(reach, self.spec.capsule_radius)
        # Forward cues (visor, hands, yoke) sit ahead of the hips: the figure faces +Y.
        ys = [v.co.y for v in pilot.data.vertices]
        self.assertGreater(max(ys), 0.25)
        self.assertGreater(max(ys), -min(ys))
        self.assertEqual([m.name for m in pilot.data.materials], ["Suit", "Visor", "Yoke"])

    def test_pod_can_be_empty(self):
        from modelgen.scene import reset_scene
        reset_scene()
        root = build_trike(TrikeSpec(pilot=None))
        self.assertNotIn("Pilot", {o.name for o in root.children_recursive})
        reset_scene()
        type(self).root = build_trike(self.spec)
        type(self).objs = {o.name: o for o in bpy.data.objects}

    def test_pivot_empties_sit_on_their_axes(self):
        s = self.spec
        for name in ("SteerHead", "SteerPivot", "HydraulicPiston", "GimbalYaw", "GimbalPitch", "GimbalRoll"):
            self.assertEqual(self.objs[name].type, "EMPTY", name)
        for name in ("SteerHead", "SteerPivot"):
            self.assertAlmostEqual(
                (self.objs[name].matrix_world.translation - Vector(s.steer_head)).length, 0.0, places=5, msg=name)
        self.assertAlmostEqual(
            (self.objs["HydraulicPiston"].matrix_world.translation - Vector(s.front_axle)).length, 0.0, places=5)
        self.assertEqual(tuple(self.objs["GimbalRoll"].matrix_world.translation), s.capsule)
        self.assertAlmostEqual(self.objs["Capsule"].location.length, 0.0)

    def test_piston_rods_hide_inside_the_forks_at_rest(self):
        rod, fork = self.objs["PistonRodL"], self.objs["ForkL"]
        self.assertLess(self.spec.piston_rod_radius, self.spec.fork_radius)
        self.assertAlmostEqual((rod.matrix_world.translation - fork.matrix_world.translation).length, 0.0, places=6)

    def test_rest_transforms_are_identity_rotation(self):
        rake = math.radians(self.spec.rake_deg)
        for o in self.root.children_recursive:
            if o.name == "SteerHead":
                # The one non-identity rest rotation: the head-tube rake about X.
                for got, want in zip(o.rotation_euler, (rake, 0.0, 0.0)):
                    self.assertAlmostEqual(got, want, places=6)
            else:
                self.assertEqual(tuple(o.rotation_euler), (0.0, 0.0, 0.0), o.name)
            self.assertEqual(tuple(o.scale), (1.0, 1.0, 1.0), o.name)
            self.assertEqual(o.matrix_parent_inverse, o.matrix_parent_inverse.Identity(4), o.name)

    def test_pivots_where_the_script_expects(self):
        s = self.spec
        self.assertAlmostEqual((self.objs["FoldJoint"].location - Vector(s.fold_joint)).length, 0.0)
        fw = self.objs["FrontWheel"]
        self.assertAlmostEqual((fw.matrix_world.translation - Vector(s.front_wheel)).length, 0.0, places=6)
        wl = self.objs["RearWheelL"].location
        self.assertAlmostEqual(wl.x, -s.track_half_width)
        self.assertAlmostEqual(self.objs["RearWheelR"].location.x, s.track_half_width)
        self.assertAlmostEqual(wl.y, s.rear_wheel_y)
        self.assertAlmostEqual(wl.z, s.rear_wheel_z)

    def test_wheels_touch_the_ground(self):
        for name in ("FrontWheel", "RearWheelL", "RearWheelR"):
            self.assertAlmostEqual(lowest_z(self.objs[name]), 0.0, delta=1e-3, msg=name)

    def test_wheel_materials_in_engine_order(self):
        for name in ("FrontWheel", "RearWheelL", "RearWheelR"):
            mats = [m.name for m in self.objs[name].data.materials]
            self.assertEqual(mats, ["Tire", "Spoke", "SpokeMarker", "Hub"], name)

    def test_reference_topology(self):
        expect = {"BodyRing": 384, "Capsule": 162, "FoldJoint": 32, "RearArm": 64,
                  "Frame": 32, "FrontAxle": 32, "RearAxle": 32, "ForkL": 32}
        for name, n in expect.items():
            self.assertEqual(len(self.objs[name].data.vertices), n, name)

    def test_capsule_is_translucent(self):
        mat = self.objs["Capsule"].data.materials[0]
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        self.assertAlmostEqual(bsdf.inputs["Alpha"].default_value, 0.5)

    # -- Steering head ---------------------------------------------------------

    def test_steer_axis_hits_ground_ahead_of_contact(self):
        geo = trike_geometry(self.spec)
        h, a = geo["steer_head"], geo["steer_axis"]
        t = -h["y"] / a["y"]  # march down the axis to y = 0 (engine frame)
        self.assertGreater(t, 0.0)
        ground_z = h["z"] + t * a["z"]
        self.assertAlmostEqual(ground_z, geo["front_wheel"]["z"] - geo["trail"], delta=1e-3)
        # Everything behind the head is untouched by the rework.
        self.assertAlmostEqual(geo["wheel_radius"], LEGACY["wheel_radius"], places=6)
        for key in ("front_wheel", "rear_wheel_rest", "fold_joint"):
            self.assertAlmostEqual(geo[key]["y"], LEGACY[key][0], places=5, msg=key)
            self.assertAlmostEqual(geo[key]["z"], LEGACY[key][1], places=5, msg=key)

    def test_rake_within_bicycle_range(self):
        geo = trike_geometry(self.spec)
        self.assertTrue(20.0 <= geo["rake_deg"] <= 25.0, geo["rake_deg"])
        self.assertTrue(0.03 <= geo["trail"] <= 0.05, geo["trail"])
        a = geo["steer_axis"]
        self.assertAlmostEqual(a["x"] ** 2 + a["y"] ** 2 + a["z"] ** 2, 1.0, places=6)
        self.assertLess(a["y"], 0.0)  # points down...
        self.assertLess(a["z"], 0.0)  # ...and forward (engine -Z)
        # SteerPivot-local: the piston slides straight down local Y and rests
        # a fork length below the head, a fork offset ahead of the axis.
        self.assertEqual((geo["fork_axis"]["x"], geo["fork_axis"]["y"], geo["fork_axis"]["z"]), (0.0, -1.0, 0.0))
        self.assertAlmostEqual(geo["piston_rest"]["y"], -geo["fork_length"], places=6)
        self.assertAlmostEqual(geo["piston_rest"]["z"], -geo["fork_offset"], places=6)
        self.assertGreater(geo["fork_offset"], 0.0)

    def test_wheel_stays_over_contact_at_lock(self):
        s = self.spec
        steer, wheel = self.objs["SteerPivot"], self.objs["FrontWheel"]
        rest = wheel.matrix_world.translation.copy()
        steer.rotation_euler.z = math.radians(35.0)
        bpy.context.view_layer.update()
        try:
            locked = wheel.matrix_world.translation
            moved = (locked.xy - rest.xy).length
            self.assertLess(moved, 2.0 * s.trail, f"wheel centre swept {moved:.3f} m at lock")
            self.assertLess(abs(locked.z - rest.z), 0.01)  # the axle barely rises or falls
            # Steering about a raked axis cambers the wheel by asin(sin(steer)·sin(rake)),
            # so the inner edge of this wide flat tyre dips below the ground plane by up
            # to half the tyre width times that sine. Anything beyond that is a bug.
            camber_sin = math.sin(math.radians(35.0)) * math.sin(math.radians(s.rake_deg))
            self.assertGreater(lowest_z(wheel), -(s.wheel_width / 2.0) * camber_sin - 0.002)
        finally:
            steer.rotation_euler.z = 0.0
            bpy.context.view_layer.update()

    # -- Data export -----------------------------------------------------------

    def test_geometry_sidecar_matches_script_constants(self):
        geo = trike_geometry(self.spec)
        self.assertAlmostEqual(geo["front_wheel"]["y"], 0.300, places=3)
        self.assertAlmostEqual(geo["front_wheel"]["z"], -1.488, places=3)
        self.assertAlmostEqual(geo["fold_joint"]["y"], 0.766, places=3)
        self.assertAlmostEqual(geo["fold_joint"]["z"], 0.297, places=3)
        self.assertAlmostEqual(geo["rear_wheel_from_fold"]["y"], -0.466, places=3)
        self.assertAlmostEqual(geo["rear_wheel_from_fold"]["z"], 0.315, places=3)
        self.assertAlmostEqual(geo["capsule"]["y"], 0.600, places=3)
        self.assertAlmostEqual(geo["capsule"]["z"], -0.299, places=3)
        self.assertAlmostEqual(geo["wheel_deg_per_m"], 191.0, delta=0.1)
        # The piston rests below the steering head, down the fork axis.
        self.assertLess(geo["piston_rest"]["y"], 0.0)
        self.assertAlmostEqual(geo["fork_axis"]["y"] ** 2 + geo["fork_axis"]["z"] ** 2, 1.0, places=6)
        # The head is ahead of and above the old cross-tube (engine z = -1.04, y = 0.42).
        self.assertLess(geo["steer_head"]["z"], -1.04)
        self.assertGreater(geo["steer_head"]["y"], 0.42)

    def test_cross_tube_front_end_reproduces_the_old_geometry(self):
        """front_end="cross_tube" is the rollback: the 2026-09-04 vertical head under
        an identity SteerHead, with the sidecar numbers the scripts shipped with."""
        from modelgen.scene import reset_scene
        reset_scene()
        spec = TrikeSpec(front_end="cross_tube")
        root = build_trike(spec)
        objs = {o.name: o for o in bpy.data.objects}
        try:
            self.assertEqual({c.name for c in root.children},
                             {"BodyRing", "Frame", "RearFrame", "FoldJoint", "SteerHead", "GimbalYaw"})
            self.assertEqual({c.name for c in objs["SteerPivot"].children}, {"ForkL", "ForkR", "HydraulicPiston"})
            self.assertEqual(tuple(objs["SteerHead"].rotation_euler), (0.0, 0.0, 0.0))
            self.assertEqual(tuple(objs["SteerHead"].matrix_world.translation), spec.frame)
            self.assertAlmostEqual(objs["SteerPivot"].location.length, 0.0)
            self.assertAlmostEqual((objs["FrontWheel"].matrix_world.translation - Vector(spec.front_wheel)).length, 0.0, places=6)
            geo = trike_geometry(spec)
            self.assertEqual(geo["front_end"], "cross_tube")
            self.assertEqual(geo["rake_deg"], 0.0)
            self.assertLess(geo["trail"], 0.0)  # the old axis met the ground well behind the patch
            self.assertAlmostEqual(geo["steer_pivot"]["y"], 0.423913, places=5)
            self.assertAlmostEqual(geo["steer_pivot"]["z"], -1.039659, places=5)
            self.assertAlmostEqual(geo["piston_rest"]["y"], -0.123913, places=5)
            self.assertAlmostEqual(geo["piston_rest"]["z"], -0.448217, places=5)
            self.assertAlmostEqual(geo["fork_axis"]["y"], -0.258819, places=5)
            self.assertAlmostEqual(geo["fork_axis"]["z"], -0.965926, places=5)
        finally:
            reset_scene()
            type(self).root = build_trike(self.spec)
            type(self).objs = {o.name: o for o in bpy.data.objects}

    def test_front_end_must_be_known(self):
        with self.assertRaises(ValueError):
            TrikeSpec(front_end="hover").steer_head

    def test_rhai_block_round_trips(self):
        import tempfile
        from pathlib import Path

        from modelgen.generators.trike import RHAI_BEGIN, RHAI_END, splice_rhai

        with tempfile.TemporaryDirectory() as d:
            for nl in ("\n", "\r\n"):
                path = Path(d) / f"t{len(nl)}.rhai"
                path.write_bytes(f"// header{nl}// ── more ──{nl}let x = geo_wheel_r();{nl}".encode("utf-8"))
                self.assertTrue(splice_rhai(path, self.spec))
                text = path.read_bytes().decode("utf-8")
                self.assertIn(RHAI_BEGIN, text)
                self.assertIn("fn geo_rake_deg()", text)
                self.assertLess(text.index(RHAI_END), text.index("let x"))
                self.assertFalse(splice_rhai(path, self.spec))  # idempotent
                self.assertEqual(text.count("fn geo_wheel_r()"), 1)
                # Line endings are preserved, not converted.
                self.assertEqual(text.count("\r\n"), text.count("\n") if nl == "\r\n" else 0)
