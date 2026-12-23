"""Tests for the Trike vehicle generator."""

from __future__ import annotations

import math
import unittest

import bpy
from mathutils import Vector

from modelgen.generators.trike import REST_POSES, TrikeSpec, build_trike, pose_trike, trike_geometry, wrap_deg
from modelgen.scene import lowest_world_z, reset_scene

# The entity-name contract with the game script (`trick_test.rhai`).
ROOT_CHILDREN = {"BodyRing", "RearFrame", "Clevis", "FoldJoint", "FrontFold", "GimbalYaw"}
FOLD_CHILDREN = {"RearArm", "RearAxle", "RearWheelL", "RearWheelR"}
STEER_CHILDREN = {"Stem", "Frame", "ForkL", "ForkR", "HydraulicPiston"}
PISTON_CHILDREN = {"PistonRodL", "PistonRodR", "FrontAxle", "FrontWheel"}
GIMBAL_CHAIN = ["GimbalYaw", "GimbalPitch", "GimbalRoll"]
GIMBAL_ROLL_CHILDREN = {"Capsule", "Pilot"}
# The articulated pilot (pilot.py): the script leans Spine/Neck and turns Yoke;
# Flint's ik_two_bone on ElbowR/L keeps HandR/L on HandTargetR/L, bending toward PoleR/L.
PILOT_CHILDREN = {"Seat", "Spine", "YokeMount"}
SPINE_CHILDREN = {"Neck", "ShoulderR", "ShoulderL", "PoleR", "PoleL"}
YOKE_CHILDREN = {"HandTargetR", "HandTargetL"}
PILOT_NODE_COUNT = len(PILOT_CHILDREN) + len(SPINE_CHILDREN) + 4 + 1 + len(YOKE_CHILDREN)
# (the "+ 4" is ElbowR/L and HandR/L; the "+ 1" is Yoke under YokeMount)
ALL_NODES = (1 + len(ROOT_CHILDREN) + len(FOLD_CHILDREN) + 2 + len(STEER_CHILDREN)
             + len(PISTON_CHILDREN) + (len(GIMBAL_CHAIN) - 1) + len(GIMBAL_ROLL_CHILDREN)
             + PILOT_NODE_COUNT)
# (the "+ 2" is SteerHead under FrontFold and SteerPivot under SteerHead; GimbalYaw is a root child)


def pilot_meshes(pilot):
    return [o for o in pilot.children_recursive if o.type == "MESH"]


def pilot_points(pilot):
    return [o.matrix_world @ v.co for o in pilot_meshes(pilot) for v in o.data.vertices]

# The numbers the shipped sidecar carried before the steering-head rework
# (2026-09-05); everything behind the head must keep them.
LEGACY = {
    "wheel_radius": 0.3,
    "front_wheel": (0.300000, -1.487876),
    "rear_wheel_rest": (0.300000, 0.612124),
    "fold_joint": (0.765853, 0.297276),
}


lowest_z = lowest_world_z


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
        self.assertEqual([c.name for c in self.objs["FrontFold"].children], ["SteerHead"])
        self.assertEqual([c.name for c in self.objs["SteerHead"].children], ["SteerPivot"])
        self.assertEqual({c.name for c in self.objs["SteerPivot"].children}, STEER_CHILDREN)
        self.assertEqual({c.name for c in self.objs["HydraulicPiston"].children}, PISTON_CHILDREN)
        for parent, child in zip(GIMBAL_CHAIN, GIMBAL_CHAIN[1:]):
            self.assertEqual([c.name for c in self.objs[parent].children], [child])
        self.assertEqual({c.name for c in self.objs["GimbalRoll"].children}, GIMBAL_ROLL_CHILDREN)
        self.assertEqual({c.name for c in self.objs["Pilot"].children}, PILOT_CHILDREN)
        self.assertEqual({c.name for c in self.objs["Spine"].children}, SPINE_CHILDREN)
        for side in "RL":
            self.assertEqual([c.name for c in self.objs[f"Shoulder{side}"].children], [f"Elbow{side}"])
            self.assertEqual([c.name for c in self.objs[f"Elbow{side}"].children], [f"Hand{side}"])
        self.assertEqual([c.name for c in self.objs["YokeMount"].children], ["Yoke"])
        self.assertEqual({c.name for c in self.objs["Yoke"].children}, YOKE_CHILDREN)
        self.assertEqual(len(bpy.data.objects), ALL_NODES)

    def test_pilot_rides_the_gimbal_inside_the_pod(self):
        s = self.spec
        pilot = self.objs["Pilot"]
        self.assertEqual(pilot.type, "EMPTY")
        self.assertEqual(pilot.parent.name, "GimbalRoll")
        self.assertAlmostEqual(pilot.location.length, 0.0)  # seated on the gimbal centre
        centre = Vector(s.capsule)
        pts = pilot_points(pilot)
        self.assertLess(max((p - centre).length for p in pts), s.capsule_radius)
        # Forward cues (visor, hands, yoke) sit ahead of the hips: the figure faces +Y.
        ys = [p.y - centre.y for p in pts]
        self.assertGreater(max(ys), 0.25)
        self.assertGreater(max(ys), -min(ys))
        mats = {m.name for o in pilot_meshes(pilot) for m in o.data.materials}
        self.assertEqual(mats, {"Suit", "Helmet", "Visor", "Yoke", "Seat"})
        # Pivots where the engine expects them: each moving part's origin is its joint,
        # the IK empties sit on the hands, and the yoke mount's Z is the column.
        p = s.pilot
        at = lambda name: self.objs[name].matrix_world.translation - centre  # noqa: E731
        for name, want in (("Spine", p.hip), ("Neck", p.neck), ("ShoulderR", p.shoulder),
                           ("ElbowR", p.elbow), ("HandR", p.hand), ("HandTargetR", p.hand),
                           ("PoleR", p.pole), ("YokeMount", p.yoke_centre), ("Yoke", p.yoke_centre),
                           ("ShoulderL", p.mirrored(p.shoulder)), ("HandL", p.mirrored(p.hand))):
            self.assertAlmostEqual((at(name) - Vector(want)).length, 0.0, places=5, msg=name)
        mount_z = self.objs["YokeMount"].matrix_world.col[2].xyz.normalized()
        self.assertAlmostEqual((mount_z - Vector(p.yoke_axis)).length, 0.0, places=5)
        # The segment lengths the engine reads off the rest offsets.
        self.assertAlmostEqual(self.objs["ElbowR"].location.length, p.upper_len, places=5)
        self.assertAlmostEqual(self.objs["HandR"].location.length, p.fore_len, places=5)
        # The arms rest with slack, the pole hangs out and down from the elbow.
        self.assertLess(p.upper_len + p.fore_len, 0.5)
        self.assertLess((Vector(p.hand) - Vector(p.shoulder)).length, 0.8 * (p.upper_len + p.fore_len))
        self.assertGreater(p.pole[0], p.elbow[0])
        self.assertLess(p.pole[2], p.elbow[2])

    def test_pilot_hands_stay_on_the_yoke(self):
        """Across the whole steer × lean envelope the Python twin of the engine's
        two-bone solve lands each hand on its target with the arm never within
        3 % of straight (so the engine never has to straighten it), the elbows
        on the pole side, and the figure inside the pod."""
        from modelgen.generators.pilot import pose_pilot

        s, p = self.spec, self.spec.pilot
        pilot, centre = self.objs["Pilot"], Vector(s.capsule)
        reach = p.upper_len + p.fore_len
        worst = 0.0
        try:
            for steer in (-35.0, -20.0, 0.0, 20.0, 35.0):
                for pitch in (-p.lean_fwd_max_deg, 0.0, p.lean_back_max_deg):
                    for roll in (-p.lean_roll_max_deg, 0.0, p.lean_roll_max_deg):
                        pose_pilot(pilot, p, steer_deg=steer, lean_pitch_deg=pitch, lean_roll_deg=roll)
                        tag = f"steer {steer:g} pitch {pitch:g} roll {roll:g}"
                        for side in "RL":
                            sh = self.objs[f"Shoulder{side}"].matrix_world.translation
                            el = self.objs[f"Elbow{side}"].matrix_world.translation
                            hand = self.objs[f"Hand{side}"].matrix_world.translation
                            target = self.objs[f"HandTarget{side}"].matrix_world.translation
                            pole = self.objs[f"Pole{side}"].matrix_world.translation
                            self.assertLess((hand - target).length, 0.003, f"{side} hand off the bar at {tag}")
                            d = (target - sh).length
                            worst = max(worst, d / reach)
                            self.assertLess(d, 0.97 * reach, f"{side} arm straight at {tag}: {d / reach:.0%}")
                            axis = (target - sh).normalized()
                            perp = (el - sh) - axis * (el - sh).dot(axis)
                            pole_perp = (pole - sh) - axis * (pole - sh).dot(axis)
                            self.assertGreater(perp.dot(pole_perp), 0.0, f"{side} elbow bent the wrong way at {tag}")
                        self.assertLess(max((q - centre).length for q in pilot_points(pilot)),
                                        s.capsule_radius, f"pilot through the glass at {tag}")
            # The yoke actually turns, the head looks into the turn, the torso leans.
            pose_pilot(pilot, p, steer_deg=35.0)
            hr = self.objs["HandTargetR"].matrix_world.translation - centre
            self.assertGreater(hr.y, p.hand[1] + 0.03)  # right hand forward on a left turn
            fwd = self.objs["Neck"].matrix_world.col[1].xyz
            self.assertLess(fwd.x, -0.1)  # visor toward -X: looking left
            pose_pilot(pilot, p, lean_pitch_deg=p.lean_back_max_deg)
            self.assertLess(self.objs["Neck"].matrix_world.translation.y - centre.y, p.neck[1] - 0.02)
            pose_pilot(pilot, p, lean_roll_deg=p.lean_roll_max_deg)
            self.assertGreater(self.objs["Neck"].matrix_world.translation.x - centre.x, 0.02)
        finally:
            pose_pilot(pilot, p)
        for side in "RL":
            self.assertAlmostEqual(self.objs[f"Shoulder{side}"].rotation_quaternion.angle, 0.0, places=6)
        print(f"\n[pilot] worst reach {worst:.0%} of the arm")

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
        for name in ("FrontFold", "SteerHead", "SteerPivot"):
            self.assertAlmostEqual(
                (self.objs[name].matrix_world.translation - Vector(s.steer_head)).length, 0.0, places=5, msg=name)
        # The hinge pin *is* the head: SteerHead hangs at an exact zero offset from it.
        self.assertEqual(self.objs["FrontFold"].type, "MESH")
        self.assertEqual(tuple(self.objs["SteerHead"].location), (0.0, 0.0, 0.0))
        self.assertEqual(tuple(s.front_pin), tuple(s.steer_head))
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
            elif o.name == "YokeMount":
                pass  # carries the yoke column's tilt (checked in the pilot test)
            else:
                if o.rotation_mode == "QUATERNION":
                    self.assertAlmostEqual(o.rotation_quaternion.angle, 0.0, places=6, msg=o.name)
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
            self.assertEqual(mats, ["Tire", "Rim", "RimMarker"], name)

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
        self.assertTrue(20.0 <= geo["rake_deg"] <= 40.0, geo["rake_deg"])  # bicycle to chopper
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
            # The centre swings on the crown offset (a chord of a 35° arc); the
            # contact patch, a trail behind the axis, moves far less than that.
            chord = 2.0 * s.fork_offset * math.sin(math.radians(17.5))
            self.assertLess(moved, chord + 0.005, f"wheel centre swept {moved:.3f} m at lock")
            # The axle, a crown offset from a raked axis, rises by offset·(1−cos lock)·sin rake.
            rise = s.fork_offset * (1.0 - math.cos(math.radians(35.0))) * math.sin(math.radians(s.rake_deg))
            self.assertLess(abs(locked.z - rest.z), rise + 0.002)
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
        # The front fold pin is the head, and the wheel hangs below and ahead of it.
        for axis in ("y", "z"):
            self.assertAlmostEqual(geo["front_pin"][axis], geo["steer_head"][axis], places=6)
            self.assertAlmostEqual(geo["front_pin"][axis] + geo["front_wheel_from_pin"][axis],
                                   geo["front_wheel"][axis], places=6)
        self.assertAlmostEqual(geo["front_wheel_from_pin"]["y"], -0.330, places=2)
        self.assertAlmostEqual(geo["front_wheel_from_pin"]["z"], -0.401, places=2)

    # -- Front fold ------------------------------------------------------------

    def test_front_pin_is_low_and_behind_the_axle(self):
        s = self.spec
        dy, dz = s.front_pin_from_axle[1], s.front_pin_from_axle[2]
        self.assertAlmostEqual(dy, -0.40, delta=0.02)  # behind the axle (Blender +Y forward)
        self.assertAlmostEqual(dz, 0.33, delta=0.02)   # above it
        # The crown cross-tube must clear the tyre, and the head tube's foot.
        self.assertGreaterEqual(s.fork_length - s.head_tube_drop, s.wheel_radius + s.tube_radius)
        self.assertGreaterEqual(s.head_tube_drop - s.head_tube_below, s.tube_radius)
        self.assertGreater(s.head_tube_drop, s.steerer_top)
        # The clevis lugs straddle the crown and the forks; the pin spans the lugs.
        inner = s.clevis_half_width - s.rear_frame_radius
        self.assertGreater(inner, max(abs(x) for x in s.fork_x) + s.fork_radius)
        self.assertGreater(inner, s.tube_length / 2.0)
        self.assertAlmostEqual(s.front_pin_length / 2.0, s.clevis_half_width + s.rear_frame_radius)
        # The head tube is FrontFold's own mesh, raked in the mesh with the node at identity.
        ft = self.objs["FrontFold"]
        self.assertEqual(ft.type, "MESH")
        pts = [ft.matrix_world @ v.co for v in ft.data.vertices]
        top_rim = [p for p in pts if p.z > s.front_pin[2]]  # a cylinder's vertices are its two rims
        self.assertTrue(top_rim)
        centre = sum(top_rim, Vector()) / len(top_rim)
        a = math.radians(s.rake_deg)
        self.assertAlmostEqual(centre.z - s.front_pin[2], s.head_tube_above * math.cos(a), places=4)
        self.assertAlmostEqual(centre.y - s.front_pin[1], -s.head_tube_above * math.sin(a), places=4)  # leans back
        # The spar now ends at the clevis root, the clevis reaches the pin.
        spar = self.objs["RearFrame"]
        far = max((spar.matrix_world @ v.co for v in spar.data.vertices), key=lambda p: p.y)
        self.assertAlmostEqual(far.y, s.clevis_root[1], delta=s.rear_frame_radius)
        clevis = self.objs["Clevis"]
        self.assertEqual(clevis.parent.name, "TrikeBody")
        xs = [(clevis.matrix_world @ v.co).x for v in clevis.data.vertices]
        self.assertAlmostEqual(max(xs), s.clevis_half_width + s.rear_frame_radius, places=4)
        self.assertAlmostEqual(min(xs), -(s.clevis_half_width + s.rear_frame_radius), places=4)

    def _check_flipped_poses(self, extended: bool):
        """In every rest pose the head is level with the world (its rest orientation
        or the front-to-back mirror of it), the wheel hangs the rest distance below
        the pin, nothing in the front assembly reaches the floor, and the steer axis
        meets the floor within the trail of the contact patch."""
        s = self.spec
        head, pin, wheel = self.objs["SteerHead"], self.objs["FrontFold"], self.objs["FrontWheel"]
        steer = self.objs["SteerPivot"]
        rest_axis = -(steer.matrix_world.col[2].xyz).normalized()  # down the steer axis, at rest
        front_parts = [o for o in pin.children_recursive if o.type == "MESH" and o is not wheel]
        rest_hang = Vector(s.front_wheel_from_pin)
        for name, (pitch, fold) in REST_POSES.items():
            applied = pose_trike(self.root, pitch_deg=pitch, fold_deg=fold, extended=extended)
            mirrored = extended and pitch != 0.0
            law = -pitch + (s.front_fold_extended_deg if mirrored else 0.0)
            self.assertAlmostEqual(applied, wrap_deg(law), places=6, msg=name)
            sign = -1.0 if mirrored else 1.0
            # The wheel hangs the rest offset below the pin (mirrored front-to-back when extended)...
            hang = wheel.matrix_world.translation - pin.matrix_world.translation
            want = Vector((0.0, sign * rest_hang.y, rest_hang.z))
            self.assertAlmostEqual((hang - want).length, 0.0, places=4, msg=name)
            # ...the steer axis is the rest axis or its mirror...
            axis = -(steer.matrix_world.col[2].xyz).normalized()
            self.assertAlmostEqual((axis - Vector((0.0, sign * rest_axis.y, rest_axis.z))).length, 0.0, places=4, msg=name)
            # ...nothing in the front assembly reaches the floor the tyre stands on...
            floor = lowest_world_z(wheel)
            for part in front_parts:
                self.assertGreaterEqual(lowest_world_z(part), floor + 0.02, f"{part.name} in {name}")
            # ...and the steer axis meets that floor a trail from the contact patch:
            # ahead of it at rest and tucked, behind it (a pushed caster) when extended.
            top = steer.matrix_world.translation
            t = (floor - top.z) / axis.z
            ahead = (top + axis * t).y - wheel.matrix_world.translation.y
            self.assertAlmostEqual(ahead, sign * s.trail, delta=1e-3, msg=name)
            self.assertLessEqual(abs(ahead), 0.15, name)
        # The head stands level in every pose: its world X axis stays world X.
        self.assertAlmostEqual(abs(head.matrix_world.col[0].xyz.normalized().x), 1.0, places=5)

    def test_front_fold_extends_the_wheel_when_flipped(self):
        s = self.spec
        wheel = self.objs["FrontWheel"]
        try:
            self._check_flipped_poses(extended=True)
        finally:
            pose_trike(self.root)
        self.assertAlmostEqual((wheel.matrix_world.translation - Vector(s.front_wheel)).length, 0.0, places=5)
        self.assertEqual(tuple(self.root.location), (0.0, 0.0, 0.0))

    def test_front_fold_sweep_clears_the_body(self):
        """Along the flip's front-fold path (fold 0 → rest value while the steering
        swivels 0 → 180°) nothing in the front assembly touches the body. The
        wheel centre is also kept outside the pod sphere, since a vertex-distance
        check alone can miss a tyre passing clean through it."""
        from mathutils.kdtree import KDTree

        s = self.spec
        swing = [self.objs[n] for n in ("FrontWheel", "ForkL", "ForkR", "Frame", "Stem", "FrontFold")]
        body = [self.objs[n] for n in ("RearFrame", "Clevis", "BodyRing", "Capsule")]
        body_pts = [o.matrix_world @ v.co for o in body for v in o.data.vertices]
        tree = KDTree(len(body_pts))
        for i, p in enumerate(body_pts):
            tree.insert(p, i)
        tree.balance()
        wheel, pod = self.objs["FrontWheel"], Vector(s.capsule)
        rest_folds = [wrap_deg(-p + s.front_fold_extended_deg) for p, _ in REST_POSES.values() if p != 0.0]
        try:
            for ff_rest in rest_folds:
                for k in range(0, 21):
                    t = k / 20.0
                    pose_trike(self.root, front_fold_deg=t * ff_rest + 5.0 * (k == 20), steer_deg=t * 180.0, ground=False)
                    gap = min(tree.find(o.matrix_world @ v.co)[2] for o in swing for v in o.data.vertices)
                    self.assertGreater(gap, 0.02, f"front assembly touches the body at fold {t * ff_rest:.0f}°")
                    centre_gap = (wheel.matrix_world.translation - pod).length - s.wheel_radius - s.capsule_radius
                    self.assertGreater(centre_gap, 0.05, f"wheel enters the pod at fold {t * ff_rest:.0f}°")
        finally:
            pose_trike(self.root)

    def test_pose_helper_needs_the_hinges(self):
        with self.assertRaises(ValueError):
            pose_trike(self.objs["FoldJoint"])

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
                             {"BodyRing", "Frame", "RearFrame", "FoldJoint", "FrontFold", "GimbalYaw"})
            self.assertEqual([c.name for c in objs["FrontFold"].children], ["SteerHead"])
            self.assertEqual({c.name for c in objs["SteerPivot"].children}, {"ForkL", "ForkR", "HydraulicPiston"})
            self.assertEqual(objs["FrontFold"].type, "EMPTY")
            self.assertEqual(tuple(objs["FrontFold"].rotation_euler), (0.0, 0.0, 0.0))
            self.assertEqual(tuple(objs["FrontFold"].matrix_world.translation), spec.frame)
            self.assertEqual(tuple(objs["SteerHead"].rotation_euler), (0.0, 0.0, 0.0))
            self.assertEqual(tuple(objs["SteerHead"].location), (0.0, 0.0, 0.0))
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
            # The hinge is the cross-tube; the wheel hangs below and ahead of it.
            self.assertAlmostEqual(geo["front_pin"]["y"], geo["steer_pivot"]["y"], places=6)
            self.assertAlmostEqual(geo["front_wheel_from_pin"]["y"], -0.123913, places=5)
            self.assertAlmostEqual(geo["front_wheel_from_pin"]["z"], -0.448217, places=5)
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
                self.assertIn("fn geo_front_pin_y()", text)
                self.assertIn("fn geo_front_wheel_from_pin_z()", text)
                self.assertIn("fn pilot_yoke_ratio()", text)
                self.assertIn("fn pilot_lean_roll_max_deg()", text)
                self.assertLess(text.index(RHAI_END), text.index("let x"))
                self.assertFalse(splice_rhai(path, self.spec))  # idempotent
                self.assertEqual(text.count("fn geo_wheel_r()"), 1)
                # Line endings are preserved, not converted.
                self.assertEqual(text.count("\r\n"), text.count("\n") if nl == "\r\n" else 0)
