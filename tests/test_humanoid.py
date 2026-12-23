import math
import tempfile
import unittest
from pathlib import Path

import bmesh
import bpy

from modelgen.export import export_gltf, export_levels
from modelgen.gamecheck import check_character, read_glb
from modelgen.gameready import lod_switches
from modelgen.generators.humanoid import (
    PRESETS,
    SLOTS,
    Frame,
    HumanoidSpec,
    Outfit,
    build_game_humanoid,
    build_humanoid,
    humanoid_joints,
    humanoid_preset,
    rig_humanoid_figure,
)
from modelgen.rigging import HUMANOID_BONES, HUMANOID_FULL_BONES
from modelgen.scene import apply_modifier, reset_scene


def _evaluated(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_object(obj, depsgraph)
    return bm


def _slot_names(obj):
    return [m.name.split(".")[-1] for m in obj.data.materials]


class HumanoidModelTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_returns_half_cage_under_mirror_and_subsurf(self):
        obj = build_humanoid()
        self.assertEqual(obj.type, "MESH")
        self.assertEqual(obj.mode, "OBJECT")
        self.assertEqual([m.type for m in obj.modifiers], ["MIRROR", "SUBSURF"])
        self.assertGreaterEqual(min(v.co.x for v in obj.data.vertices), -1e-6)
        self.assertEqual(tuple(_slot_names(obj)), SLOTS)
        # The modelling scaffolding is gone: no saved selections left as groups.
        self.assertFalse([g.name for g in obj.vertex_groups if g.name.startswith("sel.")])

    def test_cage_is_quads_and_triangles_only(self):
        obj = build_humanoid()
        sides = {len(p.vertices) for p in obj.data.polygons}
        self.assertLessEqual(sides, {3, 4})
        quads = sum(1 for p in obj.data.polygons if len(p.vertices) == 4)
        self.assertGreater(quads / len(obj.data.polygons), 0.9)

    def test_surface_is_watertight_for_every_preset(self):
        for name, spec in PRESETS.items():
            with self.subTest(preset=name):
                reset_scene()
                bm = _evaluated(build_humanoid(spec))
                self.assertEqual(sum(e.is_boundary for e in bm.edges), 0)
                self.assertEqual(sum(not e.is_manifold for e in bm.edges), 0)
                bm.free()

    def test_stands_on_the_floor_at_its_height(self):
        for name, spec in PRESETS.items():
            with self.subTest(preset=name):
                reset_scene()
                bm = _evaluated(build_humanoid(spec))
                zs = [v.co.z for v in bm.verts]
                self.assertAlmostEqual(min(zs), 0.0, delta=0.02)
                # Short hair stands a little proud of the skull the spec measures.
                self.assertAlmostEqual(max(zs), spec.height, delta=spec.height * 0.05)
                xs = [v.co.x for v in bm.verts]
                self.assertAlmostEqual(min(xs), -max(xs), delta=1e-4)
                bm.free()

    def test_game_mesh_fits_a_character_budget(self):
        bm = _evaluated(build_humanoid())
        triangles = sum(len(f.verts) - 2 for f in bm.faces)
        bm.free()
        self.assertGreater(triangles, 4000)
        self.assertLess(triangles, 15000)

    def test_has_five_fingers_a_side(self):
        f = Frame(HumanoidSpec())
        obj = build_humanoid()
        # Past the knuckles the hand is five separate tubes: slice it there.
        x = f.palm_x1 + min(f.finger_lengths) * 0.5
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        crossing = [e for e in bm.edges if (e.verts[0].co.x - x) * (e.verts[1].co.x - x) < 0]
        seen, tubes = set(), 0
        for edge in crossing:
            if edge in seen:
                continue
            tubes += 1
            stack = [edge]
            while stack:
                e = stack.pop()
                if e in seen:
                    continue
                seen.add(e)
                stack += [o for face in e.link_faces for o in face.edges if o in crossing and o not in seen]
        bm.free()
        self.assertEqual(tubes, 4)   # four fingers cross; the thumb stops short of this slice
        self.assertEqual(len(f.finger_lengths), 4)

    def test_outfit_moves_the_hemlines(self):
        def painted(spec, slot):
            reset_scene()
            obj = build_humanoid(spec)
            index = _slot_names(obj).index(slot)
            # Copies: the mesh is freed by the next reset_scene().
            return [p.center.copy() for p in obj.data.polygons if p.material_index == index]

        f = Frame(HumanoidSpec())
        long_sleeves = painted(HumanoidSpec(outfit=Outfit(sleeves="long")), "Top")
        short_sleeves = painted(HumanoidSpec(outfit=Outfit(sleeves="short")), "Top")
        bare_arms = painted(HumanoidSpec(outfit=Outfit(sleeves="none")), "Top")
        reach = lambda centres: max(p.x for p in centres)  # noqa: E731
        self.assertGreater(reach(long_sleeves), f.elbow_x)
        self.assertLess(reach(short_sleeves), f.elbow_x)
        self.assertLess(reach(bare_arms), reach(short_sleeves))
        shorts = painted(HumanoidSpec(outfit=Outfit(trousers="shorts", footwear="shoes")), "Bottom")
        self.assertGreater(min(p.z for p in shorts), f.knee_z)
        self.assertFalse(painted(HumanoidSpec(outfit=Outfit(footwear="barefoot")), "Shoes"))
        self.assertFalse(painted(HumanoidSpec(outfit=Outfit(hair_style="bald")), "Hair"))

    def test_spec_changes_the_silhouette(self):
        def half_width_at(spec, frac):
            reset_scene()
            f = Frame(spec)
            bm = _evaluated(build_humanoid(spec))
            z = f.torso_z(frac)
            width = max(v.co.x for v in bm.verts if abs(v.co.z - z) < f.c * 0.02 and v.co.x < f.shoulder_x)
            bm.free()
            return width

        self.assertGreater(half_width_at(HumanoidSpec(waist=1.4), 0.715), half_width_at(HumanoidSpec(), 0.715) * 1.2)
        self.assertGreater(Frame(HumanoidSpec(heads=5.0)).head_h, Frame(HumanoidSpec(heads=7.5)).head_h * 1.4)

    def test_rejects_nonsense(self):
        for bad in (HumanoidSpec(height=0.0), HumanoidSpec(heads=2.0), HumanoidSpec(arms=-1.0),
                    HumanoidSpec(outfit=Outfit(sleeves="puffy"))):
            with self.assertRaises(ValueError):
                build_humanoid(bad)
        with self.assertRaises(KeyError):
            humanoid_preset("nobody")

    def test_seams_are_marked_and_spare_the_face(self):
        f = Frame(HumanoidSpec())
        obj = build_humanoid()
        seams = [e for e in obj.data.edges if e.use_seam]
        self.assertGreater(len(seams), 60)
        verts = obj.data.vertices
        skin = _slot_names(obj).index("Skin")
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        for e in bm.edges:
            mid = (e.verts[0].co + e.verts[1].co) / 2.0
            # (The head is cut off the neck under the jaw, well behind the chin.)
            on_face = mid.z > f.c and mid.y > f.head_y + f.head_d * 0.3
            if e.seam and on_face and all(face.material_index == skin for face in e.link_faces):
                self.fail(f"a seam crosses the face at {tuple(round(c, 3) for c in mid)}")
        bm.free()
        self.assertTrue(verts)


def _pieces(bm) -> int:
    """How many separate surfaces the mesh is made of."""
    seen, pieces = set(), 0
    for start in bm.verts:
        if start.index in seen:
            continue
        pieces += 1
        stack = [start]
        seen.add(start.index)
        while stack:
            for e in stack.pop().link_edges:
                for v in e.verts:
                    if v.index not in seen:
                        seen.add(v.index)
                        stack.append(v)
    return pieces


class HumanoidHeadTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_features_are_modelled_into_the_head_not_stuck_on(self):
        obj = build_humanoid()
        names = _slot_names(obj)
        for gone in ("Brow", "Lid", "Pupil"):
            self.assertNotIn(gone, names)
        bm = _evaluated(obj)
        # Lids, lips, nose, ears and hair are all one skin; only the eyeballs float.
        self.assertEqual(_pieces(bm), 3)
        used = {names[face.material_index] for face in bm.faces}
        self.assertLessEqual({"Skin", "Hair", "Lips", "Inner", "Eye", "Iris"}, used)
        bm.free()

    def test_face_has_a_profile(self):
        f = Frame(HumanoidSpec())
        obj = build_humanoid()
        names = _slot_names(obj)
        bm = _evaluated(obj)
        hh = f.head_h

        def front(slot, x_lo, x_hi, z_lo, z_hi):
            return max(v.co.y for face in bm.faces if names[face.material_index] == slot for v in face.verts
                       if x_lo <= v.co.x <= x_hi and f.c + hh * z_lo <= v.co.z <= f.c + hh * z_hi)

        nose = front("Skin", 0.0, hh * 0.05, 0.28, 0.42)
        cheek = front("Skin", f.eye_x, f.eye_x + hh * 0.03, 0.30, 0.40)
        lips = front("Lips", 0.0, hh * 0.05, 0.15, 0.27)
        chin = front("Skin", 0.0, hh * 0.05, 0.0, 0.10)
        socket = min(v.co.y for face in bm.faces if names[face.material_index] == "Inner" for v in face.verts
                     if v.co.x > 0 and v.co.z > f.c + hh * 0.35)
        bm.free()
        self.assertGreater(nose, cheek + hh * 0.06)         # a nose stands off the face,
        self.assertGreater(nose, lips + hh * 0.02)          # further than the lips,
        self.assertGreater(lips, chin)                      # which lead the chin,
        self.assertLess(lips - chin, hh * 0.05)             # though not by much;
        self.assertLess(socket, cheek - hh * 0.05)          # and the eyes are set in sockets.

    def test_eyes_and_jaw_follow_the_spec(self):
        base, big = Frame(HumanoidSpec()), Frame(HumanoidSpec(eyes=1.25))
        self.assertGreater(big.eye_a, base.eye_a * 1.15)
        for f in (base, big, Frame(humanoid_preset("stylized"))):
            half = f.head_w / 2.0
            self.assertGreater(f.eye_x - f.eye_a, half * f.face_cols[0])     # clear of the nose
            self.assertLess(f.eye_x + f.eye_a, half * f.face_cols[1])        # and inside the orbit
        thick = Frame(HumanoidSpec(neck=1.4))
        self.assertLess(thick.neck_top_r, thick.neck_r)                      # a neck no wider than its jaw

    def test_hair_grows_locks_and_bald_grows_none(self):
        obj = build_humanoid()
        hair = _slot_names(obj).index("Hair")
        haired = sum(1 for p in obj.data.polygons if p.material_index == hair)
        self.assertGreater(haired, 150)
        # Locks break the hairline: the hair's lower edge is not one level line.
        f = Frame(HumanoidSpec())
        verts = obj.data.vertices
        behind = [verts[i].co.z for p in obj.data.polygons if p.material_index == hair for i in p.vertices
                  if verts[i].co.y < f.head_y - f.head_d * 0.3]
        self.assertLess(min(behind), f.c + f.head_h * 0.30)
        reset_scene()
        bald = build_humanoid(HumanoidSpec(outfit=Outfit(hair_style="bald")))
        hair = _slot_names(bald).index("Hair")
        self.assertEqual(sum(1 for p in bald.data.polygons if p.material_index == hair), 0)
        bm = _evaluated(bald)
        self.assertEqual(sum(not e.is_manifold for e in bm.edges), 0)
        bm.free()

    def test_head_is_painted_not_flat_coloured(self):
        obj = build_humanoid(humanoid_preset("hero"))
        mats = {m.name.split(".")[-1]: m for m in obj.data.materials}
        for slot in ("Skin", "Hair", "Eye", "Iris", "Lips"):
            bsdf = next(n for n in mats[slot].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            self.assertTrue(bsdf.inputs["Base Color"].is_linked, slot)
        for slot in ("Skin", "Hair"):
            bsdf = next(n for n in mats[slot].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            self.assertTrue(bsdf.inputs["Roughness"].is_linked, slot)
            self.assertTrue(bsdf.inputs["Normal"].is_linked, slot)
        # Nothing here is glossy plastic.
        self.assertGreaterEqual(Outfit().materials()["Skin"].roughness, 0.55)
        self.assertGreaterEqual(Outfit().materials()["Hair"].roughness, 0.65)


class HumanoidRigTests(unittest.TestCase):
    def setUp(self):
        reset_scene()

    def test_joints_cover_the_full_bone_table_and_sit_inside_the_mesh(self):
        spec = HumanoidSpec()
        joints = humanoid_joints(spec)
        needed = {j for _bone, head, tail, _parent in HUMANOID_FULL_BONES for j in (head, tail)}
        self.assertLessEqual(needed, set(joints))
        self.assertEqual(joints["root"], (0.0, 0.0, 0.0))
        obj = build_humanoid(spec)
        apply_modifier(obj, "Mirror")
        apply_modifier(obj, "Subdivision")
        lo = [min(v.co[i] for v in obj.data.vertices) for i in range(3)]
        hi = [max(v.co[i] for v in obj.data.vertices) for i in range(3)]
        for name, point in joints.items():
            if name.startswith("root"):
                continue
            for i in range(3):
                self.assertGreaterEqual(point[i], lo[i] - 0.01, name)
                self.assertLessEqual(point[i], hi[i] + 0.01, name)

    def test_rig_keeps_the_shared_bone_names_and_adds_hands(self):
        obj = build_humanoid()
        arm = rig_humanoid_figure(obj)
        names = {b.name for b in arm.data.bones}
        for bone, *_ in HUMANOID_BONES:
            self.assertIn(bone, names)
            if bone.endswith(".R"):
                self.assertIn(bone[:-2] + ".L", names)
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for side in "RL":
                self.assertEqual(arm.data.bones[f"{finger}.01.{side}"].parent.name, f"hand.{side}")
                self.assertEqual(arm.data.bones[f"{finger}.03.{side}"].parent.name, f"{finger}.02.{side}")
        self.assertEqual(len(arm.data.bones), 52)
        self.assertFalse(arm.data.bones["root"].use_deform)

    def test_weights_are_limited_normalised_and_the_face_is_rigid(self):
        obj = build_humanoid()
        rig_humanoid_figure(obj)
        head = obj.vertex_groups["head"].index
        rigid = {i for i, s in enumerate(_slot_names(obj)) if s in ("Hair", "Eye", "Iris", "Lips", "Inner")}
        rigid_verts = {v for p in obj.data.polygons if p.material_index in rigid for v in p.vertices}
        self.assertTrue(rigid_verts)
        for v in obj.data.vertices:
            weights = [g for g in v.groups if g.weight > 1e-6]
            self.assertLessEqual(len(weights), 4)
            self.assertAlmostEqual(sum(g.weight for g in weights), 1.0, places=4)
            if v.index in rigid_verts:
                self.assertEqual([g.group for g in weights], [head])

    def test_existing_clips_pose_the_figure(self):
        from modelgen.animations.walk_cycle import build_walk_cycle

        obj = build_humanoid()
        arm = rig_humanoid_figure(obj)
        f = Frame(HumanoidSpec())
        action = build_walk_cycle(arm)
        self.assertTrue(action.name.startswith("WalkCycle"))
        bpy.context.scene.frame_set(9)
        bm = _evaluated(obj)
        # Arms came down out of the T-pose: no hand is out at the wrist's reach.
        self.assertLess(max(abs(v.co.x) for v in bm.verts), f.wrist_x * 0.75)
        self.assertGreater(max(v.co.z for v in bm.verts), HumanoidSpec().height * 0.95)
        bm.free()


class GameReadyTests(unittest.TestCase):
    """One full bake-and-export, shared: it is the slow part."""

    @classmethod
    def setUpClass(cls):
        reset_scene()
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name)
        cls.character = build_game_humanoid(textures_dir=out / "tex", texture_size=256, lods=3)
        cls.facts = {
            "names": [o.name for o in cls.character.lods],
            "modifiers": [[m.type for m in o.modifiers] for o in cls.character.lods],
            "materials": [[m.name for m in o.data.materials] for o in cls.character.lods],
            "uv": [(len(o.data.uv_layers), o.data.uv_layers[0].active_render) for o in cls.character.lods],
        }
        chin = Frame(HumanoidSpec()).c
        bm = bmesh.new()
        bm.from_mesh(cls.character.lods[0].data)
        uv = bm.loops.layers.uv.active
        area = {True: 0.0, False: 0.0}
        for face in bm.faces:
            a, b, c, *rest = [loop[uv].uv for loop in face.loops]
            corners = [a, b, c, *rest]
            shoelace = sum(p.x * q.y - q.x * p.y for p, q in zip(corners, corners[1:] + corners[:1]))
            area[face.calc_center_median().z > chin] += abs(shoelace) / 2.0
        bm.free()
        cls.facts["head_share"] = area[True] / (area[True] + area[False])
        cls.facts["coverage"] = area[True] + area[False]
        from modelgen.animation import build_clip_set
        from modelgen.animations.breathing_idle import build_breathing_idle
        from modelgen.animations.walk_cycle import build_walk_cycle

        arm = cls.character.armature
        build_clip_set(arm, [("idle", lambda: build_breathing_idle(arm)), ("walk", lambda: build_walk_cycle(arm))])
        cls.glb = export_gltf(out / "humanoid.glb", glb=True, extras=True, animation_mode="ACTIONS", sampled=False)
        cls.together = check_character(cls.glb)
        cls.files = export_levels(out / "levels.glb", cls.character.lods, animation_mode="ACTIONS", sampled=False)
        cls.reports = [check_character(f, require_clips=("BreathingIdle", "WalkCycle")) for f in cls.files]
        cls.bands_kept = ["flint_lod" in o.data for o in cls.character.lods]

    @classmethod
    def tearDownClass(cls):
        reset_scene()
        for image in list(bpy.data.images):
            bpy.data.images.remove(image)
        cls.tmp.cleanup()

    def test_levels_are_resolved_meshes_on_one_rig(self):
        self.assertEqual(self.facts["names"], ["Humanoid_LOD0", "Humanoid_LOD1", "Humanoid_LOD2"])
        self.assertEqual(self.facts["modifiers"], [["ARMATURE"]] * 3)
        self.assertEqual(self.facts["materials"], [["Humanoid"]] * 3)
        self.assertEqual(self.facts["uv"], [(1, True)] * 3)
        tris = self.character.triangles
        self.assertGreater(tris[0], tris[1] * 3)
        self.assertGreater(tris[1], tris[2] * 1.5)

    def test_head_gets_the_texels(self):
        # A head is an eighth of the height and where everyone looks.
        self.assertGreater(self.facts["head_share"], 0.30)
        self.assertGreater(self.facts["coverage"], 0.5)
        self.assertLessEqual(self.facts["coverage"], 1.0 + 1e-6)

    def test_atlas_is_written_and_painted(self):
        atlas = self.character.atlas
        self.assertEqual(atlas.size, 256)
        for path in atlas.paths():
            self.assertTrue(path.exists(), path)
            self.assertGreater(path.stat().st_size, 2000)

    def test_exported_file_passes_the_game_check(self):
        self.assertEqual([f.name for f in self.files], ["levels.glb", "levels_lod1.glb", "levels_lod2.glb"])
        for report in self.reports:
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(report.bones, 52)
            self.assertEqual(report.animations, ["BreathingIdle", "WalkCycle"])
            self.assertEqual(len(report.meshes), 1)
            self.assertEqual({(w, h) for _n, w, h in report.textures}, {(256, 256)})
            mesh = report.meshes[0]
            self.assertTrue(mesh.skinned)
            self.assertIsNone(mesh.lod)
            self.assertLessEqual(mesh.max_influences, 4)
            self.assertEqual(mesh.materials, 1)
        self.assertEqual([r.triangles for r in self.reports], self.character.triangles)
        self.assertEqual(self.bands_kept, [True] * 3)   # and the scene is as it was

    def test_skinned_levels_may_not_share_a_file(self):
        """Flint reads distance bands on still meshes only: all three drew at once."""
        self.assertEqual(len(self.together.problems), 1, self.together.summary())
        self.assertIn("draws them all at once", self.together.problems[0])

    def test_lod_bands_reach_the_file_in_gltf_axes(self):
        gltf, _blob = read_glb(self.glb)
        bands = sorted((m["extras"]["flint_lod"] for m in gltf["meshes"]), key=lambda b: b.get("near", 0.0))
        self.assertNotIn("near", bands[0])
        self.assertNotIn("far", bands[-1])
        self.assertAlmostEqual(bands[0]["far"], bands[1]["near"])
        self.assertAlmostEqual(bands[1]["far"], bands[2]["near"])
        # glTF is Y-up: the box is as tall as the figure along Y.
        self.assertAlmostEqual(bands[0]["ref_max"][1] - bands[0]["ref_min"][1], 1.75, delta=0.1)
        self.assertAlmostEqual(bands[0]["ref_min"][1], 0.0, delta=0.02)

    def test_check_catches_what_an_engine_would(self):
        strict = check_character(self.glb, max_triangles=1000, max_bones=20, require_clips=("Backflip",))
        text = "\n".join(strict.problems)
        self.assertFalse(strict.ok)
        self.assertIn("budget is 1000", text)
        self.assertIn("52 bones", text)
        self.assertIn("'Backflip'", text)


class LodSwitchTests(unittest.TestCase):
    def test_switches_follow_the_engine_rule(self):
        self.assertEqual(lod_switches(1.0, [8000]), [])
        first, second = lod_switches(1.25, [8000, 2000, 1000])
        self.assertAlmostEqual(first, 10.0)
        self.assertAlmostEqual(second, 10.0 * math.sqrt(8000 / 2000))
        # A level that barely saves anything still gets a band.
        self.assertAlmostEqual(lod_switches(1.0, [1000, 990, 980])[1], 8.0 * 1.5)


if __name__ == "__main__":
    unittest.main()