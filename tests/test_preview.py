import tempfile
import unittest
from pathlib import Path

import bpy
from mathutils import Vector

from modelgen.animations.walk_cycle import build_walk_cycle
from modelgen.generators.stick_figure import (
    build_stick_figure,
    stick_figure_joints,
    stick_figure_proportions,
)
from modelgen.preview import (
    VIEWS,
    character_bounds,
    frame_view,
    head_bounds,
    render_view,
    rest_state,
    restore_state,
    set_pose,
    setup_studio,
)
from modelgen.rigging import rig_humanoid
from modelgen.scene import reset_scene
from modelgen.sheet import load_rgba


class PreviewTests(unittest.TestCase):
    def setUp(self):
        reset_scene()
        self.obj = build_stick_figure()
        self.arm = rig_humanoid(self.obj, stick_figure_joints(stick_figure_proportions()))

    def test_bounds_cover_figure(self):
        b = character_bounds(self.arm)
        self.assertAlmostEqual(b.lo.z, 0.0, delta=0.05)
        self.assertAlmostEqual(b.height, 1.8, delta=0.1)

    def test_cameras_look_at_centre(self):
        b = character_bounds(self.arm)
        for view in VIEWS:
            cam = frame_view(self.arm, view, bounds=b)
            self.assertEqual(cam.data.type, "ORTHO")
            forward = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
            to_centre = (b.center - cam.location).normalized()
            self.assertGreater(forward.dot(to_centre), 0.99, view)

    def test_portrait_is_tighter_than_front(self):
        front = frame_view(self.arm, "front")
        portrait = frame_view(self.arm, "portrait")
        self.assertLess(portrait.data.ortho_scale, front.data.ortho_scale / 2)
        hb = head_bounds(self.arm)
        self.assertGreater(hb.lo.z, 1.3)

    def test_render_writes_png_with_content(self):
        setup_studio(engine="WORKBENCH")
        cam = frame_view(self.arm, "front")
        with tempfile.TemporaryDirectory() as d:
            path = render_view(cam, Path(d) / "front.png", resolution=(64, 64))
            self.assertTrue(path.exists())
            arr = load_rgba(path)
        self.assertEqual(arr.shape, (64, 64, 4))
        alpha = arr[..., 3]
        self.assertGreater(alpha.mean(), 0.05, "figure should cover some pixels")
        self.assertLess(alpha.mean(), 0.9, "background should be transparent")
        self.assertGreater(alpha[:, 32].mean(), alpha[:, 2].mean(), "figure is centred")

    def test_set_pose_changes_bounds_and_restores(self):
        build_walk_cycle(self.arm)
        saved = rest_state(self.arm)
        rest = character_bounds(self.arm)
        set_pose(self.arm, "WalkCycle", 8)
        posed = character_bounds(self.arm)
        self.assertGreater(posed.size.y, rest.size.y + 0.05, "mid-stride legs spread in Y")
        restore_state(self.arm, saved)
        self.assertIsNotNone(self.arm.animation_data.action)

    def test_front_camera_faces_the_character(self):
        # Rigs face +Y (root bone points +Y), so the front camera must sit on +Y.
        root = self.arm.data.bones["root"]
        self.assertGreater(root.tail_local.y, root.head_local.y)
        cam = frame_view(self.arm, "front")
        self.assertGreater(cam.location.y, 0)
