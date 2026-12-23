"""Humanoid — a game-ready figure, box-modelled ring by ring.

Where the stick figure asks "can a cube become a person?", this generator asks
what a *shippable* person needs: anatomy in the silhouette, edge loops where
the joints bend, hands with fingers, a face, clothes. It is still an artist's
session:

1. **Torso** — Add > Cylinder (12 sides, open ends), Grid Fill, extrude. One
   ring per landmark (hip, waist, ribs, chest, armpit, shoulder), each scaled
   to the reference.
2. **Limbs** — the arm is extruded out of the torso's side, the leg out of its
   underside, ring after ring: three loops at every elbow and knee.
3. **Hands and head** — blocked separately from cubes (a palm cut into finger
   columns, a head as a sphered cube), joined and stitched on with Bridge Edge
   Loops. Nose and ears are pulled out of the head's own faces.
4. **Landmarks** — proportional-edit grabs pull out what rings cannot say: a
   chin, a brow, a calf, a shoulder blade.
5. **Hair and clothes** — regions of the surface lifted off it (Extrude Along
   Normals), so a hairline, a cuff or a hem is a real step in the silhouette.
6. **Eyes** — a sphere set into each socket, behind lids that are the
   head's own faces.
7. **Paint** — skin, hair, eyes and lips are textured the way a painter would
   describe it (:mod:`modelgen.paint`): blood in the cheeks, strands from the
   crown, a point of light in the eye.
8. Mirror + Subdivision Surface, as ever. One level of subdivision is the game
   mesh (all quads); the cage underneath is the cheap LOD.

Only the +X half is modelled; the figure faces +Y in a T-pose with its palms
down. Every length comes from :class:`HumanoidSpec` through :class:`Frame`, and
:func:`humanoid_joints` publishes the joints for :mod:`modelgen.rigging`.

Project policy: prefer ``bpy.ops`` over raw mesh data (see CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import bpy

from modelgen.materials import MaterialSpec, assign_material_to_selection, make_material_from_spec
from modelgen.paint import BIG, Painter
from modelgen.scene import (
    add_modifier,
    apply_transforms,
    bridge_selected_loops,
    delete_selected_faces,
    ensure_edit_mode,
    ensure_object_mode,
    extrude_along_normals,
    extrude_faces,
    extrude_to,
    fit_selection,
    flatten_boundary_to_mirror,
    forget_selections,
    grab,
    inset_faces,
    join_objects,
    mark_seam,
    open_mirror_seam,
    rank_faces,
    rotate_selection,
    round_selection,
    save_selection,
    scale_selection,
    select_edges_where,
    select_faces_where,
    select_saved,
    select_verts_where,
    selected_faces,
    selected_verts,
    selection_bounds,
    selection_walls,
    selection_walls_by_material,
    shade_smooth,
    shrink_fatten,
    subdivide_edges,
    subdivide_selection,
    to_sphere,
    translate_selection,
)

# --- The brief -----------------------------------------------------------------

Color = tuple[float, float, float, float]


@dataclass(frozen=True)
class Outfit:
    """What the figure wears and the colours it is painted in (linear RGBA).
    Garments are regions of the body mesh lifted off the skin, so each choice
    is a place along a limb where one material hands over to the next."""

    skin: Color = (0.62, 0.36, 0.25, 1.0)
    hair: Color = (0.045, 0.028, 0.02, 1.0)
    iris: Color = (0.10, 0.22, 0.30, 1.0)
    lips: Color | None = None   # None: the skin's own colour, redder
    top: Color = (0.60, 0.16, 0.06, 1.0)
    bottom: Color = (0.06, 0.09, 0.16, 1.0)
    shoes: Color = (0.10, 0.06, 0.04, 1.0)
    sleeves: str = "short"      # "long" | "short" | "none"
    trousers: str = "long"      # "long" | "shorts"
    footwear: str = "boots"     # "boots" | "shoes" | "barefoot"
    hair_style: str = "short"   # "short" | "bald"
    stubble: float = 0.0        # 0 clean-shaven .. 1 a heavy shadow on the jaw

    def validate(self) -> None:
        for name, allowed in (("sleeves", ("long", "short", "none")), ("trousers", ("long", "shorts")),
                              ("footwear", ("boots", "shoes", "barefoot")), ("hair_style", ("short", "bald"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")

    def materials(self) -> dict[str, MaterialSpec]:
        """Slot name -> material, in the order the slots are created."""
        return {
            "Skin": MaterialSpec(self.skin, roughness=0.6),
            "Top": MaterialSpec(self.top, roughness=0.8),
            "Bottom": MaterialSpec(self.bottom, roughness=0.85),
            "Shoes": MaterialSpec(self.shoes, roughness=0.5),
            "Hair": MaterialSpec(self.hair, roughness=0.7),
            "Eye": MaterialSpec((0.86, 0.85, 0.82, 1.0), roughness=0.12),
            "Iris": MaterialSpec(self.iris, roughness=0.12),
            "Lips": MaterialSpec(self.lips or (self.skin[0] * 0.88, self.skin[1] * 0.60, self.skin[2] * 0.64, 1.0),
                                 roughness=0.36),
            # Inside the mouth and behind the lids: skin where no light gets.
            "Inner": MaterialSpec((self.skin[0] * 0.22, self.skin[1] * 0.10, self.skin[2] * 0.09, 1.0), roughness=0.5),
        }


SLOTS = tuple(Outfit().materials())


@dataclass(frozen=True)
class HumanoidSpec:
    """What a character designer decides. Everything is a ratio against a
    reference figure (an average adult, 7.5 heads tall), so ``1.0`` everywhere
    is that figure and a preset only names what differs."""

    height: float = 1.75        # metres, floor to crown
    heads: float = 7.5          # how many heads tall: 7.5 realistic, 6 stylised, 4 chibi
    shoulders: float = 1.0      # breadth across the shoulders
    chest: float = 1.0          # ribcage width and depth
    waist: float = 1.0
    hips: float = 1.0
    arms: float = 1.0           # girth of the arms
    legs: float = 1.0           # girth of the legs
    arm_length: float = 1.0
    leg_length: float = 1.0     # share of the body below the hips
    neck: float = 1.0           # girth
    hands: float = 1.0          # size
    feet: float = 1.0           # size
    head_width: float = 1.0
    jaw: float = 1.0            # width of the lower face
    eyes: float = 1.0           # size
    subdiv_levels: int = 1      # 1 is the game mesh; 0 leaves the cage
    outfit: Outfit = field(default_factory=Outfit)

    def validate(self) -> None:
        for name in ("height", "heads", "shoulders", "chest", "waist", "hips", "arms", "legs", "arm_length",
                     "leg_length", "neck", "hands", "feet", "head_width", "jaw", "eyes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.heads < 3.0:
            raise ValueError("heads must be at least 3")
        if self.subdiv_levels < 0:
            raise ValueError("subdiv_levels must be >= 0")
        self.outfit.validate()


Ring = tuple[float, float, float, float, float]  # along, centre u, centre v, size u, size v


class Frame:
    """Every measurement the build uses, in metres, derived from a spec. The
    reference tables are fractions of the *chin height* ``c`` (the body below
    the head), so a bigger head squeezes the body instead of stretching it."""

    def __init__(self, spec: HumanoidSpec):
        spec.validate()
        s = self.spec = spec
        self.head_h = s.height / s.heads
        c = self.c = s.height - self.head_h

        # Heights. Legs take their share of the body below the hip line first.
        leg = min(0.60 * s.leg_length, 0.72)
        k = leg / 0.60                      # how the leg stations stretch
        t = (1.0 - leg) / 0.40              # how the torso stations squeeze

        def torso_z(frac: float) -> float:  # frac is the reference height / c
            return c * (leg + (frac - 0.60) * t)

        def leg_z(frac: float) -> float:
            return c * frac * k

        self.torso_z, self.leg_z = torso_z, leg_z

        # -- Torso rings: (z, full width, depth, y centre) ---------------------
        # The y centres carry the spine's S: hips back, lumbar forward, the
        # ribcage leaning back again towards the shoulders.
        hip, wst, chs, shl = s.hips, s.waist, s.chest, s.shoulders
        self.torso = [
            (torso_z(0.548), c * 0.214 * hip, c * 0.138 * hip, c * -0.004),   # crotch
            (torso_z(0.600), c * 0.234 * hip, c * 0.164 * hip, c * -0.010),   # hip
            (torso_z(0.660), c * 0.212 * (hip + wst) / 2, c * 0.148 * (hip + wst) / 2, c * -0.002),
            (torso_z(0.715), c * 0.186 * wst, c * 0.132 * wst, c * 0.004),     # waist
            (torso_z(0.770), c * 0.208 * (wst + chs) / 2, c * 0.150 * (wst + chs) / 2, c * 0.004),
            (torso_z(0.830), c * 0.240 * chs, c * 0.170 * chs, 0.0),           # chest
            (torso_z(0.875), c * 0.252 * shl, c * 0.160 * chs, c * -0.006),    # armpit
            (torso_z(0.915), c * 0.262 * shl, c * 0.140 * chs, c * -0.010),    # shoulder joint
            (torso_z(0.952), c * 0.236 * shl, c * 0.108 * chs, c * -0.014),    # top of the shoulder
        ]
        self.waist_z = self.torso[3][0]
        self.armpit_z = self.torso[6][0]
        self.shoulder_z = self.torso[7][0]
        self.shoulder_top_z = self.torso[8][0]
        self.spine_y = self.torso[8][3]

        # -- Arm rings along +X: (x, y, z, depth, height) -----------------------
        a = s.arms
        xs = self.shoulder_x = c * 0.126 * shl          # the shoulder joint
        upper = c * 0.192 * s.arm_length
        fore = c * 0.162 * s.arm_length
        zs = self.shoulder_z
        ya = self.arm_y = self.torso[7][3]
        self.elbow_x = xs + upper
        self.wrist_x = xs + upper + fore
        drop = c * -0.004
        self.arm: list[Ring] = [
            (xs + c * 0.030, ya, zs + c * 0.004, c * 0.098 * a, c * 0.100 * a),            # shoulder cap
            (xs + upper * 0.34, ya, zs, c * 0.086 * a, c * 0.088 * a),                      # deltoid
            (xs + upper * 0.62, ya + c * 0.002, zs + drop, c * 0.074 * a, c * 0.077 * a),   # biceps
            (xs + upper * 0.87, ya, zs + drop, c * 0.061 * a, c * 0.061 * a),
            (xs + upper, ya, zs + drop, c * 0.058 * a, c * 0.056 * a),                      # elbow
            (xs + upper + fore * 0.14, ya, zs + drop, c * 0.063 * a, c * 0.058 * a),
            (xs + upper + fore * 0.38, ya + c * 0.002, zs + drop, c * 0.065 * a, c * 0.059 * a),
            (xs + upper + fore * 0.74, ya, zs + drop, c * 0.049 * a, c * 0.042 * a),
            (xs + upper + fore, ya, zs + drop, c * 0.042 * a, c * 0.030 * a),               # wrist
        ]
        self.arm_z = zs + drop

        # -- Hand: a palm box and four fingers + thumb --------------------------
        h = c * s.hands
        self.palm_x0 = self.wrist_x + h * 0.014
        self.palm_x1 = self.wrist_x + h * 0.070       # the knuckles
        self.palm_width = h * 0.060
        self.palm_thick = h * 0.021
        self.thumb_base = ((self.palm_x0 * 3.0 + self.palm_x1) / 4.0, ya + self.palm_width / 2.0, zs + c * -0.004)
        self.thumb_swing = (-48.0, -18.0)   # degrees about Z (towards the fingers), then X (below the palm)
        # index → pinky, thumb side (+Y) first
        self.finger_lengths = [h * 0.047, h * 0.053, h * 0.049, h * 0.039]
        self.thumb_length = h * 0.044

        # -- Leg rings along -Z: (z, x, y, width, depth) ------------------------
        g = s.legs
        hx = c * 0.060 * hip
        self.hip_x = hx
        self.hip_z = torso_z(0.585)
        self.knee_z = leg_z(0.329)
        self.ankle_z = c * 0.060 * s.feet
        self.leg: list[Ring] = [
            (leg_z(0.500), hx, 0.0, c * 0.118 * g * hip, c * 0.134 * g),
            (leg_z(0.430), hx * 0.97, c * 0.004, c * 0.108 * g, c * 0.118 * g),
            (leg_z(0.365), hx * 0.91, c * 0.004, c * 0.087 * g, c * 0.094 * g),
            (leg_z(0.329), hx * 0.88, c * 0.004, c * 0.077 * g, c * 0.085 * g),   # knee
            (leg_z(0.295), hx * 0.86, 0.0, c * 0.071 * g, c * 0.076 * g),
            (leg_z(0.235), hx * 0.86, c * -0.010, c * 0.081 * g, c * 0.090 * g),  # calf
            (leg_z(0.150), hx * 0.84, c * -0.008, c * 0.057 * g, c * 0.063 * g),
            (self.ankle_z, hx * 0.83, c * -0.004, c * 0.047 * g, c * 0.056 * g),  # ankle
        ]
        # Thighs may come close but never meet: whatever the girth, every ring
        # keeps clear of the mirror plane.
        gap = c * 0.006
        self.leg = [(z, max(x, w / 2.0 + gap), y, w, d) for z, x, y, w, d in self.leg]
        self.knee_x = self.leg[3][1]
        self.ankle_x = self.leg[7][1]
        self.ankle_y = self.leg[7][2]

        # -- Foot ---------------------------------------------------------------
        ft = c * s.feet
        self.foot_width = ft * 0.058
        self.heel_y = self.ankle_y - ft * 0.040
        self.instep_y = self.ankle_y + ft * 0.030
        self.ball_y = self.ankle_y + ft * 0.092
        self.toe_y = self.ankle_y + ft * 0.135
        self.welt_z = ft * 0.014

        # -- Neck and head ------------------------------------------------------
        n = s.neck
        hh = self.head_h
        self.neck_base_z = torso_z(0.972)
        self.neck_r = c * 0.036 * n
        self.head_w = hh * 0.675 * s.head_width
        self.head_d = hh * 0.86
        self.head_y = self.spine_y + c * 0.026  # the skull sits forward of the spine
        self.head_z = c + hh * 0.5              # its centre
        # The neck meets the skull on a slant: under the jaw in front, up at
        # the nape behind.
        self.jaw_tilt = 20.0                    # degrees
        self.neck_top_z = c + hh * 0.13
        self.neck_top_y = self.head_y - self.head_d * 0.04
        # A thick neck is no wider than the jaw it runs up into (else the head
        # sits on it like a ball on a post).
        self.neck_top_r = min(self.neck_r, self.head_w * 0.354 * s.jaw * 0.93)
        self.hands_y = ya
        # The face. Where the head's cuts fall, as fractions of its height (nose
        # base, under the eye, over the eye, over the brow, the hairline) and of
        # its half-width (the side of the nose, the outer rim of the orbit).
        self.face_rows = (0.30, 0.42, 0.55, 0.63, 0.80)
        # (Bigger eyes need a wider orbit: its rim moves out with them.)
        self.face_cols = (0.12, min(0.61 + 0.14 * (s.eyes - 1.0), 0.70))
        half = self.head_w / 2.0
        inner = half * self.face_cols[0] + hh * 0.012
        outer = half * self.face_cols[1] - hh * 0.008
        # Half-width and half-height of the opening between the lids; it has to
        # leave a rim of skin on both sides inside its column.
        self.eye_a = min(hh * 0.066 * s.eyes, (outer - inner) / 2.0)
        self.eye_x = min(max(self.head_w * 0.195 + hh * 0.02 * (s.eyes - 1.0), inner + self.eye_a), outer - self.eye_a)
        self.eye_z = c + hh * 0.47
        self.eye_b = self.eye_a * 0.52
        self.eye_r = self.eye_a * 1.12          # the eyeball behind it
        self.iris_r = self.eye_a * 0.54
        self.mouth_z = c + hh * 0.205
        self.mouth_w = hh * 0.105               # half the mouth's width
        self.lip_h = hh * 0.040                 # half the height of both lips together
        self.cloth = c * 0.0028                 # how far a garment stands off the skin


# --- Small steps -----------------------------------------------------------------


def _slots(obj, f: Frame, name: str) -> None:
    """Give ``obj`` the character's material slots, named ``<name>.<Slot>``."""
    for slot, spec in f.spec.outfit.materials().items():
        obj.data.materials.append(make_material_from_spec(f"{name}.{slot}", spec))


def _paint(obj, slot: str) -> None:
    """Assign the material slot called ``slot`` to the selected faces."""
    assign_material_to_selection(obj, next(m for m in obj.data.materials if m.name.endswith("." + slot)))


def _paint_walls(obj, slot: str) -> None:
    """Paint the walls the last extrusion raised around the selected cap. (A
    new wall takes its material from whichever neighbour Blender finds first,
    so a garment says what it is made of, ring by ring.)"""
    cap = selected_faces(obj)
    walls = selection_walls(obj)
    select_faces_where(obj, lambda face: face.index in walls)
    _paint(obj, slot)
    select_faces_where(obj, lambda face: face.index in cap)


def _loft(obj, axis: str, rings: list[Ring], *, slot: str | None = None, switch: dict | None = None) -> None:
    """Extrude the selected cap through ``rings`` along ``axis``. Each ring is
    (position, centre u, centre v, size u, size v) with (u, v) the other two
    axes in x, y, z order. The stretches are painted ``slot``; ``switch`` maps
    a ring index to the material that takes over from the stretch *up to* it."""
    for i, (along, cu, cv, su, sv) in enumerate(rings):
        if switch and i in switch:
            slot = switch[i]
        u = (cu - su / 2.0, cu + su / 2.0)
        v = (cv - sv / 2.0, cv + sv / 2.0)
        flat = (along, along)
        if axis == "x":
            extrude_to(obj, x=flat, y=u, z=v)
        elif axis == "y":
            extrude_to(obj, x=u, y=flat, z=v)
        else:
            extrude_to(obj, x=u, y=v, z=flat)
        if slot:
            _paint_walls(obj, slot)
    if slot:
        _paint(obj, slot)


def _grid_fill_loop(obj, edge_test) -> None:
    """Select the open loop matching ``edge_test`` and Grid Fill it 4 quads
    wide (across X) by 2 deep. Grid Fill's ``offset`` spins the grid around the
    loop; the right spin is the one whose inner verts line up along X."""
    import bmesh

    for offset in range(6):
        select_edges_where(obj, edge_test)
        before = {v.index for v in bmesh.from_edit_mesh(obj.data).verts}
        bpy.ops.mesh.fill_grid(span=2, offset=offset)
        bm = bmesh.from_edit_mesh(obj.data)
        inner = [v.co.copy() for v in bm.verts if v.index not in before]
        bpy.ops.mesh.select_mode(type="FACE")
        if len(inner) == 3 and max(abs(co.y) for co in inner) < 1e-4:
            return
        delete_selected_faces()
    raise RuntimeError("grid fill never lined up across X")


def _seal_mirror(obj, thickness: float) -> None:
    """After the selection has been raised by ``thickness`` next to the mirror
    plane: snap its verts that drifted off the plane back onto it (only its
    own: an inner thigh is near the plane too, and is not to be welded) and
    delete the walls left standing in the plane."""
    raised = selected_verts(obj)
    if select_verts_where(obj, lambda v: v.index in raised and v.co.x < thickness * 0.5):
        fit_selection(obj, x=(0.0, 0.0))
    open_mirror_seam(obj, axis=None)


def _attach(obj, part, loop_a: str, loop_b: str) -> None:
    """Ctrl+J ``part`` into ``obj`` and bridge the two saved loops."""
    join_objects([obj, part])
    ensure_edit_mode(obj)
    select_saved(obj, loop_a, mode="EDGE")
    select_saved(obj, loop_b, extend=True, mode="EDGE")
    bridge_selected_loops()


# --- Torso ---------------------------------------------------------------------


def _model_torso(f: Frame, name: str):
    """A 12-sided column from crotch to shoulder: Add > Cylinder with open ends,
    Grid Fill both, keep the +X half, then one extrusion per landmark."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.5, depth=1.0, end_fill_type="NOTHING")
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    _slots(obj, f, name)
    ensure_edit_mode(obj)
    for sign in (-1.0, 1.0):
        _grid_fill_loop(obj, lambda e, s=sign: all(v.co.z * s > 0.4 for v in e.verts))
    # Grid Fill guesses its winding; Shift+N while the column is still closed.
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    _paint(obj, "Bottom")
    # Model the +X half only: delete the other.
    select_faces_where(obj, lambda face: face.calc_center_median().x < -1e-6)
    delete_selected_faces()

    def ring_box(ring):
        z, w, d, cy = ring
        return {"x": (0.0, w / 2.0), "y": (cy - d / 2.0, cy + d / 2.0), "z": (z, z)}

    select_verts_where(obj, lambda v: v.co.z > 0.4)      # top first: it lands above
    fit_selection(obj, **ring_box(f.torso[1]))
    select_verts_where(obj, lambda v: v.co.z < -0.4)
    fit_selection(obj, **ring_box(f.torso[0]))
    top = f.torso[1][0]
    select_faces_where(obj, lambda face: face.calc_center_median().z > top - 1e-5)
    for i, ring in enumerate(f.torso[2:], start=2):
        extrude_to(obj, **ring_box(ring))
        _paint_walls(obj, "Top" if i >= 4 else "Bottom")   # the shirt starts at the waist
    _paint(obj, "Top")
    return obj


# --- Arm and hand --------------------------------------------------------------


def _model_arm(obj, f: Frame) -> None:
    """Out of the torso's side: the two outermost faces of each of the two rows
    between armpit and shoulder top make a 2x2 block with an 8-edge rim, which
    is an arm's worth of loop. Flatten it, round it, then loft to the wrist."""
    bands = ((f.armpit_z, f.shoulder_z), (f.shoulder_z, f.shoulder_top_z))
    block: set[int] = set()
    for lo, hi in bands:
        block |= rank_faces(
            obj, key=lambda face: face.calc_center_median().x, count=2,
            where=lambda face, lo=lo, hi=hi: lo < face.calc_center_median().z < hi and abs(face.normal.z) < 0.5,
        )
    select_faces_where(obj, lambda face: face.index in block)
    first, rest = f.arm[0], f.arm[1:]
    extrude_to(obj, x=(first[0], first[0]))
    round_selection(obj)
    fit_selection(obj, y=(first[1] - first[3] / 2, first[1] + first[3] / 2),
                  z=(first[2] - first[4] / 2, first[2] + first[4] / 2))
    sleeves = f.spec.outfit.sleeves
    cloth = "Skin" if sleeves == "none" else "Top"
    _paint_walls(obj, cloth)
    # A short sleeve ends at the biceps ring; a long one runs to the wrist.
    _loft(obj, "x", rest, slot=cloth, switch={2: "Skin"} if sleeves == "short" else None)
    save_selection(obj, "sel.wrist")
    delete_selected_faces()


def _model_hand(f: Frame, name: str, body_name: str):
    """A palm from a cube: cut into four finger columns and two lengths, the
    wrist face removed. Each knuckle face grows a finger of three joints; the
    thumb comes out of the side by the wrist and is swung forward."""
    ensure_object_mode()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    hand = bpy.context.active_object
    hand.name = name
    _slots(hand, f, body_name)
    ensure_edit_mode(hand)
    bpy.ops.mesh.select_all(action="SELECT")
    _paint(hand, "Skin")
    # Edges along Y cut in four (one column per finger), along X in two.
    subdivide_edges(hand, lambda e: abs(e.verts[0].co.y - e.verts[1].co.y) > 0.5, cuts=3)
    subdivide_edges(hand, lambda e: abs(e.verts[0].co.x - e.verts[1].co.x) > 0.5, cuts=1)
    x0, x1 = f.palm_x0, f.palm_x1
    w, th, z, yh = f.palm_width, f.palm_thick, f.arm_z, f.hands_y
    bpy.ops.mesh.select_all(action="SELECT")
    fit_selection(hand, x=(x0, x1), y=(yh - w / 2, yh + w / 2), z=(z - th / 2, z + th / 2))
    # Narrow the heel of the hand towards the wrist.
    select_verts_where(hand, lambda v: v.co.x < x0 + 1e-5)
    fit_selection(hand, y=(yh - w * 0.40, yh + w * 0.40))
    # The wrist face goes: its rim is what the forearm bridges to.
    select_faces_where(hand, lambda face: face.normal.x < -0.9)
    delete_selected_faces()

    # Fingers, thumb side (+Y) first. Each column's knuckle face is lofted out.
    col = w / 4.0
    for i, length in enumerate(f.finger_lengths):
        yc = yh + w / 2.0 - col * (i + 0.5)
        select_faces_where(hand, lambda face, yc=yc: face.normal.x > 0.9
                           and abs(face.calc_center_median().y - yc) < col * 0.4
                           and face.calc_center_median().x < x1 + 1e-5)
        fw, ft = col * 0.86, th * 0.86
        spread = (1.5 - i) * col * 0.10          # fingers fan a little
        rings = [(x1 + length * frac, yc + spread * frac, z, fw * taper, ft * taper)
                 for frac, taper in ((0.06, 1.0), (0.40, 0.96), (0.72, 0.90), (1.0, 0.74))]
        _loft(hand, "x", rings)
        scale_selection((1.0, 0.6, 0.6))         # a rounded tip rather than a flat one

    # Thumb: the +Y side face nearest the wrist, lofted forward, then swung out.
    xm = (x0 + x1) / 2.0
    select_faces_where(hand, lambda face: face.normal.y > 0.5 and face.calc_center_median().x < xm
                       and face.calc_center_median().y > yh + w * 0.3)
    base = f.thumb_base
    tw, tt, tl = col * 0.95, th * 0.92, f.thumb_length
    y0 = base[1]
    rings = [(y0 + tl * frac, base[0], z - th * 0.10 * frac, tw * taper, tt * taper)
             for frac, taper in ((0.12, 1.0), (0.50, 0.94), (0.78, 0.86), (1.0, 0.70))]
    _loft(hand, "y", rings)
    scale_selection((0.6, 1.0, 0.6))
    select_verts_where(hand, lambda v: v.co.y > y0 + 1e-5)
    rotate_selection(math.radians(f.thumb_swing[0]), "Z", base)  # towards the fingers
    rotate_selection(math.radians(f.thumb_swing[1]), "X", base)  # and a little below the palm
    # Saved last: a selection saved earlier is inherited by whatever is extruded
    # from it, and the thumb grows out of two of these verts.
    select_verts_where(hand, lambda v: v.co.x < x0 + 1e-5 and abs(v.co.y - yh) < w * 0.41)
    save_selection(hand, "sel.palm")
    ensure_object_mode()
    return hand


# --- Leg and foot --------------------------------------------------------------


def _model_leg(obj, f: Frame) -> None:
    """Out of the torso's underside. The first ring is rounded and pulled off
    the mirror plane, which is what parts the legs; then down to the ankle,
    a heel block to the floor, and the foot forward out of the heel's front."""
    crotch = f.torso[0][0]
    select_faces_where(obj, lambda face: face.calc_center_median().z < crotch + 1e-5 and face.normal.z < -0.9)
    first, rest = f.leg[0], f.leg[1:]
    extrude_to(obj, z=(first[0], first[0]))
    round_selection(obj)
    fit_selection(obj, x=(first[1] - first[3] / 2, first[1] + first[3] / 2),
                  y=(first[2] - first[4] / 2, first[2] + first[4] / 2))
    _paint_walls(obj, "Bottom")
    o = f.spec.outfit
    switch = {}
    if o.trousers == "shorts":
        switch[2] = "Skin"              # hem above the knee
    if o.footwear == "boots":
        switch[6] = "Shoes"             # boot top at mid calf
    _loft(obj, "z", rest, slot="Bottom", switch=switch)
    shoe = "Skin" if o.footwear == "barefoot" else "Shoes"

    # Heel block: a welt ring just above the floor, then the sole.
    ax, w = f.ankle_x, f.foot_width
    back, front = f.heel_y, f.instep_y
    cy, d = (back + front) / 2.0, front - back
    _loft(obj, "z", [(f.welt_z, ax, cy, w * 0.92, d), (0.0, ax, cy, w * 0.84, d * 0.92)], slot=shoe)

    # Foot: the front of the heel block (2 x 2 faces), lofted forward and
    # flattened towards the toes about the floor.
    front_faces: set[int] = set()
    for lo, hi in ((0.0, f.welt_z), (f.welt_z, f.ankle_z)):
        front_faces |= rank_faces(
            obj, key=lambda face: face.calc_center_median().y, count=2,
            where=lambda face, lo=lo, hi=hi: lo < face.calc_center_median().z < hi
            and face.calc_center_median().x > 0.0 and abs(face.normal.z) < 0.6,
        )
    select_faces_where(obj, lambda face: face.index in front_faces)
    top = f.ankle_z
    for y_at, x0, x1, height in (((front + f.ball_y) / 2.0, -0.50, 0.50, 0.66), (f.ball_y, -0.50, 0.58, 0.46),
                                 (f.toe_y, -0.38, 0.52, 0.36)):
        extrude_to(obj, y=(y_at, y_at), x=(ax + w * x0, ax + w * x1), z=(0.0, top * height))
        _paint_walls(obj, shoe)
    _paint(obj, shoe)
    lo, hi = selection_bounds(obj)
    scale_selection((0.75, 1.0, 0.75), pivot=((lo.x + hi.x) / 2.0, hi.y, 0.0))


# --- Neck and head -------------------------------------------------------------


def _model_neck(obj, f: Frame) -> None:
    """Up from the two inner faces of the shoulder top: a half-ring rounded
    about the mirror line, leaning forward as it rises, its top tilted to meet
    the skull (low under the jaw, high at the nape)."""
    top = f.shoulder_top_z
    inner = rank_faces(obj, key=lambda face: -face.calc_center_median().x, count=2,
                       where=lambda face: face.calc_center_median().z > top - 1e-5 and face.normal.z > 0.9)
    select_faces_where(obj, lambda face: face.index in inner)
    r = f.neck_r
    y0 = f.spine_y + f.c * 0.006
    extrude_to(obj, z=(f.neck_base_z, f.neck_base_z))
    lo, hi = selection_bounds(obj)
    round_selection(obj, center=(0.0, (lo.y + hi.y) / 2.0, f.neck_base_z))
    fit_selection(obj, x=(0.0, r * 1.16), y=(y0 - r * 1.16, y0 + r * 1.16))
    _paint_walls(obj, "Top")            # the collar
    ym = y0 * 0.45 + f.neck_top_y * 0.55
    zm = f.neck_base_z * 0.5 + f.neck_top_z * 0.5
    extrude_to(obj, x=(0.0, r), y=(ym - r, ym + r), z=(zm, zm))
    _paint_walls(obj, "Skin")
    extrude_to(obj, x=(0.0, f.neck_top_r), y=(f.neck_top_y - r, f.neck_top_y + r), z=(f.neck_top_z, f.neck_top_z))
    _paint_walls(obj, "Skin")
    rotate_selection(math.radians(-f.jaw_tilt), "X", (0.0, f.neck_top_y, f.neck_top_z))
    # The open half-ring the head will be bridged to: the cap's rim without the
    # middle vert of its mirror line.
    cap = selected_faces(obj)
    rim = selected_verts(obj)
    on_plane = sorted((i for i, co in rim.items() if co.x < 1e-6), key=lambda i: rim[i].y)
    ring = set(rim) - set(on_plane[1:-1])
    select_verts_where(obj, lambda v: v.index in ring)
    save_selection(obj, "sel.neck")
    select_faces_where(obj, lambda face: face.index in cap)
    delete_selected_faces()


def _cube_level(frac: float) -> float:
    """Where a cut must sit on a unit cube's side (-0.5 .. 0.5) to land at
    ``frac`` of the way across once the cube is pushed onto a sphere."""
    s = 2.0 * frac - 1.0
    return 0.5 * s / math.sqrt(1.0 - s * s)


HEAD_CUTS = (-1.0 / 3.0, -1.0 / 6.0, 0.0, 1.0 / 6.0, 1.0 / 3.0)


def _model_head(f: Frame, name: str, body_name: str):
    """A cube cut 6 x 6 x 6 and pushed onto a sphere: all quads, no pole on the
    crown. Before it is rounded, while every face is still a flat square that
    can be picked by where it is, the head is planned on it:

    * the cuts are slid to where a face needs them (nose base, eye line,
      brow, hairline; on the front, the side of the nose and the rim of the
      orbit), and three loops are added: one down through the middle of the
      eye, two round the jaw at the line of the mouth and the ball of the chin;
    * the scalp is painted as hair;
    * the eye's faces and the mouth's are inset, which leaves each a ring of
      faces of its own: the loops lids and lips are made of.

    Then To Sphere, the skull's proportions, and an underside tilted into a jaw
    plane (chin down, nape up) with a hole for the neck."""
    ensure_object_mode()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    head = bpy.context.active_object
    head.name = name
    _slots(head, f, body_name)
    ensure_edit_mode(head)
    bpy.ops.mesh.select_all(action="SELECT")
    _paint(head, "Skin")
    subdivide_selection(cuts=5)
    select_faces_where(head, lambda face: face.calc_center_median().x < -1e-6)
    delete_selected_faces()

    rows = [_cube_level(t) for t in f.face_rows]
    for old, new in zip(HEAD_CUTS, rows):
        select_verts_where(head, lambda v, old=old: abs(v.co.z - old) < 1e-4)
        fit_selection(head, z=(new, new))
    # Columns are slid on the front only: the crown and the back of the head
    # are rounder for being evenly cut.
    xa, xb = (_cube_level((s + 1.0) / 2.0) for s in f.face_cols)
    for old, new in ((1.0 / 3.0, xb), (1.0 / 6.0, xa)):
        select_verts_where(head, lambda v, old=old: abs(v.co.x - old) < 1e-4 and v.co.y > 0.49)
        fit_selection(head, x=(new, new))
    z30, z42, z55, z63, z80 = rows
    sixth = 1.0 / 6.0

    def spans(edge, axis: int, lo, hi) -> bool:
        """Does the edge run along ``axis`` from the ``lo`` band to the ``hi`` band?"""
        a, b = (v.co for v in edge.verts)
        return (all(abs(a[i] - b[i]) < 1e-4 for i in range(3) if i != axis)
                and lo[0] < min(a[axis], b[axis]) < lo[1] and hi[0] < max(a[axis], b[axis]) < hi[1])

    # Loop cuts (Ctrl+R): every edge of a ring cut once is a new loop.
    subdivide_edges(head, lambda e: spans(e, 0, (0.03, 0.2), (0.3, 0.46)))
    xm = 0.25
    subdivide_edges(head, lambda e: spans(e, 2, (-0.51, -0.49), (z30 - 1e-3, z30 + 1e-3)))
    zm = (z30 - 0.5) / 2.0
    # ... and one below it, which will be the ball of the chin: with it the
    # turn from face to underside takes two edges instead of one, which is the
    # difference between a chin and a corner.
    subdivide_edges(head, lambda e: spans(e, 2, (-0.51, -0.49), (zm - 1e-3, zm + 1e-3)))
    zc = (zm - 0.5) / 2.0

    def at(face):
        return face.calc_center_median()

    # The neck's hole, under the middle.
    select_faces_where(head, lambda face: at(face).z < -0.49 and at(face).x < xm and abs(at(face).y) < sixth)
    delete_selected_faces()

    # The scalp: the crown, the forehead above the hairline (lower at the
    # temples), the back down to the nape, the side stepping down to a sideburn.
    def scalp(face) -> bool:
        m = at(face)
        if m.z > 0.49:
            return True
        if m.y > 0.49:
            return m.z > (z63 if m.x > xb else z80)
        if m.y < -0.49:
            return m.z > z30
        if m.x > 0.49:
            if m.y < -sixth:
                return m.z > z30        # behind the ear
            if m.y < 0.0:
                return m.z > z55        # over the ear
            if m.y < sixth:
                return m.z > z42        # the sideburn
            return m.z > z63            # the temple
        return False

    if f.spec.outfit.hair_style != "bald":
        select_faces_where(head, scalp)
        _paint(head, "Hair")

    # Loops for the lids and the lips.
    select_faces_where(head, lambda face: at(face).y > 0.49 and xa < at(face).x < xb and z42 < at(face).z < z55)
    inset_faces(0.014)
    save_selection(head, "sel.head.eye")
    select_faces_where(head, lambda face: at(face).y > 0.49 and at(face).x < xm and zc < at(face).z < z30)
    inset_faces(0.03, boundary=False)
    save_selection(head, "sel.head.mouth")
    # Faces to come back for, and the rows the jaw is shaped by.
    select_faces_where(head, lambda face: at(face).y > 0.49 and at(face).x < xa and z30 < at(face).z < z55)
    save_selection(head, "sel.head.nose")
    select_faces_where(head, lambda face: at(face).x > 0.49 and -sixth < at(face).y < 0.0 and z30 < at(face).z < z55)
    save_selection(head, "sel.head.ear")
    for label, test in (
        # (behind the ear the two jaw loops belong to the underside: they
        # tilt up to the nape with it, where there is no room to leave them)
        ("bottom", lambda v: v.co.z < -0.49 or (v.co.y < -0.1 and min(abs(v.co.z - zc), abs(v.co.z - zm)) < 1e-4)),
        ("nape", lambda v: abs(v.co.z - z30) < 1e-4 and v.co.y < -0.49),
        ("low", lambda v: abs(v.co.z - z30) < 1e-4),
        ("jaw", lambda v: abs(v.co.z - zm) < 1e-4),
        ("chin", lambda v: abs(v.co.z - zc) < 1e-4 and v.co.y > 0.49 and v.co.x < xa + 1e-4),
        ("neck", lambda v: v.co.z < -0.49 and v.co.x < xm + 1e-4 and abs(v.co.y) < sixth + 1e-4),
    ):
        select_verts_where(head, test)
        save_selection(head, f"sel.head.{label}")

    bpy.ops.mesh.select_all(action="SELECT")
    to_sphere((0.0, 0.0, 0.0))
    w, d, hh, c = f.head_w, f.head_d, f.head_h, f.c
    fit_selection(head, x=(0.0, w / 2.0), y=(f.head_y - d / 2.0, f.head_y + d / 2.0), z=(c, c + hh))

    # The underside: flatter, then tilted about the ear line.
    select_saved(head, "sel.head.bottom")
    pivot = (0.0, f.head_y - d * 0.04, c + hh * 0.17)
    scale_selection((1.0 * f.spec.jaw, 1.08, 0.62), pivot=pivot)
    rotate_selection(math.radians(-f.jaw_tilt), "X", pivot)
    select_saved(head, "sel.head.nape")
    translate_selection((0.0, 0.0, hh * 0.065))     # the hairline at the back, clear of the tilted jaw loops
    # The neck hole: rounded, a little above the neck's own top ring and a
    # little wider, so the neck runs straight up into the jaw angle.
    select_saved(head, "sel.head.neck")
    lo, hi = selection_bounds(head)
    to_sphere((0.0, (lo.y + hi.y) / 2.0, (lo.z + hi.z) / 2.0))
    r = f.neck_r * 1.03
    rise = hh * 0.035
    tilt = math.radians(f.jaw_tilt)
    yc = f.neck_top_y + rise * math.sin(tilt)
    fit_selection(head, x=(0.0, f.neck_top_r * 1.03), y=(yc - r * math.cos(tilt), yc + r * math.cos(tilt)),
                  z=(f.neck_top_z + rise - r * math.sin(tilt), f.neck_top_z + rise + r * math.sin(tilt)))
    ensure_object_mode()
    return head


def _shape_head(obj, f: Frame) -> None:
    """The skull under the face: a jaw that narrows to a chin, cheekbones, a
    brow standing over hollowed orbits, a fuller back of the head."""
    hh, w, d, y, c = f.head_h, f.head_w, f.head_d, f.head_y, f.c
    jaw = f.spec.jaw
    ex, ez = f.eye_x, f.eye_z
    # Jaw: the rows at the nose's base and the mouth narrow with it.
    select_saved(obj, "sel.head.low")
    fit_selection(obj, x=(0.0, w * 0.445 * (0.5 + 0.5 * jaw)))
    select_saved(obj, "sel.head.jaw")
    fit_selection(obj, x=(0.0, w * 0.40 * (0.3 + 0.7 * jaw)))
    # Chin: a little down.
    grab(obj, (0.0, y + d * 0.38, c + hh * 0.05), (0.0, 0.0, -hh * 0.020), hh * 0.17)
    # Its ball: the loop under the mouth drawn down to halfway to the jawline.
    select_saved(obj, "sel.head.chin")
    lo, hi = selection_bounds(obj)
    grab(obj, (0.0, hi.y, hi.z), (0.0, 0.0, c + hh * 0.075 - hi.z), hh * 0.15)
    # Jaw angle: out and down under the ear.
    grab(obj, (w * 0.40, y - d * 0.04, c + hh * 0.14), (w * 0.02 * jaw, 0.0, -hh * 0.025), hh * 0.13)
    # Face plane: press the front flat between brow and mouth.
    grab(obj, (w * 0.20, y + d * 0.47, c + hh * 0.40), (0.0, -d * 0.028, 0.0), hh * 0.30)
    # Cheekbone: out and forward under the eye's outer corner.
    grab(obj, (w * 0.37, y + d * 0.30, c + hh * 0.39), (w * 0.022, d * 0.022, 0.0), hh * 0.13)
    # Orbit in, brow ridge out over it.
    grab(obj, (ex, y + d * 0.42, ez), (0.0, -d * 0.020, 0.0), hh * 0.085)
    grab(obj, (ex * 0.9, y + d * 0.45, c + hh * 0.59), (0.0, d * 0.020, 0.0), hh * 0.09)
    # Cranium: fuller behind and above the ear line.
    grab(obj, (0.0, y - d * 0.48, c + hh * 0.62), (0.0, -d * 0.040, hh * 0.02), hh * 0.42)
    # Temples in a touch, so the skull is widest above the ears.
    grab(obj, (w * 0.5, y + d * 0.18, c + hh * 0.52), (-w * 0.03, 0.0, 0.0), hh * 0.20)
    # The chin's ball: brought forward until it stands just behind the lips.
    select_saved(obj, "sel.head.mouth")
    lips_y = selection_bounds(obj)[1].y
    select_saved(obj, "sel.head.chin")
    lo, hi = selection_bounds(obj)
    grab(obj, (0.0, hi.y, (lo.z + hi.z) / 2.0), (0.0, lips_y - hh * 0.010 - hi.y, 0.0), hh * 0.13)


def _model_face(obj, f: Frame) -> float:
    """The features, each made from the faces set aside for it while the head
    was a cube. Returns how far forward the lids sit, for the eyeball."""
    hh = f.head_h
    ex, ez, a, b = f.eye_x, f.eye_z, f.eye_a, f.eye_b

    # --- Eye: the inset pair of faces becomes the opening between the lids --
    select_saved(obj, "sel.head.eye", mode="FACE")
    lo, hi = selection_bounds(obj)
    lid_y = (lo.y + hi.y) / 2.0
    # Its six verts are set down as an almond: two at each corner, close
    # together so Subdivision Surface keeps the corner tight, one at the peak
    # of the upper lid and one at the dip of the lower. The outline is also
    # turned to face forward: the skull's curve would leave the outer corner
    # far behind the inner one.
    opening = selected_verts(obj)
    upper = sorted(sorted(opening, key=lambda i: -opening[i].z)[:3], key=lambda i: opening[i].x)
    lower = sorted(set(opening) - set(upper), key=lambda i: opening[i].x)
    for index, dx, dy, dz in (
        (upper[0], -1.00, 0.000, -0.08),    # inner corner
        (lower[0], -0.97, -0.001, -0.36),
        (upper[1], -0.10, 0.014, 1.00),     # the upper lid's peak, overhanging
        (lower[1], 0.12, 0.004, -0.82),     # the lower lid's dip
        (upper[2], 0.96, -0.020, 0.34),     # outer corner: a little high, and set back
        (lower[2], 1.00, -0.022, 0.08),
    ):
        select_verts_where(obj, lambda v, index=index: v.index == index)
        fit_selection(obj, x=ex + a * dx, y=lid_y + hh * dy, z=ez + b * dz)
    select_faces_where(obj, lambda face: all(v.index in opening for v in face.verts))
    # Back through the lids' thickness, then a socket wide enough for the eye.
    extrude_faces((0.0, -hh * 0.012, 0.0))
    scale_selection((1.2, 1.0, 1.3))
    _paint_walls(obj, "Skin")
    extrude_faces((0.0, -f.eye_r * 2.0, 0.0))
    scale_selection((1.15, 1.0, 1.15))
    _paint_walls(obj, "Inner")
    _paint(obj, "Inner")

    # --- Mouth: lips are the ring between two insets, across a mouth line --
    mz, mw, lh = f.mouth_z, f.mouth_w, f.lip_h
    select_saved(obj, "sel.head.mouth", mode="FACE")
    # First a narrow ring of skin to hold the outline (without it Subdivision
    # Surface drags the border out towards the big faces of the cheek).
    hold = lh * 0.35
    fit_selection(obj, x=(0.0, mw + hold), z=(mz - lh - hold, mz + lh * 0.95 + hold))
    around = selected_verts(obj)
    inset_faces(hold, boundary=False)
    translate_selection((0.0, hh * 0.003, 0.0))
    lips = selected_verts(obj)
    by_height = sorted(lips, key=lambda i: lips[i].z)           # three rows of three
    select_verts_where(obj, lambda v: v.index in by_height[3:6])
    fit_selection(obj, z=(mz, mz))                              # the line where they meet
    select_verts_where(obj, lambda v: v.index in by_height[6:] and v.co.x < 1e-5)
    translate_selection((0.0, 0.0, -lh * 0.22))                 # the dip of the cupid's bow
    select_faces_where(obj, lambda face: all(v.index in lips for v in face.verts))
    _paint(obj, "Lips")
    inset_faces(lh * 0.5, boundary=False)
    fit_selection(obj, z=(mz - lh * 0.05, mz + lh * 0.05))
    translate_selection((0.0, hh * 0.004, 0.0))                 # fuller towards the line
    extrude_faces((0.0, -hh * 0.022, 0.0))
    _paint_walls(obj, "Inner")
    _paint(obj, "Inner")
    select_verts_where(obj, lambda v: v.index in lips and v.co.x > mw * 0.9)
    scale_selection((1.0, 1.0, 0.08))                           # the corner comes to a point,
    translate_selection((0.0, -hh * 0.005, hh * 0.002))         # tucked back and lifted a little,
    select_verts_where(obj, lambda v: v.index in around and v.co.x > mw * 0.9)
    scale_selection((1.0, 1.0, 0.4))                            # and the skin closes in round it

    # --- Nose: two faces pulled out into root, bridge and tip --------------
    select_saved(obj, "sel.head.nose", mode="FACE")
    t = hh * 0.10
    extrude_faces((0.0, t, 0.0))
    cap = selected_verts(obj)
    by_height = sorted(cap, key=lambda i: cap[i].z)
    # (verts, how far back towards the face, how far up, half-width)
    for part, back, lift, half in ((by_height[4:], 0.94, 0.0, 0.030), (by_height[2:4], 0.50, 0.0, 0.040),
                                   (by_height[:2], 0.0, 0.045, 0.072)):
        select_verts_where(obj, lambda v, part=part: v.index in part)
        translate_selection((0.0, -t * back, hh * lift))
        fit_selection(obj, x=(0.0, hh * half))

    # --- Ear: out of the side, cupped ---------------------------------------
    select_saved(obj, "sel.head.ear", mode="FACE")
    extrude_faces((hh * 0.010, 0.0, 0.0))
    scale_selection((1.0, 0.6, 0.8))
    _paint_walls(obj, "Skin")
    extrude_faces((hh * 0.035, -hh * 0.030, 0.0))
    scale_selection((1.0, 1.25, 1.2))
    _paint_walls(obj, "Skin")
    inset_faces(hh * 0.012)
    translate_selection((-hh * 0.015, hh * 0.004, 0.0))         # the bowl of the ear
    _paint_walls(obj, "Skin")
    _paint(obj, "Skin")
    select_faces_where(obj, lambda face: False)
    return lid_y


def _lift(obj, thickness: float, slot: str, tag: str) -> None:
    """Raise the selected faces off the surface (Extrude Along Normals), paint
    the walls, tidy the mirror plane, and come back with the raised faces
    selected."""
    extrude_along_normals(thickness)
    _paint_walls(obj, slot)
    save_selection(obj, tag)
    _seal_mirror(obj, thickness)
    select_saved(obj, tag, mode="FACE")


def _lock(point, salt: int) -> float:
    """A repeatable 0..1 scatter over the scalp: which faces grow a lock."""
    return (math.sin(point.x * 311.7 + point.y * 183.3 + point.z * 271.9 + salt * 1.7) * 43758.5453) % 1.0


def _plan_locks(obj, f: Frame, share: float) -> list:
    """Look over the raised hair and decide where locks grow: from every face
    along the hairline, and from ``share`` of the rest. Each is (the face's
    centre, which way is out, which way the hair lies, the face's size). Hair
    lies away from the crown and down; a fringe is swept aside as well."""
    import bmesh   # reading only: the plan is made by looking, the locks by operators
    from mathutils import Vector

    crown = Vector((0.0, f.head_y - f.head_d * 0.22, f.c + f.head_h * 1.02))
    down = Vector((0.0, 0.0, -1.0))
    plan = []
    for face in bmesh.from_edit_mesh(obj.data).faces:
        if not face.select or any(v.co.x < 1e-5 for v in face.verts):
            continue    # a lock across the mirror plane would be cut in half
        centre, out = face.calc_center_median(), face.normal.copy()
        rim = any(not other.select for v in face.verts for other in v.link_faces)
        if not rim and _lock(centre, 1) > share:
            continue
        away = centre - crown
        away -= out * away.dot(out)
        fall = down - out * down.dot(out)
        lie = away.normalized() * 0.55 + fall * 0.9
        if centre.y > f.head_y + f.head_d * 0.2:
            lie += Vector((0.35, 0.0, 0.0))
        plan.append((centre.copy(), out, lie.normalized(), math.sqrt(face.calc_area()), rim))
    return plan


def _model_hair(obj, f: Frame) -> None:
    """Short hair. The scalp is raised off the skull as a body of hair, thinned
    to nothing along the hairline (hair grows out of skin; it does not stand
    on it like a cap). Then locks: face by face, pulled out along the way the
    hair lies and tapered to a tip. Along the hairline that is done twice, so
    each lock curls back onto the head and breaks the outline; over the body
    of the hair once, a scatter of layered ends."""
    hh, w, d, y, c = f.head_h, f.head_w, f.head_d, f.head_y, f.c
    hair = next(i for i, m in enumerate(obj.data.materials) if m.name.endswith(".Hair"))
    if not select_faces_where(obj, lambda face: face.material_index == hair):
        return
    body = hh * 0.034
    _lift(obj, body, "Hair", "sel.hair")
    plan = _plan_locks(obj, f, share=0.42)
    select_verts_where(obj, lambda v: v.select and any(not face.select for face in v.link_faces))
    shrink_fatten(-body * 0.65)
    for centre, out, lie, size, rim in plan:
        reach = size * (0.62 if rim else 1.0)
        if not select_faces_where(obj, lambda face: face.material_index == hair
                                  and (face.calc_center_median() - centre).length < size * 0.2
                                  and face.normal.dot(out) > 0.7):
            continue
        extrude_faces(tuple(lie * reach + out * size * (0.20 if rim else 0.10)))
        scale_selection(0.72 if rim else 0.50)
        _paint_walls(obj, "Hair")
        if rim:
            extrude_faces(tuple(lie * reach - out * size * 0.14))
            scale_selection(0.35)
            _paint_walls(obj, "Hair")
    # Volume: at the side of the crown, and out at the back.
    grab(obj, (w * 0.30, y - d * 0.10, c + hh * 1.0), (w * 0.02, 0.0, hh * 0.015), hh * 0.25)
    grab(obj, (0.0, y - d * 0.56, c + hh * 0.62), (0.0, -d * 0.02, 0.0), hh * 0.30)


def _raise(obj, slots: tuple[str, ...], thickness: float) -> None:
    """Lift every face painted one of ``slots`` off the surface by
    ``thickness`` (Extrude Along Normals) — cloth over skin. The rim this leaves
    at the edge of the region is the cuff, the hem, the collar."""
    indices = {i for i, m in enumerate(obj.data.materials) if m.name.split(".")[-1] in slots}
    if not select_faces_where(obj, lambda face: face.material_index in indices):
        return
    extrude_along_normals(thickness)
    # Each rim is made of the cloth it rises to.
    cap = selected_faces(obj)
    for index, walls in selection_walls_by_material(obj).items():
        select_faces_where(obj, lambda face, walls=walls: face.index in walls)
        assign_material_to_selection(obj, obj.data.materials[index])
    select_faces_where(obj, lambda face: face.index in cap)
    _seal_mirror(obj, thickness)


def _model_garments(obj, f: Frame) -> None:
    """Clothes are the body's own faces lifted off it: everything dressed
    rises together, then the shirt once more to hang over the waistband, and
    the shoes once more for a welt."""
    t = f.cloth
    _raise(obj, ("Bottom", "Top", "Shoes"), t)
    _raise(obj, ("Top",), t * 0.9)
    if f.spec.outfit.footwear != "barefoot":
        _raise(obj, ("Shoes",), t * 1.1)


def _shape_body(obj, f: Frame) -> None:
    """Landmarks the rings leave out."""
    c = f.c
    s = f.spec
    hip_y, chest_y = f.torso[1][3], f.torso[5][3]
    # Glutes: back of the hips, out and a little down.
    grab(obj, (f.hip_x * 1.1, hip_y - c * 0.08, f.torso_z(0.590)), (0.0, -c * 0.016 * s.hips, -c * 0.006), c * 0.09)
    # Chest: front of the ribcage.
    grab(obj, (c * 0.060, chest_y + c * 0.085, f.torso_z(0.835)), (0.0, c * 0.012 * s.chest, 0.0), c * 0.08)
    # Shoulder blades.
    grab(obj, (c * 0.065, chest_y - c * 0.08, f.torso_z(0.865)), (0.0, -c * 0.012, 0.0), c * 0.08)
    # Trapezius: the slope from neck to shoulder.
    grab(obj, (c * 0.060, f.spine_y - c * 0.01, f.shoulder_top_z), (0.0, 0.0, c * 0.012), c * 0.06)
    # Deltoid: the cap of the shoulder, up and out over the arm.
    grab(obj, (f.shoulder_x + c * 0.03, f.arm_y, f.shoulder_z + c * 0.05), (0.0, 0.0, c * 0.008 * s.arms), c * 0.06)
    # Calf to the back, kneecap to the front.
    grab(obj, (f.knee_x, -c * 0.05, f.leg_z(0.235)), (0.0, -c * 0.008 * s.legs, 0.0), c * 0.07)
    grab(obj, (f.knee_x, c * 0.045, f.knee_z), (0.0, c * 0.006, 0.0), c * 0.04)


# --- Eyes ------------------------------------------------------------------------


def _feature(f: Frame, name: str, slot: str):
    """Finish a just-added primitive as part of the figure: apply its
    transform, give it the character's slots and paint it ``slot``. Leaves it
    in Edit mode."""
    part = bpy.context.active_object
    apply_transforms(part, location=True)   # so its mesh reads in the figure's own coordinates
    _slots(part, f, name)
    ensure_edit_mode(part)
    bpy.ops.mesh.select_all(action="SELECT")
    _paint(part, slot)
    return part


def _model_eyes(f: Frame, name: str, lid_y: float) -> list:
    """An eyeball in the socket: Add > UV Sphere, its pole turned to look out
    through the lids. The texture draws iris and pupil (round, where a ring of
    faces would be a decagon); the faces under the iris are painted too, so
    the viewport shows where it looks."""
    ensure_object_mode()
    ex, ez, re = f.eye_x, f.eye_z, f.eye_r
    eye_y = lid_y - re * 0.95
    ball_x = ex - f.eye_a * 0.06     # nearer the nose, where the orbit is deepest
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=re, location=(ball_x, eye_y, ez),
                                         rotation=(math.radians(-90.0), 0.0, 0.0))
    eye = _feature(f, name, "Eye")
    select_faces_where(eye, lambda face: face.calc_center_median().y > eye_y
                       and math.hypot(face.calc_center_median().x - ex, face.calc_center_median().z - ez) < f.iris_r)
    _paint(eye, "Iris")
    ensure_object_mode()
    return [eye]


# --- Paint -----------------------------------------------------------------------


def _paint_skin(mat, f: Frame) -> None:
    """Skin is not one colour. Blood shows where it runs near the surface
    (cheeks, nose, ears), bone lightens the forehead, the orbits sit in shadow;
    brows and a lash line are drawn in; pores and an uneven sheen break the
    highlight that makes a flat material look like plastic."""
    o = f.spec.outfit
    hh, c, w, d, y = f.head_h, f.c, f.head_w, f.head_d, f.head_y
    ex, ez, a, b = f.eye_x, f.eye_z, f.eye_a, f.eye_b
    skin = o.skin[:3]
    blood = (min(skin[0] * 1.18, 1.0), skin[1] * 0.70, skin[2] * 0.66)
    shadow = (skin[0] * 0.60, skin[1] * 0.47, skin[2] * 0.45)
    front = y + d * 0.30
    p = Painter(mat)
    p.shade(p.remap(p.noise(26.0, detail=3.0), 0.90, 1.07))                     # mottle, all over
    p.tint(blood, p.spot((w * 0.27, front, c + hh * 0.36), (hh * 0.17, d * 0.6, hh * 0.13)), 0.38)       # cheeks
    p.tint(blood, p.spot((0.0, y + d * 0.5, c + hh * 0.37), (hh * 0.075, d * 0.25, hh * 0.075), mirror=False), 0.35)
    p.tint(blood, p.spot((w * 0.5 + hh * 0.02, y - d * 0.08, c + hh * 0.43), (hh * 0.07, hh * 0.10, hh * 0.14)), 0.45)
    p.shade(1.07, p.spot((0.0, front, c + hh * 0.68), (hh * 0.26, d * 0.6, hh * 0.10), mirror=False))   # forehead
    p.tint(shadow, p.spot((ex, 0.0, ez), (a * 2.0, BIG, b * 3.4), core=0.3), 0.40)                      # orbits
    nostril = p.spot((hh * 0.030, y + d * 0.5, c + hh * 0.318), (hh * 0.017, hh * 0.05, hh * 0.011))
    p.tint((skin[0] * 0.25, skin[1] * 0.13, skin[2] * 0.12), nostril, 0.85)
    if o.stubble > 0.0:
        jaw = p.spot((0.0, y + d * 0.30, c + hh * 0.11), (hh * 0.36, d * 0.5, hh * 0.25), mirror=False, core=0.72)
        bristle = p.remap(p.cells(1500.0), 1.0, 0.35, src=(0.0, 0.5))
        shade = tuple(o.hair[i] * 0.6 + skin[i] * 0.3 for i in range(3))
        p.tint(shade, p.both(jaw, bristle), min(o.stubble, 1.0) * 0.8)
    # Brows: a body over the eye and a thinner tail, broken up into hairs.
    bz = ez + b + hh * 0.052
    hairs = p.noise(900.0, stretch=(0.10, 1.0, 1.0))
    shape = p.either(p.spot((ex - a * 0.15, 0.0, bz), (a * 1.30, BIG, hh * 0.027)),
                     p.spot((ex + a * 1.00, 0.0, bz - hh * 0.006), (a * 0.95, BIG, hh * 0.019)))
    brow = p.step(p.math("MULTIPLY", shape, p.remap(hairs, 0.6, 1.4)), 0.20, 0.42)
    p.tint(o.hair[:3], brow, 0.92)
    # The lash line along the upper lid.
    rim = p.distance((ex, 0.0, ez), (a * 0.86, BIG, b * 0.86))
    upper = p.step(p.axis("z"), ez - b * 0.15, ez + b * 0.25)
    p.tint((0.02, 0.015, 0.015), p.both(p.band(rim, 0.70, 1.30, 0.12), upper), 0.9)
    # Relief and sheen.
    p.bump(p.cells(420.0), 0.05, 0.0006)
    p.bump(p.noise(160.0), 0.04, 0.0008)
    p.roughness(p.remap(p.noise(60.0), 0.50, 0.68))
    p.roughness(0.42, p.spot((0.0, front, c + hh * 0.50), (hh * 0.10, d * 0.6, hh * 0.28), mirror=False))  # T-zone
    p.roughness(0.78, brow)
    p.finish()


def _paint_hair(mat, f: Frame) -> None:
    """Hair is strands: broad locks and fine ones, all running out from the
    crown, lighter where one catches the light, and nowhere glossy."""
    o = f.spec.outfit
    crown = (0.0, f.head_y - f.head_d * 0.10, 0.0)
    p = Painter(mat)
    locks = p.radial(crown, "z", 22.0, along=3.0)
    strands = p.radial(crown, "z", 75.0, along=5.0)
    p.shade(p.remap(locks, 0.60, 1.30))
    p.shade(p.remap(strands, 0.75, 1.25))
    p.tint(tuple(min(ch * 2.2 + 0.01, 1.0) for ch in o.hair[:3]), p.step(strands, 0.62, 0.80), 0.22)
    p.roughness(p.remap(strands, 0.58, 0.82))
    p.bump(locks, 0.55, 0.004)
    p.bump(strands, 0.45, 0.0015)
    p.finish()


def _paint_eye(mat, f: Frame) -> None:
    """An eye: a white that pinks towards its corners and darkens under the
    lid, an iris of fibres with a dark rim and a lighter collar, a pupil, and
    the point of light that makes it look back."""
    o = f.spec.outfit
    ex, ez, a, b, ri = f.eye_x, f.eye_z, f.eye_a, f.eye_b, f.iris_r
    p = Painter(mat)
    p.tint((0.95, 0.94, 0.91))
    r = p.distance((ex, 0.0, ez), (ri, BIG, ri))                 # 1 at the iris's edge
    p.tint((0.80, 0.45, 0.42), p.step(r, 1.5, 3.4), 0.30)
    p.shade(0.68, p.spot((ex, 0.0, ez + b * 1.5), (a * 2.0, BIG, b * 1.3)))
    fibres = p.radial((ex, 0.0, ez), "y", 9.0, along=0.0, mirror=True)
    p.tint(p.colour(o.iris, p.remap(fibres, 0.55, 1.6)), p.remap(r, 1.0, 0.0, src=(0.96, 1.04), smooth=True))
    p.tint(tuple(min(ch * 1.8 + 0.05, 1.0) for ch in o.iris[:3]), p.band(r, 0.46, 0.70, 0.10), 0.35)
    p.shade(0.30, p.band(r, 0.86, 1.02, 0.05))                   # the limbal ring
    p.tint((0.004, 0.004, 0.005), p.remap(r, 1.0, 0.0, src=(0.40, 0.46), smooth=True))
    for side in (1.0, -1.0):                                     # the same window in both eyes
        p.tint((1.0, 1.0, 1.0), p.spot((side * ex + ri * 0.40, 0.0, ez + ri * 0.42), (ri * 0.36, BIG, ri * 0.36),
                                       mirror=False, core=0.55), 1.0)
        p.tint((1.0, 1.0, 1.0), p.spot((side * ex - ri * 0.45, 0.0, ez - ri * 0.45), (ri * 0.20, BIG, ri * 0.20),
                                       mirror=False, core=0.3), 0.5)
    p.roughness(0.12)
    p.finish()


def _paint_lips(mat, f: Frame) -> None:
    """Lips: deeper in colour towards the line between them, creased
    vertically, a little wet."""
    p = Painter(mat)
    line = p.distance((0.0, 0.0, f.mouth_z), (f.mouth_w, BIG, f.lip_h))
    p.shade(0.72, p.remap(line, 1.0, 0.0, src=(0.10, 0.55), smooth=True))
    creases = p.noise(520.0, stretch=(1.0, 1.0, 0.12))
    p.shade(p.remap(creases, 0.90, 1.06))
    p.bump(creases, 0.18, 0.0008)
    p.roughness(0.36)
    p.finish()


def paint_humanoid(obj, f: Frame) -> None:
    """Paint the head's materials (see :mod:`modelgen.paint`). The paint is
    procedural and in object space: it shows as it is in EEVEE or Cycles, and
    :func:`build_game_humanoid` bakes it into the atlas."""
    mats = {m.name.split(".")[-1]: m for m in obj.data.materials}
    _paint_skin(mats["Skin"], f)
    _paint_hair(mats["Hair"], f)
    _paint_eye(mats["Eye"], f)
    _paint_eye(mats["Iris"], f)
    _paint_lips(mats["Lips"], f)


# --- Seams -------------------------------------------------------------------------

FEATURE_SLOTS = ("Eye", "Iris")   # the eyeball: a part of its own


def _along(rings: list[Ring], z: float) -> tuple[float, float]:
    """Centre (x, y) of a limb lofted along Z at height ``z``."""
    rings = sorted(rings)
    if z <= rings[0][0]:
        return rings[0][1], rings[0][2]
    for a, b in zip(rings, rings[1:]):
        if z <= b[0]:
            t = (z - a[0]) / (b[0] - a[0])
            return a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t
    return rings[-1][1], rings[-1][2]


def _mark_seams(obj, f: Frame) -> None:
    """Where the figure is cut to lie flat, the way its clothes would be:

    * round every change of material (a cuff, a hem, the hairline);
    * the centre line down the back, and all round where trousers meet;
    * each arm off at the armhole and open along its underside; the hand off
      at the wrist, split into back and palm;
    * each leg open along the inseam, a boot up the back of the heel, the
      sole off;
    * round the lips and into each eye socket (they are changes of material);
      each eyeball into a front and a back;
    * the head off the neck, up under the jaw where nobody looks, so the face
      can be given more of the texture than the neck gets.

    The face is never cut. Seams are marked on the half cage; Mirror carries
    them across."""
    c = f.c
    slots = [m.name.split(".")[-1] for m in obj.data.materials]

    def region(face) -> str:
        slot = slots[face.material_index]
        return "Feature" if slot in FEATURE_SLOTS else slot

    armhole, wrist = f.arm[0][0], f.wrist_x
    crotch, ankle = f.torso[0][0], f.ankle_z
    leg_rings = [(z, x, y, 0.0, 0.0) for z, x, y, _w, _d in f.leg] + [(0.0, f.ankle_x, f.ankle_y, 0.0, 0.0)]
    lean = math.tan(math.radians(f.jaw_tilt))

    def above_neck(p) -> float:
        """Height above the (tilted) plane of the neck's top ring."""
        return (p.z - f.neck_top_z) + (p.y - f.neck_top_y) * lean - f.head_h * 0.009

    def cut(e) -> bool:
        faces = e.link_faces
        mid = (e.verts[0].co + e.verts[1].co) / 2.0
        if len(faces) == 1:                     # the mirror line
            if region(faces[0]) == "Bottom":
                return True
            back = f.head_y - f.head_d * 0.10 if mid.z > c else -c * 0.03
            return mid.y < back
        if len(faces) != 2:
            return False
        a, b = faces
        ra, rb = region(a), region(b)
        if ra != rb:
            return True
        if ra == "Feature":
            return (a.normal.y > 0.0) != (b.normal.y > 0.0)
        ca, cb = a.calc_center_median(), b.calc_center_median()
        if ra == "Skin" and mid.z > c - f.head_h * 0.5 and math.hypot(mid.x, mid.y - f.neck_top_y) < f.neck_r * 1.25:
            if above_neck(ca) * above_neck(cb) < 0.0:
                return True                         # under the jaw
        if (ca.x - armhole) * (cb.x - armhole) < 0.0 or (ca.x - wrist) * (cb.x - wrist) < 0.0:
            return True                         # round the shoulder, round the wrist
        if min(ca.x, cb.x) > wrist:             # hand: palm against back
            return (a.normal.z < -0.5) != (b.normal.z < -0.5)
        if min(ca.x, cb.x) > armhole:           # arm: along the underside
            return max(ca.z, cb.z) < f.arm_z and (ca.y - f.arm_y) * (cb.y - f.arm_y) < 0.0
        if max(ca.z, cb.z) < crotch:            # leg and foot
            sole_a, sole_b = a.normal.z < -0.7 and ca.z < f.welt_z, b.normal.z < -0.7 and cb.z < f.welt_z
            if sole_a != sole_b:
                return True
            if sole_a:
                return False
            x0, y0 = _along(leg_rings, mid.z)
            if ra == "Shoes" or mid.z < ankle:  # up the back of the heel
                return max(ca.y, cb.y) < y0 and (ca.x - x0) * (cb.x - x0) < 0.0
            return max(ca.x, cb.x) < x0 and (ca.y - y0) * (cb.y - y0) < 0.0   # the inseam
        return False

    ensure_edit_mode(obj)
    bpy.ops.mesh.select_all(action="SELECT")
    mark_seam(clear=True)
    select_edges_where(obj, cut)
    mark_seam()
    bpy.ops.mesh.select_mode(type="FACE")


# --- The figure ------------------------------------------------------------------


def build_humanoid(spec: HumanoidSpec | None = None, name: str = "Humanoid", location=(0.0, 0.0, 0.0)):
    """Box-model the figure described by ``spec`` and return the mesh object:
    a half cage under Mirror and Subdivision Surface modifiers, T-posed, facing
    +Y, feet on the floor at the origin. Its material slots are
    ``<name>.Skin``, ``<name>.Top`` ... (see :data:`SLOTS`)."""
    spec = spec or HumanoidSpec()
    f = Frame(spec)
    ensure_object_mode()
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)

    obj = _model_torso(f, name)
    _model_arm(obj, f)
    _model_leg(obj, f)
    _model_neck(obj, f)
    _attach(obj, _model_hand(f, f"{name}Hand", name), "sel.wrist", "sel.palm")
    _attach(obj, _model_head(f, f"{name}Head", name), "sel.neck", "sel.head.neck")

    _shape_head(obj, f)
    lid_y = _model_face(obj, f)
    open_mirror_seam(obj, axis=None)
    _shape_body(obj, f)
    _model_hair(obj, f)
    _model_garments(obj, f)
    flatten_boundary_to_mirror()
    ensure_object_mode()
    join_objects([obj, *_model_eyes(f, name, lid_y)])
    forget_selections(obj)
    paint_humanoid(obj, f)
    _mark_seams(obj, f)
    ensure_object_mode()

    add_modifier(obj, "MIRROR", use_axis=(True, False, False), use_clip=True, use_mirror_merge=True,
                 merge_threshold=1e-4)
    if spec.subdiv_levels > 0:
        add_modifier(obj, "SUBSURF", levels=spec.subdiv_levels, render_levels=spec.subdiv_levels)
    shade_smooth(obj)
    obj.location = location
    return obj


# --- Joints and rig ----------------------------------------------------------------

# Faces that ride the head bone whole: nothing in a face should smear.
RIGID_HEAD_SLOTS = ("Hair", "Eye", "Iris", "Lips", "Inner")


def humanoid_joints(spec: HumanoidSpec | None = None) -> dict[str, tuple[float, float, float]]:
    """Joint positions for the right (+X) side and the centre line, read off the
    same :class:`Frame` the mesh was built from: everything
    :data:`modelgen.rigging.HUMANOID_FULL_BONES` asks for, fingers and toes
    included."""
    from mathutils import Matrix, Vector

    f = Frame(spec or HumanoidSpec())
    c, hh = f.c, f.head_h
    ya, za = f.arm_y, f.arm_z
    joints = {
        "root": (0.0, 0.0, 0.0),
        "root_tip": (0.0, f.toe_y - f.heel_y, 0.0),
        "hips": (0.0, f.torso[1][3], f.torso_z(0.570)),
        "spine": (0.0, f.torso[3][3] - c * 0.012, f.waist_z),
        "chest": (0.0, f.torso[5][3] - c * 0.016, f.torso_z(0.830)),
        "neck": (0.0, f.spine_y + c * 0.004, f.torso_z(0.958)),
        "head": (0.0, f.neck_top_y, f.neck_top_z + hh * 0.05),
        "head_top": (0.0, f.neck_top_y, c + hh),
        "shoulder.R": (f.shoulder_x * 0.26, ya + c * 0.008, f.shoulder_z + c * 0.012),
        "upper_arm.R": (f.shoulder_x, ya, za),
        "forearm.R": (f.elbow_x, ya, za),
        "hand.R": (f.wrist_x, ya, za),
        "hand_tip.R": (f.palm_x1, ya, za),
        "thigh.R": (f.hip_x, 0.0, f.torso_z(0.556)),
        "shin.R": (f.knee_x, f.leg[3][2], f.knee_z),
        "foot.R": (f.ankle_x, f.ankle_y, f.ankle_z),
        "toe.R": (f.ankle_x, f.ball_y, f.ankle_z * 0.30),
        "toe_tip.R": (f.ankle_x, f.toe_y, f.ankle_z * 0.20),
    }
    # Fingers: the knuckle, the two joints the rings were cut at, the tip.
    col = f.palm_width / 4.0
    for i, (finger, length) in enumerate(zip(("index", "middle", "ring", "pinky"), f.finger_lengths)):
        yc = ya + f.palm_width / 2.0 - col * (i + 0.5)
        spread = (1.5 - i) * col * 0.10
        for label, frac in (("01", 0.0), ("02", 0.40), ("03", 0.72), ("tip", 1.0)):
            joints[f"{finger}.{label}.R"] = (f.palm_x1 + length * frac, yc + spread * frac, za)
    # Thumb: modelled along +Y from its base, then swung; the joints swing with it.
    base = Vector(f.thumb_base)
    swing = (Matrix.Rotation(math.radians(f.thumb_swing[1]), 3, "X")
             @ Matrix.Rotation(math.radians(f.thumb_swing[0]), 3, "Z"))
    for label, frac in (("01", -0.20), ("02", 0.40), ("03", 0.74), ("tip", 1.0)):
        local = Vector((0.0, f.thumb_length * frac, -f.palm_thick * 0.10 * max(frac, 0.0)))
        joints[f"thumb.{label}.R"] = tuple(base + swing @ local)
    return joints


def rig_humanoid_figure(obj, spec: HumanoidSpec | None = None, name: str | None = None):
    """Rig a figure built by :func:`build_humanoid` (still the half cage under
    its modifiers): the full humanoid armature with fingers and toes, automatic
    weights, the face and hair bound whole to the head, no vertex on more than
    four bones. Returns the armature."""
    from modelgen.rigging import (
        HUMANOID_FULL_BONES,
        attach_armature,
        bind_rigidly,
        build_humanoid_armature,
        limit_influences,
        unweighted_vertices,
    )

    arm = build_humanoid_armature(humanoid_joints(spec), name=name or f"{obj.name}Rig", bones=HUMANOID_FULL_BONES)
    attach_armature(obj, arm)
    rigid = {i for i, m in enumerate(obj.data.materials) if m.name.split(".")[-1] in RIGID_HEAD_SLOTS}
    ensure_edit_mode(obj)
    select_faces_where(obj, lambda face: face.material_index in rigid)
    bind_rigidly(obj, "head")
    # Everything from the nose up as well: lids must not slide over the eye.
    f = Frame(spec or HumanoidSpec())
    select_verts_where(obj, lambda v: v.co.z > f.c + f.head_h * f.face_rows[0])
    bind_rigidly(obj, "head")
    ensure_object_mode()
    limit_influences(obj)
    loose = unweighted_vertices(obj)
    if loose:
        raise RuntimeError(f"automatic weights left {len(loose)} vertices of {obj.name} unbound")
    return arm


# What each region is made of, for the bake (see modelgen.bake.SURFACES).
SURFACES = {"Top": "cloth", "Bottom": "denim", "Shoes": "leather"}   # skin, hair, eyes and lips are painted


def build_game_humanoid(spec: HumanoidSpec | None = None, name: str = "Humanoid", *,
                        textures_dir=None, texture_size: int = 1024, lods: int = 3):
    """The whole pipeline: model, rig, unwrap, levels of detail, baked atlas.
    Returns a :class:`modelgen.gameready.GameCharacter`; key clips on its
    ``armature`` and export. ``textures_dir=None`` skips the bake."""
    from modelgen.gameready import make_game_ready

    spec = spec or HumanoidSpec()
    obj = build_humanoid(spec, name)
    arm = rig_humanoid_figure(obj, spec, name=f"{name}Rig")
    f = Frame(spec)
    slots = [m.name.split(".")[-1] for m in obj.data.materials]

    def density(faces) -> float:
        """Texels where the eye goes: the face, then hair and hands."""
        used = {slots[face.material_index] for face in faces}
        if used & set(FEATURE_SLOTS):               # the front of an eye; nobody sees its back
            return 5.0 if sum(face.normal.y for face in faces) > 0.0 else 0.8
        if used == {"Inner"}:
            return 1.0
        centre = sum((face.calc_center_median() for face in faces), faces[0].calc_center_median() * 0.0) / len(faces)
        if centre.z > f.c:
            return 2.2 if "Hair" in used else 3.8
        return 1.5 if abs(centre.x) > f.wrist_x else 1.0

    return make_game_ready(obj, arm, name=name, textures_dir=textures_dir, texture_size=texture_size,
                           lods=lods, surfaces=SURFACES, density=density)


# --- Presets and close-ups ---------------------------------------------------------

PRESETS: dict[str, HumanoidSpec] = {
    # The reference: an average adult in a T-shirt, jeans and boots.
    "default": HumanoidSpec(),
    # A lead: taller, a wide shoulder over a narrow waist, long sleeves.
    "hero": HumanoidSpec(
        height=1.86, heads=7.7, shoulders=1.15, chest=1.14, waist=0.98, hips=0.98, arms=1.2, legs=1.1,
        neck=1.18, jaw=1.08,
        outfit=Outfit(skin=(0.45, 0.24, 0.15, 1.0), hair=(0.012, 0.010, 0.010, 1.0), iris=(0.16, 0.09, 0.04, 1.0),
                      top=(0.05, 0.14, 0.30, 1.0), bottom=(0.035, 0.035, 0.04, 1.0), shoes=(0.02, 0.02, 0.022, 1.0),
                      sleeves="long", stubble=0.5),
    ),
    # Cartoon proportions: a big head on a short body, big hands, feet and eyes.
    "stylized": HumanoidSpec(
        height=1.45, heads=5.0, shoulders=0.96, chest=0.98, arms=1.12, legs=1.14, hands=1.22, feet=1.25,
        neck=0.92, head_width=1.06, jaw=0.96, eyes=1.28,
        outfit=Outfit(skin=(0.78, 0.50, 0.38, 1.0), hair=(0.35, 0.12, 0.03, 1.0), iris=(0.08, 0.26, 0.12, 1.0),
                      top=(0.80, 0.55, 0.06, 1.0), bottom=(0.10, 0.26, 0.20, 1.0), shoes=(0.55, 0.52, 0.48, 1.0),
                      trousers="shorts", footwear="shoes"),
    ),
    # Broad and heavy, short in the leg.
    "stocky": HumanoidSpec(
        height=1.66, heads=6.7, shoulders=1.12, chest=1.22, waist=1.38, hips=1.22, arms=1.32, legs=1.26,
        neck=1.3, leg_length=0.95, jaw=1.12, head_width=1.04,
        outfit=Outfit(skin=(0.72, 0.47, 0.36, 1.0), hair=(0.30, 0.28, 0.26, 1.0), iris=(0.20, 0.24, 0.26, 1.0),
                      top=(0.16, 0.20, 0.10, 1.0), bottom=(0.22, 0.16, 0.10, 1.0), shoes=(0.07, 0.045, 0.03, 1.0),
                      sleeves="long", stubble=0.8),
    ),
    # Tall and light, bare arms.
    "slender": HumanoidSpec(
        height=1.76, heads=7.8, shoulders=0.9, chest=0.9, waist=0.88, hips=1.0, arms=0.84, legs=0.9,
        neck=0.84, jaw=0.86, eyes=1.08,
        outfit=Outfit(skin=(0.30, 0.17, 0.11, 1.0), hair=(0.008, 0.007, 0.008, 1.0), iris=(0.10, 0.06, 0.03, 1.0),
                      top=(0.75, 0.74, 0.70, 1.0), bottom=(0.30, 0.07, 0.10, 1.0), shoes=(0.80, 0.78, 0.74, 1.0),
                      sleeves="none", footwear="shoes"),
    ),
}


def humanoid_preset(name: str = "default") -> HumanoidSpec:
    if name not in PRESETS:
        raise KeyError(f"unknown humanoid preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


def humanoid_details(spec: HumanoidSpec | None = None) -> dict:
    """Close-up boxes for a model sheet: ``{name: (view, Bounds)}`` around the
    head, the right hand and the right foot."""
    from mathutils import Vector

    from modelgen.preview import Bounds

    f = Frame(spec or HumanoidSpec())
    hh, c = f.head_h, f.c
    head = Bounds(Vector((-f.head_w * 0.6, f.head_y - f.head_d * 0.6, c - hh * 0.25)),
                  Vector((f.head_w * 0.6, f.head_y + f.head_d * 0.6, c + hh * 1.05)))
    reach = max(f.finger_lengths)
    hand = Bounds(Vector((f.wrist_x - reach * 0.6, f.hands_y - f.palm_width * 1.3, f.arm_z - f.palm_width)),
                  Vector((f.palm_x1 + reach * 1.1, f.hands_y + f.palm_width * 1.5, f.arm_z + f.palm_width)))
    foot = Bounds(Vector((f.ankle_x - f.foot_width, f.heel_y - f.foot_width * 0.3, 0.0)),
                  Vector((f.ankle_x + f.foot_width, f.toe_y + f.foot_width * 0.3, f.ankle_z * 2.4)))
    return {
        "head_front": ("front", head),
        "head_side": ("right", head),
        "head_three_quarter": ("three_quarter_right", head),
        "hand_top": ("top", hand),
        "hand_front": ("front", hand),
        "foot_side": ("right", foot),
    }
