"""Rim — a game-budget cast-alloy five-spoke wheel, built the way an artist
would block one in:

    Add > Mesh > Cylinder (30 sides, n-gon caps), lying along X      … the barrel
    → select both caps, I inset (flat)                                … the rim lip
    → I inset again with negative depth                               … the dish wall, down to the spoke floor
    → I inset out to the hub radius                                   … the spoke ring + a hub disc
    → I inset the hub with positive depth                             … the hub boss, then Alt+P poke it
    → select the spoke faces of the ring, I inset with depth          … chamfered spokes standing proud
    → select the window faces between them, X delete                  … open windows onto the tyre's disc
    → profile UV unwrap, one shared painted atlas.

Everything a silhouette needs is geometry — lip, dish, chamfered spokes, hub
boss, open windows — and everything else is paint: the lug nuts, the centre
cap, the machined lip groove, brushed finish, and the white marker spoke, from
:func:`modelgen.textures.make_rim_textures` on a profile-space atlas that
:func:`modelgen.uv.unwrap_profile` lays the mesh onto by construction.

The rim sits inside :class:`~modelgen.generators.tire.TireSpec`'s bead: its
barrel radius is the tyre's bead radius less a hair, its lip stands 12 mm proud
of the bead lip, and the windows open onto the tyre's painted rim disc 6 mm
behind, which reads as the brake drum. The spoke face stays within ±0.19 m so the
trike's fork rods clear it.

Budget (defaults): ~640 triangles and one 1024×512 base-colour + normal pair
shared by every rim in the scene. ``segments`` is the knob if it ever matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import bpy

from modelgen.materials import MaterialSpec, assign_material_to_selection, make_textured_material
from modelgen.scene import (
    apply_transforms,
    delete_selected_faces,
    ensure_object_mode,
    inset_faces,
    poke_selected_faces,
    select_faces_where,
)
from modelgen.textures import make_rim_textures
from modelgen.uv import unwrap_profile

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

ALLOY = MaterialSpec((0.62, 0.63, 0.65, 1.0), roughness=0.38, metallic=0.85, double_sided=False)
MARKER = MaterialSpec((0.96, 0.96, 0.94, 1.0), roughness=0.45, metallic=0.4, double_sided=False)


@dataclass(frozen=True)
class RimSpec:
    radius: float = 0.204        # barrel radius: the tyre's bead radius (0.207) less a hair
    half_width: float = 0.172    # the lip plane; 12 mm proud of the tyre's bead lip at 0.160
    segments: int = 30           # sides around; spoke_count * (spoke + window segments)
    spoke_count: int = 5
    spoke_segments: int = 2      # 24° spokes (the other 4 of each 6 are a 48° window)
    lip: float = 0.014           # the flat ring at the lip plane
    wall: float = 0.004          # how far the dish wall leans in on its way down …
    dish: float = 0.018          # … to the spoke floor, this far behind the lip plane
    hub_radius: float = 0.075
    boss: float = 0.028          # the hub stands this far above the spoke floor
    boss_taper: float = 0.002
    spoke_height: float = 0.010  # spokes stand this far above the floor …
    spoke_chamfer: float = 0.004 # … behind a chamfer this wide
    texture_size: tuple[int, int] = (1024, 512)
    barrel_weight: float = 0.2   # the hidden barrel's share of texture rows
    material: MaterialSpec = ALLOY
    marker: MaterialSpec = MARKER
    material_name: str = "Rim"
    marker_name: str = "RimMarker"
    texture_dir: str | None = None  # default: <repo>/output/textures

    # Derived heights along the axle, out from the midplane.
    @property
    def floor_x(self) -> float:
        return self.half_width - self.dish

    @property
    def top_x(self) -> float:
        return self.floor_x + self.spoke_height

    @property
    def boss_x(self) -> float:
        return self.floor_x + self.boss

    @property
    def dish_radius(self) -> float:
        """Radius of the spoke floor's outer edge, at the foot of the dish wall."""
        return self.radius - self.lip - self.wall

    @property
    def spoke_half_angle(self) -> float:
        return math.pi * self.spoke_segments / self.segments

    def profile(self) -> list[tuple[float, float]]:
        """The cross-section as ``(|x|, r)`` points from the barrel's midplane out
        to the hub centre — the polyline both the unwrap and the painter follow."""
        s = self
        return [
            (0.0, s.radius),                                     # barrel …
            (s.half_width, s.radius),                            # … to the lip's outer edge
            (s.half_width, s.radius - s.lip),                    # lip
            (s.floor_x, s.dish_radius),                          # dish wall
            (s.top_x, s.dish_radius - s.spoke_chamfer),          # spoke outer chamfer
            (s.top_x, s.hub_radius + s.spoke_chamfer),           # spoke top
            (s.floor_x, s.hub_radius),                           # spoke inner chamfer
            (s.boss_x, s.hub_radius - s.boss_taper),             # hub boss wall
            (s.boss_x, 0.0),                                     # hub face
        ]

    def profile_weights(self) -> list[float]:
        """Texture rows per metre of each profile segment, relative: the barrel is
        hidden inside the tyre, so it gets a fifth of its share."""
        return [self.barrel_weight] + [1.0] * 7


def build_rim(name: str = "Rim", spec: RimSpec | None = None, *, location=(0.0, 0.0, 0.0)):
    """Build one rim at ``location`` with its axle along X and return the object
    (one mesh, two material slots: ``spec.material_name`` and, on spoke 0 which
    points up at rest, ``spec.marker_name``)."""
    spec = spec or RimSpec()
    if spec.segments % spec.spoke_count:
        raise ValueError("segments must be a multiple of spoke_count")
    ensure_object_mode()

    # Add > Mesh > Cylinder lying along X, n-gon caps for the inset chain to work on.
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=spec.segments, radius=spec.radius, depth=2.0 * spec.half_width,
        location=(0.0, 0.0, 0.0), rotation=(0.0, math.radians(90.0), 0.0), end_fill_type="NGON",
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    apply_transforms(obj)
    # Spin the barrel so a vertex sits on spoke 0's edge at +Z: the primitive's
    # starting vertex angle depends on the side count (a vertex on top for 24
    # sides, a face for 30), so measure it rather than assume.
    want = spec.spoke_half_angle
    nearest = min((math.atan2(v.co.y, v.co.z) for v in obj.data.vertices), key=lambda a: abs(a - want))
    if abs(nearest - want) > 1e-6:
        obj.rotation_euler = (nearest - want, 0.0, 0.0)  # rotating +a about X moves a point's angle from +Z by -a
        apply_transforms(obj)

    # Both caps: lip, then the dish wall down to the spoke floor, then the spoke
    # ring out to the hub, then the boss up — each inset leaves the inner region
    # selected for the next.
    n = select_faces_where(obj, lambda f: abs(f.normal.x) > 0.999)
    assert n == 2, n
    inset_faces(spec.lip)
    inset_faces(spec.wall, depth=-spec.dish)
    inset_faces(spec.dish_radius - spec.hub_radius)
    inset_faces(spec.boss_taper, depth=spec.boss)
    poke_selected_faces()

    # The spoke ring: which of its faces are spokes, which are windows.
    def on_ring(f):
        c = f.calc_center_median()
        r = math.hypot(c.y, c.z)
        return (abs(abs(f.normal.x) - 1.0) < 1e-3 and abs(abs(c.x) - spec.floor_x) < 1e-5
                and spec.hub_radius < r < spec.dish_radius)

    def in_spoke(f, which=None):
        c = f.calc_center_median()
        phi = math.atan2(c.y, c.z)  # from +Z toward +Y; spoke 0 is at +Z
        step = 2.0 * math.pi / spec.spoke_count
        k = round(phi / step) % spec.spoke_count
        centred = abs((phi - k * step + math.pi) % (2.0 * math.pi) - math.pi) < spec.spoke_half_angle - 1e-6
        return centred and (which is None or k == which)

    n = select_faces_where(obj, lambda f: on_ring(f) and in_spoke(f))
    assert n == 2 * spec.spoke_count * spec.spoke_segments, n
    inset_faces(spec.spoke_chamfer, depth=spec.spoke_height)
    n = select_faces_where(obj, lambda f: on_ring(f) and not in_spoke(f))
    assert n == 2 * (spec.segments - spec.spoke_count * spec.spoke_segments), n
    delete_selected_faces()

    # Materials: the alloy everywhere, the marker on every face of spoke 0.
    textures = make_rim_textures(
        spec.texture_dir or REPO_ROOT / "output" / "textures", profile=spec.profile(),
        weights=spec.profile_weights(), spoke_count=spec.spoke_count, spoke_half_angle=spec.spoke_half_angle,
        hub_radius=spec.hub_radius, w=spec.texture_size[0], h=spec.texture_size[1],
        stem=spec.material_name.lower(),
    )
    alloy = make_textured_material(spec.material_name, spec.material, textures["base_color"], textures["normal"])
    marker = make_textured_material(spec.marker_name, spec.marker, textures["base_color"], textures["normal"])
    obj.data.materials.append(alloy)

    def on_spoke0(f):
        c = f.calc_center_median()
        r = math.hypot(c.y, c.z)
        return (spec.hub_radius - 1e-4 < r < spec.dish_radius + 1e-4 and abs(c.x) > spec.floor_x - 1e-4
                and in_spoke(f, 0))

    n = select_faces_where(obj, on_spoke0)
    assert n > 0
    assign_material_to_selection(obj, marker)
    ensure_object_mode()

    unwrap_profile(obj, spec.profile(), weights=spec.profile_weights())
    obj.location = location
    return obj
