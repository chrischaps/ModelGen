"""Tire — a game-budget road tyre, built the way an artist would block one in:

    Add > Mesh > Cylinder (24 sides, tri-fan caps), lying along X
    → select both rim edge loops, Ctrl+B bevel (3 segments)   … rounded shoulders
    → select each cap, I inset (flat)                          … the sidewall band
    → I inset again with negative depth                        … the bead step down onto the rim disc
    → cylindrical UV unwrap along the profile, one shared atlas material.

The tread crown stays at exactly ``radius`` — that is the contact radius the
game's physics uses — and the lowest vertex at rest sits on the ground, as the
old drum's did. Everything else (shoulders, sidewall dish, tread, rim disc) is
silhouette plus a painted base-colour / normal-map pair from
:func:`modelgen.textures.make_tire_textures`.

Budget (defaults): ~580 triangles and one 1024×512 texture pair shared by every
tyre in the scene — thirty tyres on screen is well under 20k triangles and a
few MB of texture memory. ``segments`` is the knob if it ever matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import bpy

from modelgen.materials import MaterialSpec, make_textured_material
from modelgen.scene import (
    apply_transforms,
    ensure_object_mode,
    inset_faces,
    select_edges_where,
    select_faces_by_normal,
)
from modelgen.textures import make_tire_textures

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class TireSpec:
    radius: float = 0.3          # tread crown radius = the physics contact radius
    width: float = 0.32055       # across the tread, shoulder to shoulder
    segments: int = 24           # sides around; 32 if the silhouette ever needs it
    shoulder: float = 0.035      # bevel offset of the rim edge loops
    shoulder_segments: int = 3   # 30° steps, so the 30° smooth-by-angle pass keeps them round
    sidewall: float = 0.05       # the sidewall band, shoulder down to the bead
    bead: float = 0.008          # the bead lip's width …
    bead_depth: float = 0.012    # … and how far the rim disc steps in behind it
    tread_repeats: int = 32      # tread blocks around the circumference
    texture_size: tuple[int, int] = (1024, 512)
    material: MaterialSpec = MaterialSpec((0.03, 0.03, 0.032, 1.0), roughness=0.72)
    material_name: str = "Tire"
    texture_dir: str | None = None  # default: <repo>/output/textures

    @property
    def bead_radius(self) -> float:
        """Radius of the bead lip's inner edge — where a rim's barrel meets the tyre."""
        return self.radius - self.shoulder - self.sidewall - self.bead


def build_tire(name: str = "Tire", spec: TireSpec | None = None, *, location=(0.0, 0.0, 0.0)):
    """Build one tyre at ``location`` with its axle along X and return the object
    (a single mesh with one material slot, ``spec.material_name``)."""
    spec = spec or TireSpec()
    half = spec.width / 2.0
    ensure_object_mode()

    # Add > Mesh > Cylinder lying along X. Tri-fan caps so the rim disc keeps a
    # centre vertex to hang a clean polar unwrap on.
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=spec.segments, radius=spec.radius, depth=spec.width, location=(0.0, 0.0, 0.0),
        rotation=(0.0, math.radians(90.0), 0.0), end_fill_type="TRIFAN",
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    apply_transforms(obj)

    # Shoulders: Alt+click both rim loops, Ctrl+B.
    def on_rim(e):
        a, b = (v.co for v in e.verts)
        return (abs(a.x - b.x) < 1e-5 and abs(abs(a.x) - half) < 1e-5  # same rim, not an axial edge
                and all(abs(c.yz.length - spec.radius) < 1e-5 for c in (a, b)))

    n = select_edges_where(obj, on_rim)
    assert n == 2 * spec.segments, n
    bpy.ops.mesh.bevel(offset=spec.shoulder, segments=spec.shoulder_segments, affect="EDGES")

    # Sidewall dish and bead, one cap at a time: I (flat), then I again pushing in.
    for sign in (1.0, -1.0):
        n = select_faces_by_normal(obj, (sign, 0.0, 0.0), min_dot=0.999)
        assert n == spec.segments, n
        inset_faces(spec.sidewall)
        inset_faces(spec.bead, depth=-spec.bead_depth)
    ensure_object_mode()

    _unwrap_profile(obj, spec)
    textures = make_tire_textures(
        spec.texture_dir or REPO_ROOT / "output" / "textures",
        radius=spec.radius, width=spec.width, shoulder=spec.shoulder, sidewall=spec.sidewall,
        bead=spec.bead, repeats=spec.tread_repeats, w=spec.texture_size[0], h=spec.texture_size[1],
        stem=spec.material_name.lower(),
    )
    obj.data.materials.append(make_textured_material(
        spec.material_name, spec.material, textures["base_color"], textures["normal"]))
    obj.location = location
    return obj


def _unwrap_profile(obj, spec: TireSpec) -> None:
    """Cylindrical unwrap in *profile space*: U is the angle around the axle
    (the tread tiles around, seam on the ground contact), V runs along the profile
    from one rim centre over the sidewall, shoulder and tread to the other, which is
    the layout :func:`modelgen.textures.make_tire_textures` paints.

    Written per loop through the mesh data rather than via ``bpy.ops.uv.*``: the
    cylinder-projection operator needs a 3D-view region to project through and
    ``unwrap`` gives no control over orientation or scale, and headless there is
    no view to hand it. The mapping itself is what an artist's "Cylinder
    Projection, align to object" would give, with V then straightened along the
    profile so the atlas bands land on the right faces."""
    mesh = obj.data
    half = spec.width / 2.0
    p_max = half + spec.radius
    # The primitive already carries a default "UVMap" (planar caps, a strip for the
    # side); overwrite it in place rather than adding a second layer, since
    # renderers and the glTF exporter read the *active render* layer.
    uv = mesh.uv_layers[0] if mesh.uv_layers else mesh.uv_layers.new(name="UVMap")
    uv.name = "UVMap"
    uv.active = True
    uv.active_render = True
    two_pi = 2.0 * math.pi
    for poly in mesh.polygons:
        angles = []
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            r = math.hypot(co.y, co.z)
            angles.append(math.atan2(co.y, -co.z) % two_pi if r > 1e-6 else None)
        known = [a for a in angles if a is not None]
        # A face straddling the seam: unwrap it onto the far side of U = 1.
        if known and max(known) - min(known) > math.pi:
            known = [a + two_pi if a < math.pi else a for a in known]
            angles = [None if a is None else (a + two_pi if a < math.pi else a) for a in angles]
        mean = sum(known) / len(known)
        for li, a in zip(poly.loop_indices, angles):
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            r = math.hypot(co.y, co.z)
            # Profile distance from the tread centre: |x| along the tread and
            # shoulder, then radially inward down the sidewall and rim disc
            # (the bead step moves x, so clamp |x| to the rim there).
            p = max(abs(co.x), half) + (spec.radius - r)
            side = 1.0 if co.x >= 0.0 else -1.0
            u = (a if a is not None else mean) / two_pi
            v = 0.5 + side * p / (2.0 * p_max)
            uv.data[li].uv = (u, v)
