"""Paint — texture painting, written down.

A painter working on a face does not think in pixels. They think in *places*
(the cheek, the tip of the nose, the line of the upper lid) and in *marks*
(a soft warm spot, a band of dark, strands running out from the crown). A
:class:`Painter` keeps that vocabulary and builds it as a shader graph in
object space, so the paint has no seams, costs nothing to re-do when the
proportions change, and bakes into the atlas with everything else
(:mod:`modelgen.bake`).

    p = Painter(skin)
    cheek = p.spot((0.05, 0.0, 1.60), (0.04, BIG, 0.03))   # mirrored across X
    p.tint((0.8, 0.3, 0.25), cheek, 0.35)                  # blood under the skin
    p.bump(p.cells(380.0), 0.06)                           # pores
    p.finish()

Places are ellipsoids: a centre and three radii, in metres, in the object's own
space. A radius of :data:`BIG` takes that axis out of the question ("anywhere
front to back"). Marks are sockets holding 0..1.

Node graphs have no operators (the Shader Editor is all mouse), so this module
is the one place that wires them by hand.
"""

from __future__ import annotations

import bpy

from modelgen.materials import _principled

BIG = 1.0e4   # a radius so large the axis stops mattering

Socket = bpy.types.NodeSocket


class Painter:
    """Paints one Principled material. Colour, roughness and relief are built
    up mark by mark; :meth:`finish` wires them in."""

    def __init__(self, mat: bpy.types.Material):
        self.mat = mat
        self.nodes, self.links = mat.node_tree.nodes, mat.node_tree.links
        self.bsdf = _principled(mat)
        # A clean canvas: keep the shader and its output, drop earlier paint.
        for node in list(self.nodes):
            if node != self.bsdf and node.type != "OUTPUT_MATERIAL":
                self.nodes.remove(node)
        self.base = tuple(self.bsdf.inputs["Base Color"].default_value)
        self._color: Socket | None = None
        self._rough: Socket | None = None
        self._normal: Socket | None = None
        self._metal: Socket | None = None
        self._bevels: dict[float, Socket] = {}
        self._position: dict[bool, Socket] = {}
        self._count = 0

    # --- plumbing ------------------------------------------------------------

    def _new(self, kind: str, **props):
        node = self.nodes.new(kind)
        for key, value in props.items():
            setattr(node, key, value)
        node.location = (self.bsdf.location.x - 2200 + (self._count % 12) * 170, 900 - (self._count // 12) * 220)
        self._count += 1
        return node

    def _set(self, socket, value) -> None:
        if isinstance(value, Socket):
            self.links.new(value, socket)
        elif value is not None:
            socket.default_value = value

    def position(self, mirror: bool = True) -> Socket:
        """Where on the object a point is. Mirrored, the left side reads as the
        right: one mark paints both cheeks."""
        if mirror not in self._position:
            coords = self._new("ShaderNodeTexCoord").outputs["Object"]
            if mirror:
                split = self._new("ShaderNodeSeparateXYZ")
                self.links.new(coords, split.inputs[0])
                join = self._new("ShaderNodeCombineXYZ")
                self.links.new(self.math("ABSOLUTE", split.outputs[0]), join.inputs[0])
                self.links.new(split.outputs[1], join.inputs[1])
                self.links.new(split.outputs[2], join.inputs[2])
                coords = join.outputs[0]
            self._position[mirror] = coords
        return self._position[mirror]

    def along(self, name: str = "station") -> Socket:
        """A place on the *part* rather than in space: ``station`` runs 0..1 along
        it and ``around`` 0..1 about it (:mod:`modelgen.form` writes both). A knit
        rib drawn with these follows a sleeve round its elbow."""
        split = self._new("ShaderNodeSeparateXYZ")
        self.links.new(self._new("ShaderNodeAttribute", attribute_name="place").outputs["Vector"], split.inputs[0])
        return split.outputs[{"around": 0, "station": 1}[name]]

    def wave(self, value, times: float, *, phase: float = 0.0) -> Socket:
        """0..1..0, ``times`` over as ``value`` runs 0..1: a rib, a row of stitches."""
        turns = self.math("ADD", self.math("MULTIPLY", value, times * 6.2831853), phase * 6.2831853)
        return self.math("ADD", self.math("MULTIPLY", self.math("COSINE", turns), -0.5), 0.5)

    def zigzag(self, value, times: float) -> Socket:
        """0..1..0 in straight lines, ``times`` over: a chevron when added to another place."""
        return self.math("PINGPONG", self.math("MULTIPLY", value, 2.0 * times), 1.0)

    def axis(self, name: str, mirror: bool = True) -> Socket:
        """One coordinate of :meth:`position`: ``"x"``, ``"y"`` or ``"z"``."""
        split = self._new("ShaderNodeSeparateXYZ")
        self.links.new(self.position(mirror), split.inputs[0])
        return split.outputs["xyz".index(name.lower())]

    def math(self, operation: str, a, b=None, *, clamp: bool = False) -> Socket:
        node = self._new("ShaderNodeMath", operation=operation, use_clamp=clamp)
        self._set(node.inputs[0], a)
        self._set(node.inputs[1], b)
        return node.outputs[0]

    def remap(self, value, lo: float, hi: float, *, src=(0.0, 1.0), smooth: bool = False) -> Socket:
        """``value`` from ``src`` onto ``lo..hi`` (clamped)."""
        node = self._new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        self._set(node.inputs["Value"], value)
        node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = src
        node.inputs["To Min"].default_value, node.inputs["To Max"].default_value = lo, hi
        return node.outputs["Result"]

    def step(self, value, lo: float, hi: float) -> Socket:
        """0 below ``lo``, 1 above ``hi``, a soft edge between."""
        return self.remap(value, 0.0, 1.0, src=(lo, hi), smooth=True)

    def band(self, value, lo: float, hi: float, soft: float) -> Socket:
        """1 where ``value`` lies between ``lo`` and ``hi``, soft at both ends."""
        return self.math("MULTIPLY", self.step(value, lo - soft, lo + soft),
                         self.remap(value, 1.0, 0.0, src=(hi - soft, hi + soft), smooth=True))

    def both(self, a, b) -> Socket:
        return self.math("MULTIPLY", a, b, clamp=True)

    def either(self, a, b) -> Socket:
        return self.math("MAXIMUM", a, b)

    # --- places ----------------------------------------------------------------

    def distance(self, center, radii, *, mirror: bool = True) -> Socket:
        """How far a point is from ``center``, measured in ``radii``: 0 at the
        centre, 1 on the ellipsoid's surface."""
        offset = self._new("ShaderNodeVectorMath", operation="SUBTRACT")
        self.links.new(self.position(mirror), offset.inputs[0])
        offset.inputs[1].default_value = center
        scaled = self._new("ShaderNodeVectorMath", operation="MULTIPLY")
        self.links.new(offset.outputs[0], scaled.inputs[0])
        scaled.inputs[1].default_value = tuple(1.0 / r for r in radii)
        length = self._new("ShaderNodeVectorMath", operation="LENGTH")
        self.links.new(scaled.outputs[0], length.inputs[0])
        return length.outputs["Value"]

    def spot(self, center, radii, *, mirror: bool = True, core: float = 0.0) -> Socket:
        """A soft spot: 1 within ``core`` of the centre, fading to 0 at the
        ellipsoid's surface. An airbrush dab."""
        return self.remap(self.distance(center, radii, mirror=mirror), 1.0, 0.0, src=(core, 1.0), smooth=True)

    def marks(self, rows) -> Socket:
        """Short lines on the surface, each (one end, other end, thickness, strength): freckles, whose ends are in
        one place, and creases (:mod:`modelgen.complexion`). Nothing is mirrored."""
        total: Socket | None = None
        for *ends, r, much in rows:
            a, b = ends[:3], ends[3:]
            along = [q - p for p, q in zip(a, b)]
            long = sum(c * c for c in along)
            from_a = self._vector("SUBTRACT", self.position(False), a)
            if long > 1e-12:
                t = self.math("MULTIPLY", self._vector("DOT_PRODUCT", from_a, along, out="Value"), 1.0 / long, clamp=True)
                step = self._new("ShaderNodeVectorMath", operation="SCALE")
                step.inputs[0].default_value = along
                self.links.new(t, step.inputs["Scale"])
                from_a = self._vector("SUBTRACT", from_a, step.outputs[0])
            spot = self.remap(self._vector("LENGTH", from_a, out="Value"), much, 0.0, src=(0.5 * r, 1.45 * r), smooth=True)
            total = spot if total is None else self.either(total, spot)
        return total

    def _vector(self, operation: str, a, b=None, *, out: str = "Vector") -> Socket:
        node = self._new("ShaderNodeVectorMath", operation=operation)
        self._set(node.inputs[0], a)
        self._set(node.inputs[1], b)
        return node.outputs[out]

    # --- textures --------------------------------------------------------------

    def noise(self, scale: float, *, stretch=(1.0, 1.0, 1.0), detail: float = 2.0, vector=None) -> Socket:
        """Cloudy 0..1 variation, ``scale`` features to the metre; ``stretch``
        below 1 on an axis draws it out along that axis."""
        mapping = self._new("ShaderNodeMapping")
        self.links.new(vector if vector is not None else self.position(False), mapping.inputs["Vector"])
        mapping.inputs["Scale"].default_value = tuple(scale * s for s in stretch)
        node = self._new("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value = 1.0
        node.inputs["Detail"].default_value = detail
        self.links.new(mapping.outputs[0], node.inputs["Vector"])
        return node.outputs[0]

    def cells(self, scale: float) -> Socket:
        """A cellular pattern (distance to the nearest of scattered points):
        pores, stubble, pebbled leather."""
        node = self._new("ShaderNodeTexVoronoi")
        node.inputs["Scale"].default_value = scale
        self.links.new(self.position(False), node.inputs["Vector"])
        return node.outputs["Distance"]

    def radial(self, center, axis: str, density: float, *, along: float = 2.0, mirror: bool = False) -> Socket:
        """Fibres running out from the line through ``center`` along ``axis``:
        hair from a crown (axis Z), the fibres of an iris (axis Y). The noise is
        read on a circle around the line, so every fibre keeps its direction and
        they all meet at the centre, the way a whorl does."""
        k = "xyz".index(axis.lower())
        offset = self._new("ShaderNodeVectorMath", operation="SUBTRACT")
        self.links.new(self.position(mirror), offset.inputs[0])
        offset.inputs[1].default_value = center
        flat = self._new("ShaderNodeVectorMath", operation="MULTIPLY")
        self.links.new(offset.outputs[0], flat.inputs[0])
        flat.inputs[1].default_value = tuple(0.0 if i == k else 1.0 for i in range(3))
        ring = self._new("ShaderNodeVectorMath", operation="NORMALIZE")
        self.links.new(flat.outputs[0], ring.inputs[0])
        wide = self._new("ShaderNodeVectorMath", operation="SCALE")
        self.links.new(ring.outputs[0], wide.inputs[0])
        wide.inputs["Scale"].default_value = density
        depth = self._new("ShaderNodeVectorMath", operation="MULTIPLY")
        self.links.new(offset.outputs[0], depth.inputs[0])
        depth.inputs[1].default_value = tuple(along if i == k else 0.0 for i in range(3))
        coords = self._new("ShaderNodeVectorMath", operation="ADD")
        self.links.new(wide.outputs[0], coords.inputs[0])
        self.links.new(depth.outputs[0], coords.inputs[1])
        node = self._new("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value = 1.0
        node.inputs["Detail"].default_value = 2.0
        self.links.new(coords.outputs[0], node.inputs["Vector"])
        return node.outputs[0]

    # --- marks -----------------------------------------------------------------

    def _current(self):
        return self._color if self._color is not None else self.base

    def _mix(self, blend: str, factor, a, b) -> Socket:
        node = self._new("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self._set(node.inputs[0], factor)
        self._set(node.inputs[6], a)
        self._set(node.inputs[7], b)
        return node.outputs[2]

    def colour(self, color, shade=None) -> Socket:
        """A colour to paint with, optionally multiplied by a 0..n ``shade``."""
        rgb = tuple(color)[:3] + (1.0,)
        if shade is None:
            node = self._new("ShaderNodeRGB")
            node.outputs[0].default_value = rgb
            return node.outputs[0]
        return self._mix("MULTIPLY", 1.0, rgb, shade)

    def tint(self, color, mask=1.0, amount: float = 1.0) -> None:
        """Lay ``color`` (a colour or a socket) over what is there, through
        ``mask``, at ``amount`` opacity."""
        if not isinstance(color, Socket):
            color = tuple(color)[:3] + (1.0,)
        factor = self.math("MULTIPLY", mask, amount, clamp=True) if isinstance(mask, Socket) else mask * amount
        self._color = self._mix("MIX", factor, self._current(), color)

    def shade(self, factor, mask=1.0) -> None:
        """Multiply what is there by ``factor`` (a number or a socket; below 1
        darkens) through ``mask``."""
        if not isinstance(factor, Socket):
            factor = (factor, factor, factor, 1.0)
        self._color = self._mix("MULTIPLY", mask, self._current(), factor)

    def roughness(self, value, mask=1.0) -> None:
        """Set how matte the surface is, through ``mask``."""
        current = self._rough if self._rough is not None else self.bsdf.inputs["Roughness"].default_value
        if not isinstance(mask, Socket) and mask >= 1.0 and isinstance(value, Socket):
            self._rough = value
            return
        node = self._new("ShaderNodeMix", data_type="FLOAT")
        self._set(node.inputs[0], mask)
        self._set(node.inputs[2], current)
        self._set(node.inputs[3], value)
        self._rough = node.outputs[0]

    def metallic(self, value, mask=1.0) -> None:
        """Set how metallic the surface is, through ``mask``: chipped paint is a
        0 with 1s where the steel shows."""
        current = self._metal if self._metal is not None else self.bsdf.inputs["Metallic"].default_value
        node = self._new("ShaderNodeMix", data_type="FLOAT")
        self._set(node.inputs[0], mask)
        self._set(node.inputs[2], current)
        self._set(node.inputs[3], value)
        self._metal = node.outputs[0]

    def _bevelled(self, radius: float) -> Socket:
        if radius not in self._bevels:
            node = self._new("ShaderNodeBevel", samples=8)
            node.inputs["Radius"].default_value = radius
            self._bevels[radius] = node.outputs["Normal"]
        return self._bevels[radius]

    def round_edges(self, radius: float) -> None:
        """Bake a rounded edge onto a hard one: the light catches every corner at
        ``radius`` and the mesh stays as light as it was. Cycles only, so it shows
        in the bake and not in an EEVEE preview. Call it before :meth:`bump`."""
        self._normal = self._bevelled(radius)

    def edges(self, radius: float, *, sharp: float = 0.12) -> Socket:
        """Where the corners are: 1 on an edge, 0 on a flat. Hands and shelves
        rub a thing there first, so this is where paint wears through."""
        plain = self._new("ShaderNodeNewGeometry").outputs["Normal"]
        dot = self._new("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        self.links.new(self._bevelled(radius), dot.inputs[0])
        self.links.new(plain, dot.inputs[1])
        return self.step(self.math("SUBTRACT", 1.0, dot.outputs["Value"]), 0.0, sharp)

    def bump(self, height, strength: float, distance: float = 0.001) -> None:
        """Relief: ``height`` (0..1) stands ``distance`` metres proud."""
        node = self._new("ShaderNodeBump")
        node.inputs["Strength"].default_value = strength
        node.inputs["Distance"].default_value = distance
        self._set(node.inputs["Height"], height)
        if self._normal is not None:
            self.links.new(self._normal, node.inputs["Normal"])
        self._normal = node.outputs["Normal"]

    def finish(self) -> None:
        """Wire the paint into the shader."""
        if self._color is not None:
            self.links.new(self._color, self.bsdf.inputs["Base Color"])
        if self._rough is not None:
            self.links.new(self._rough, self.bsdf.inputs["Roughness"])
        if self._normal is not None:
            self.links.new(self._normal, self.bsdf.inputs["Normal"])
        if self._metal is not None:
            self.links.new(self._metal, self.bsdf.inputs["Metallic"])