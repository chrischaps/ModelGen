"""Lantern - a storm lantern: enamelled tank, brass burner, glass globe, wire bail.

The first asset made from named geometry (:mod:`modelgen.form`). Every number a
part needs is in :class:`LanternSpec` or in the profile the part is turned from,
and :func:`lantern_form` lays the same parts at three levels of detail, so the
lighter lanterns wear the nearest one's texture.

It stands on the ground plane, facing +Y, its axis on Z. It is lit: the flame
glows from the atlas, and the prefab puts a light at the ``flame`` socket.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modelgen.asset import AssetSpec
from modelgen.form import Form, arc, bent_path
from modelgen.materials import MaterialSpec, make_material_from_spec
from modelgen.paint import Painter

SIDES = (20, 12, 7)
TOLERANCE = (0.0, 0.0016, 0.005)     # metres a profile may stray, by level
BEND = (0.0007, 0.0020, 0.0060)      # and a bent tube or wire


@dataclass(frozen=True)
class LanternSpec:
    scale: float = 1.0                                   # 1.0 stands 36 cm to the grip
    enamel: tuple[float, float, float] = (0.012, 0.085, 0.070)
    brass: tuple[float, float, float] = (0.74, 0.46, 0.16)
    flame: tuple[float, float, float] = (1.0, 0.50, 0.14)
    glow: float = 9.0
    wear: float = 0.55                                   # 0 fresh from the shop, 1 a working life

    # (radius, height) in metres, going up the outside.
    tank = ((0.060, 0.000), (0.063, 0.003), (0.063, 0.009), (0.059, 0.012), (0.066, 0.020), (0.0695, 0.030),
            (0.0675, 0.042), (0.058, 0.051), (0.042, 0.056), (0.030, 0.058))
    burner = ((0.030, 0.058), (0.034, 0.060), (0.034, 0.066), (0.025, 0.069), (0.025, 0.073), (0.037, 0.077),
              (0.0385, 0.085), (0.034, 0.087), (0.013, 0.088), (0.010, 0.094), (0.004, 0.095))
    globe = ((0.0335, 0.085), (0.040, 0.092), (0.0485, 0.108), (0.052, 0.127), (0.0495, 0.147), (0.042, 0.166),
             (0.0345, 0.184))
    hood = ((0.030, 0.181), (0.037, 0.181), (0.039, 0.186), (0.037, 0.190), (0.053, 0.194), (0.055, 0.197),
            (0.050, 0.201), (0.036, 0.208), (0.033, 0.214), (0.033, 0.232), (0.041, 0.236), (0.041, 0.240),
            (0.031, 0.249), (0.013, 0.255), (0.008, 0.261), (0.0, 0.263))
    flame_shape = ((0.0, 0.095), (0.0055, 0.101), (0.0075, 0.109), (0.0055, 0.120), (0.0022, 0.131), (0.0, 0.139))

    @property
    def sockets(self) -> dict[str, tuple[float, float, float]]:
        k = self.scale
        return {"grip": (0.0, 0.0, 0.354 * k), "flame": (0.0, 0.0, 0.114 * k)}


def lantern_form(spec: LanternSpec | None = None, detail: int = 0, name: str = "Lantern") -> Form:
    """Lay out the lantern at level of detail ``detail`` (0 nearest .. 2)."""
    spec = spec or LanternSpec()
    form = Form(name)
    sides, tol, bend = SIDES[detail], TOLERANCE[detail], BEND[detail]
    pick = lambda *by_level: by_level[detail]                                        # noqa: E731

    # The body, bottom to top: one skin from the foot to the burner's collar.
    tank = form.lathe("tank", spec.tank, sides=sides, region="enamel", tolerance=tol)
    form.disc("foot", tank.ring(0), region="enamel", facing=(0, 0, -1), density=0.5)
    burner = form.lathe("burner", spec.burner, sides=sides, region="brass", tolerance=max(tol, 0.0004), first=tank.ring(-1))
    form.harden(tank.ring(-1))
    form.disc("wick", burner.ring(-1), region="soot", facing=(0, 0, 1))
    form.lathe("flame", spec.flame_shape, sides=pick(8, 6, 4), region="flame", tolerance=tol, density=0.6)
    hood = form.lathe("hood", spec.hood, sides=sides, region="enamel", tolerance=tol)
    form.disc("flue", hood.ring(0), region="soot", facing=(0, 0, -1), density=0.4)
    form.lathe("globe", spec.globe, sides=sides, region="glass", tolerance=tol)

    # The air tubes, which are also the frame: out of the tank, up, into the vent.
    # The right one is turned from the left by half a turn, so they share a chart.
    left = [(0.052, 0, 0.046), (0.073, 0, 0.055), (0.0805, 0, 0.074), (0.0805, 0, 0.120), (0.0805, 0, 0.170),
            (0.077, 0, 0.199), (0.063, 0, 0.216), (0.030, 0, 0.223)]
    for side, turn in (("L", 1.0), ("R", -1.0)):
        path = bent_path(np.asarray(left) * (turn, turn, 1.0), bend)
        form.tube(f"tube_{side}", path, radius=0.0066, sides=pick(8, 6, 4), region="enamel", up=(0, turn, 0),
                  caps=False, chart="tube")
        form.lathe(f"pivot_{side}", ((0.0, 0.0072), (0.0045, 0.0066), (0.0055, 0.0045), (0.0055, 0.0))[::-1],
                   sides=pick(8, 6, 4), region="brass", center=(turn * 0.0855, 0, 0.186), axis=(turn, 0, 0),
                   tolerance=tol, chart="pivot", density=1.4)

    # The bail stands up, with a turned grip where the hand goes.
    bail = [(-0.0905, 0, 0.184), (-0.0915, 0, 0.235), (-0.083, 0, 0.295), (-0.058, 0, 0.340), (-0.030, 0, 0.354),
            (0.0, 0, 0.354), (0.030, 0, 0.354), (0.058, 0, 0.340), (0.083, 0, 0.295), (0.0915, 0, 0.235),
            (0.0905, 0, 0.184)]
    form.tube("bail", bent_path(bail, bend), radius=pick(0.0019, 0.002, 0.0024), sides=pick(5, 4, 3),
              region="steel", up=(0, 1, 0), density=0.8)
    form.lathe("grip", ((0.0, -0.029), (0.0050, -0.029), (0.0072, -0.026), (0.0062, -0.022), (0.0088, -0.012),
                        (0.0094, 0.0), (0.0088, 0.012), (0.0062, 0.022), (0.0072, 0.026), (0.0050, 0.029), (0.0, 0.029)),
               sides=pick(10, 7, 5), region="wood", center=spec_grip(spec), axis=(1, 0, 0), tolerance=tol, density=1.3)

    # Things only a near lantern needs: the globe's guards, the wick wheel, the filler cap.
    if detail < 2:
        ring = arc((0, 0, 0.128), 1.0, 0, 360, pick(20, 12))[:-1]
        ring = np.stack([(ring[:, 0]) * 0.0745, (ring[:, 2] - 0.128) * 0.059, np.full(len(ring), 0.128)], axis=1)
        form.tube("guard_ring", ring, radius=0.0016, sides=pick(4, 3), region="steel", closed=True, up=(0, 0, 1),
                  density=0.8)
        for side, turn in (("front", 1.0), ("back", -1.0)):
            wire = [(0, 0.037, 0.080), (0, 0.055, 0.101), (0, 0.0605, 0.128), (0, 0.057, 0.158), (0, 0.044, 0.192)]
            form.tube(f"guard_{side}", bent_path(np.asarray(wire) * (1, turn, 1), bend), radius=0.0016,
                      sides=pick(4, 3), region="steel", up=(1, 0, 0), caps=False, chart="guard", density=0.8)
        out = np.array([0.7071, 0.7071, 0.0])
        form.tube("wheel_rod", [out * 0.030 + (0, 0, 0.0632), out * 0.060 + (0, 0, 0.0632)], radius=0.0014,
                  sides=pick(5, 3), region="steel", caps=False, density=0.8)
        form.lathe("wheel", ((0.0, 0.058), (0.0075, 0.0585), (0.0085, 0.0598), (0.0085, 0.0622), (0.0075, 0.0635),
                             (0.0, 0.064)), sides=pick(12, 7), region="brass", center=(0, 0, 0.0632), axis=out,
                   tolerance=tol, density=1.4)
        form.lathe("filler", ((0.0125, 0.046), (0.0125, 0.0590), (0.0112, 0.0608), (0.0, 0.0615)), sides=pick(12, 7),
                   region="brass", center=(-0.034, -0.034, 0.0), tolerance=tol, density=1.3)
    if spec.scale != 1.0:
        form.points = [p * spec.scale for p in form.points]
    return form


def spec_grip(spec: LanternSpec) -> tuple[float, float, float]:
    return (0.0, 0.0, spec.sockets["grip"][2] / spec.scale)


def lantern_materials(spec: LanternSpec | None = None) -> dict:
    """A painted material for each region, wear and all."""
    spec = spec or LanternSpec()
    make = lambda key, *a, **k: make_material_from_spec(f"Lantern_{key}", MaterialSpec(*a, **k))   # noqa: E731
    mats = {
        "enamel": make("enamel", (*spec.enamel, 1.0), roughness=0.24),
        "brass": make("brass", (*spec.brass, 1.0), roughness=0.30, metallic=1.0),
        "steel": make("steel", (0.36, 0.36, 0.37, 1.0), roughness=0.42, metallic=1.0),
        "wood": make("wood", (0.27, 0.115, 0.045, 1.0), roughness=0.55),
        "soot": make("soot", (0.012, 0.011, 0.010, 1.0), roughness=0.95),
        "flame": make("flame", (*spec.flame, 1.0), roughness=1.0, emission=spec.glow),
        "glass": make("glass", (0.80, 0.92, 0.88, 0.16), roughness=0.06, alpha=0.16),
    }
    wear = spec.wear

    # Enamel is glass on steel: it chips at the corners, down to dark metal.
    p = Painter(mats["enamel"])
    p.round_edges(0.0014)
    drift = p.noise(26.0, detail=4.0)
    p.shade(p.remap(drift, 0.72, 1.22))
    dust = p.both(p.step(p.axis("z", False), 0.034, 0.0), p.step(p.noise(90.0), 0.35, 0.7))
    p.tint((0.10, 0.085, 0.06), dust, 0.45 * wear)
    rub = p.both(p.edges(0.0030, sharp=0.06), p.step(p.noise(120.0, detail=5.0), 0.62 - 0.32 * wear, 0.66 - 0.28 * wear))
    nicks = p.step(p.noise(75.0, detail=6.0), 0.78 - 0.07 * wear, 0.80 - 0.07 * wear)
    chips = p.either(rub, nicks)
    p.tint((0.060, 0.040, 0.032), nicks, 0.95)
    p.tint((0.30, 0.25, 0.21), rub, 0.9)
    p.roughness(p.remap(drift, 0.17, 0.34))
    p.roughness(0.62, p.either(chips, p.math("MULTIPLY", dust, 0.7)))
    p.metallic(0.75, chips)
    p.bump(p.math("SUBTRACT", 1.0, chips), 0.6, 0.0004)
    p.finish()

    # Brass goes brown where nobody touches it and stays bright where they do.
    p = Painter(mats["brass"])
    p.round_edges(0.0008)
    tarnish = p.step(p.noise(60.0, detail=5.0), 0.40, 0.72)
    p.tint((0.26, 0.145, 0.055), tarnish, 0.75 * wear + 0.1)
    p.tint(tuple(min(1.0, c * 1.18) for c in spec.brass), p.edges(0.0014), 0.8)
    p.roughness(p.remap(tarnish, 0.22, 0.52))
    p.bump(p.noise(420.0), 0.08, 0.0003)
    p.finish()

    p = Painter(mats["steel"])
    p.tint((0.20, 0.105, 0.055), p.step(p.noise(110.0, detail=4.0), 0.56, 0.70), 0.7 * wear)
    p.finish()

    # The grip: grain along its length, darkened in the middle by hands.
    p = Painter(mats["wood"])
    grain = p.noise(900.0, stretch=(0.045, 1.0, 1.0), detail=3.0)
    p.shade(p.remap(grain, 0.55, 1.35))
    p.shade(0.55, p.band(p.axis("x"), -0.02, 0.014, 0.008))
    p.roughness(p.remap(grain, 0.38, 0.62))
    p.bump(grain, 0.25, 0.0004)
    p.finish()
    return mats


def lantern_spec(name: str = "Lantern", spec: LanternSpec | None = None) -> AssetSpec:
    return AssetSpec(name, "prop", sockets=(spec or LanternSpec()).sockets)


def lantern_prefab(name: str = "lantern", spec: LanternSpec | None = None) -> str:
    """A Flint prefab: the model, a body that can be knocked over, and the light."""
    spec = spec or LanternSpec()
    k = spec.scale
    flame = spec.sockets["flame"][2]
    return f"""# {name}: written by ModelGen (generators/lantern.py); metres, Y up, origin under the foot.
[prefab]
name = "{name}"
description = "A lit storm lantern: model, collider and flame light"

[entities.lantern]
[entities.lantern.transform]
position = [0, 0, 0]
[entities.lantern.model]
asset = "{name}"
[entities.lantern.rigidbody]
body_type = "dynamic"
mass = {1.6 * k**3:.3g}
[entities.lantern.collider]
shape = "cylinder"
size = [{0.139 * k:.4g}, {0.263 * k:.4g}, {0.139 * k:.4g}]
offset = [0, {0.1315 * k:.4g}, 0]

[entities.flame]
parent = "lantern"
[entities.flame.transform]
position = [0, {flame:.4g}, 0]
[entities.flame.light]
type = "point"
color = [{spec.flame[0]}, {spec.flame[1] * 1.15:.3g}, {spec.flame[2] * 1.8:.3g}]
intensity = 0.09
range = 5.0
"""


def build_lantern(out: str | Path, spec: LanternSpec | None = None, name: str = "Lantern", *, size: int = 512,
                  samples: int = 48):
    """The whole pipeline; returns a :class:`modelgen.ship.Shipped`."""
    from modelgen.ship import ship_still

    spec = spec or LanternSpec()
    return ship_still(lantern_spec(name, spec), [lantern_form(spec, d, name) for d in range(3)],
                      lantern_materials(spec), out, size=size, loose=("glass",), samples=samples,
                      prefab=lantern_prefab(name.lower(), spec))