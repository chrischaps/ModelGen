"""Fittings - what goes aboard a ship once she is planked: each drawn round its own pivot.

Most return a :class:`Form` ready to be a moving part. Those that take a ``w`` add to a form
that is already being made.
"""

from __future__ import annotations

import math

import numpy as np

from modelgen.form import Form, _unit, arc
from modelgen.timber import Wright
from modelgen.trim import Sheet


def capstan(sheet: Sheet, *, high: float = 1.25, name: str = "Capstan") -> Form:
    """Barrel, whelps and drumhead, round its spindle on the deck."""
    w = Wright(Form(name), sheet)
    w.turn("barrel", ["black", "oak", "oak", "black", "oak", "oak", "oak"], [(0.34, 0.0), (0.34, 0.10), (0.20, 0.12), (0.17, high - 0.34), (0.40, high - 0.33), (0.43, high - 0.10), (0.40, high), (0.0, high + 0.02)], sides=12)
    for k in range(6):
        q = k * math.tau / 6
        out = np.array([math.cos(q), math.sin(q), 0])
        w.plate("whelp", "oak", [(0.12, 0.10), (0.33, 0.10), (0.25, 0.45), (0.24, high - 0.45), (0.29, high - 0.33), (0.12, high - 0.33)], 0.10, u=out, v=(0, 0, 1))
        a = q + math.pi / 6
        side = np.array([-math.sin(a), math.cos(a), 0])
        w.box("socket", "iron", np.array([math.cos(a), math.sin(a), 0]) * 0.425 + (0, 0, high - 0.20), (0.02, 0.12, 0.12), axes=((math.cos(a), math.sin(a), 0), side, (0, 0, 1)))
    return w.form


def capstan_bars(sheet: Sheet, *, reach: float = 1.75, high: float = 1.25, name: str = "Bars") -> Form:
    w = Wright(Form(name), sheet)
    for k in range(6):
        a = (k + 0.5) * math.tau / 6
        d = np.array([math.cos(a), math.sin(a), 0])
        w.round("bar", "spar", [d * 0.40 + (0, 0, high - 0.20), d * reach + (0, 0, high - 0.20)], [0.045, 0.032], sides=6)
    tips = [np.array([math.cos((k + 0.5) * math.tau / 6), math.sin((k + 0.5) * math.tau / 6), 0]) * (reach - 0.06) + (0, 0, high - 0.17) for k in range(7)]
    w.round("swifter", "rope", tips, 0.014, sides=4, caps=False)
    return w.form


def anchor(sheet: Sheet, shank: float, *, name: str = "Anchor") -> Form:
    """Hung by its ring from the origin, its stock across the ship. Arms are three-eighths
    of the shank and the stock is as long as the shank, as they were made."""
    w, t = Wright(Form(name), sheet), shank / 24
    ring = arc((0, 0, -0.22 * shank / 4), 0.055 * shank, 90, 450, 14, u=(1, 0, 0), v=(0, 0, 1))
    w.round("ring", "iron", ring, 0.010 * shank, sides=6, caps=False)
    eye = -0.22 * shank / 4 - 0.05 * shank
    foot = eye - shank
    w.bar("shank", "iron", [(0, 0, eye + 0.03), (0, 0, foot)], [t * 0.8, t * 1.25], [t * 0.8, t * 1.25], up=(0, 1, 0))
    arm = 0.375 * shank
    for side in (1, -1):
        bend = [np.array([0, side * arm * math.sin(a) * 1.02, foot + arm * 0.95 * (1 - math.cos(a))]) for a in np.linspace(0, 1.06, 6)]
        w.bar("arm", "iron", bend, [t * 1.3, t * 1.25, t * 1.15, t, t * 0.8, t * 0.45], [t * 1.3, t * 1.25, t * 1.15, t, t * 0.8, t * 0.45], up=(1, 0, 0))
        tip, along = bend[-1], _unit(bend[-1] - bend[-3])
        palm = tip - along * arm * 0.30
        face = np.cross((1, 0, 0), along) * side
        w.plate("fluke", "iron", [(-0.16 * arm, 0), (0.16 * arm, 0), (0.24 * arm, 0.12 * arm), (0.0, 0.52 * arm), (-0.24 * arm, 0.12 * arm)], t * 0.35, at=palm - along * arm * 0.12 + face * t * 0.7, u=(1, 0, 0), v=along)
    half = shank * 0.5
    y0 = eye - 0.10 * shank
    w.bar("stock", "oak", [(-half, 0, y0), (-half * 0.4, 0, y0), (half * 0.4, 0, y0), (half, 0, y0)], [t, t * 1.9, t * 1.9, t], [t, t * 1.9, t * 1.9, t], up=(0, 1, 0))
    for x in (-0.55, -0.16, 0.16, 0.55):
        big = t * (1.9 if abs(x) < 0.4 else 1.55) / 2
        w.box("hoop", "iron", (x * half, 0, y0), (0.05, 2 * big + 0.02, 2 * big + 0.02))
    return w.form


def bell(sheet: Sheet, radius: float = 0.15, *, name: str = "Bell") -> Form:
    """Round the pin it swings on."""
    w = Wright(Form(name), sheet)
    r = radius
    w.bar("yoke", "oak", [(-r * 1.2, 0, 0), (r * 1.2, 0, 0)], 0.06, 0.08)
    w.turn("bell", "gilt", [(r, -2.35 * r), (0.98 * r, -2.30 * r), (0.76 * r, -1.95 * r), (0.60 * r, -1.30 * r), (0.54 * r, -0.70 * r), (0.38 * r, -0.45 * r), (0.0, -0.36 * r)], sides=14, crease=60)
    w.turn("mouth", "gilt", [(0.90 * r, -2.35 * r), (0.62 * r, -1.75 * r), (0.45 * r, -0.80 * r), (0.0, -0.60 * r)][::-1], sides=14, crease=60, inward=True)
    w.turn("lip", "gilt", [(0.90 * r, -2.35 * r), (r, -2.35 * r)], sides=14)
    w.round("clapper", "iron", [(0, 0, -0.6 * r), (0, 0, -2.0 * r), (0, 0, -2.4 * r)], [0.012, 0.014, 0.034], sides=6)
    return w.form


def lantern(sheet: Sheet, high: float = 0.95, *, name: str = "Lantern") -> Form:
    """A stern lantern standing on the origin: six panes, a gilt cage and a crown."""
    w, r = Wright(Form(name), sheet), high * 0.26
    w.turn("base", "gilt", [(0.0, 0.0), (0.35 * r, 0.0), (0.30 * r, 0.10 * high), (0.62 * r, 0.16 * high), (0.70 * r, 0.20 * high), (0.0, 0.21 * high)], sides=6)
    low, top = 0.20 * high, 0.70 * high
    for k in range(6):
        a, b = k * math.tau / 6, (k + 1) * math.tau / 6
        p = [np.array([math.cos(q) * s * r, math.sin(q) * s * r, z]) for q, s, z in ((a, 0.66, low), (b, 0.66, low), (b, 1.0, top), (a, 1.0, top))]
        w.picture("pane", "glass", p)
        w.bar("cage", "gilt", [p[0], p[3]], 0.03, 0.03, up=(math.cos(a), math.sin(a), 0))
    w.turn("crown", "gilt", [(1.12 * r, top), (1.12 * r, top + 0.03 * high), (0.92 * r, 0.80 * high), (0.45 * r, 0.88 * high), (0.20 * r, 0.90 * high), (0.24 * r, 0.96 * high), (0.0, high)], sides=6)
    w.turn("soffit", "gilt", [(0.0, top), (1.12 * r, top)], sides=6)
    return w.form


def door(sheet: Sheet, width: float, high: float, *, side: int = 1, band: str = "red", name: str = "Door") -> Form:
    """Hung on the origin, reaching out along +X (or -X), facing -Y and +Y."""
    w = Wright(Form(name), sheet)
    w.box("leaf", band, (side * (width / 2 + 0.01), 0, high / 2), (width - 0.02, 0.045, high - 0.02))
    for z in (0.16, 0.84):
        for y in (0.028, -0.028):
            w.bar("strap", "iron", [(side * 0.02, y, z * high), (side * width * 0.72, y, z * high)], 0.012, 0.045)
    for y in (0.055, -0.055):
        w.turn("latch", "iron", [(0.0, -0.03), (0.030, -0.02), (0.030, 0.02), (0.0, 0.03)], sides=8, at=(side * (width - 0.10), y, high * 0.48), axis=(0, 1, 0))
    return w.form


def grating(sheet: Sheet, wide: float, long: float, *, thick: float = 0.06, name: str = "Grating") -> Form:
    """A hatch cover hinged at the origin and lying toward +Y, in squares as deep as the pattern."""
    w = Wright(Form(name), sheet)
    nx, ny = max(1, round(wide / 0.6)), max(1, round(long / 0.6))
    for i in range(nx):
        for j in range(ny):
            x0, x1, y0, y1 = -wide / 2 + wide * i / nx, -wide / 2 + wide * (i + 1) / nx, long * j / ny, long * (j + 1) / ny
            w.picture("over", "grating", [(x0, y0, thick), (x1, y0, thick), (x1, y1, thick), (x0, y1, thick)])
            w.picture("under", "grating", [(x1, y0, 0), (x0, y0, 0), (x0, y1, 0), (x1, y1, 0)])
    for a, b in (((-wide / 2, 0), (wide / 2, 0)), ((wide / 2, 0), (wide / 2, long)), ((wide / 2, long), (-wide / 2, long)), ((-wide / 2, long), (-wide / 2, 0))):
        w.bar("edge", "oak", [(*a, thick / 2), (*b, thick / 2)], 0.05, thick + 0.02)
    return w.form


def ladder(w: Wright, name: str, foot, head, wide: float = 0.70, *, rise: float = 0.25) -> None:
    """Two strings and treads, from one deck to another."""
    foot, head = np.asarray(foot, float), np.asarray(head, float)
    run = head - foot
    across = _unit(np.cross(run, (0, 0, 1)))
    n = max(2, round(run[2] / rise))
    for side in (1, -1):
        w.bar(f"{name}_string", "oak", [foot + across * side * wide / 2, head + across * side * wide / 2], 0.05, 0.20)
    ahead = _unit(run * (1, 1, 0))
    for k in range(1, n):
        p = foot + run * k / n
        w.box(f"{name}_tread", "deck", p, (wide - 0.05, 0.22, 0.04), axes=(across, ahead, (0, 0, 1)) if np.cross(across, ahead)[2] > 0 else (-across, ahead, (0, 0, 1)))


def cask(w: Wright, name: str, at, *, high: float = 0.92, radius: float = 0.34, axis=(0, 0, 1)) -> None:
    prof = [(0.0, 0.03), (radius * 0.72, 0.03), (radius * 0.80, 0.0), (radius * 0.94, high * 0.22), (radius, high * 0.5), (radius * 0.94, high * 0.78), (radius * 0.80, high), (radius * 0.72, high - 0.03), (0.0, high - 0.03)]
    w.turn(name, "oak", prof, sides=12, at=at, axis=axis)
    for z in (0.10, 0.28, 0.72, 0.90):
        r = radius * (0.80 + 0.20 * math.sin(math.pi * z) ** 0.8) + 0.006
        w.turn(f"{name}_hoop", "iron", [(r, z * high - 0.022), (r + 0.006, z * high), (r, z * high + 0.022)], sides=12, at=at, axis=axis, crease=180)


def flag(sheet: Sheet, wide: float, high: float, *, patch: str | None = "flag", ripple: float = 0.16, name: str = "Flag") -> Form:
    """Streaming aft (-Y) from a hoist at the origin, its top edge at the origin's height."""
    form = Form(name)
    w = Wright(form, sheet)
    n, m = 18, 6
    us, vs = np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1)

    def at(u, v):
        swing = ripple * (0.25 + u) * math.sin(u * 8.2 + v * 0.9) * min(1.0, u * 4)
        return np.array([swing, -u * wide * 0.965, -(1 - v) * high - 0.16 * u * u * high + 0.02 * math.sin(u * 9 + 1)])

    band, a, b = sheet.patches[patch] if patch else ("canvas", 0.0, wide)
    deep = sheet[band].height
    for tag, off in (("starboard", 0.004), ("port", -0.004)):
        ids = [[form.point(at(u, v) + (off, 0, 0), f"{name}_{tag}") for u in us] for v in vs]
        for i in range(m):
            for j in range(n):
                c = [ids[i][j], ids[i][j + 1], ids[i + 1][j + 1], ids[i + 1][j]]
                # The hoist is the picture's left on both sides: a flag is not a mirror.
                uv = [w.uv(band, a + (b - a) * us[x], deep * vs[y]) for x, y in ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))]
                if off > 0:
                    c, uv = c[::-1], uv[::-1]
                form.face(c, f"{name}_{tag}", "trim", "trim", uv)
    w.round("hoist", "rope", [(0, 0, 0.12), (0, 0, -high - 0.10)], 0.014, sides=4)
    return form


def pump(w: Wright, name: str, at, high: float = 1.05) -> tuple[float, float, float]:
    """An elm-tree pump: a bored log, a spout and the fork its brake works in. Returns the pin."""
    at = np.asarray(at, float)
    w.round(f"{name}_tree", "oak", [at, at + (0, 0, high)], [0.15, 0.13], sides=8)
    w.round(f"{name}_hoop", "iron", [at + (0, 0, high - 0.12), at + (0, 0, high - 0.06)], 0.142, sides=8)
    out = np.sign(at[0]) or 1.0
    w.bar(f"{name}_spout", "oak", [at + (0, -0.08, high * 0.62), at + (0, -0.40, high * 0.58)], 0.12, 0.11)
    for y in (0.045, -0.045):
        w.bar(f"{name}_fork", "iron", [at + (out * 0.10, y, high - 0.10), at + (out * 0.12, y, high + 0.34)], 0.02, 0.05, up=(1, 0, 0))
    return tuple(at + (out * 0.12, 0, high + 0.28))


def pump_brake(sheet: Sheet, out: float, *, name: str = "Brake") -> Form:
    """The handle, round its pin: long outboard, and a spear down the log inboard."""
    w = Wright(Form(name), sheet)
    w.bar("lever", "spar", [(-out * 0.16, 0, 0.02), (out * 0.25, 0, 0.0), (out * 1.05, 0, -0.16)], 0.05, 0.07)
    w.bar("spear", "iron", [(-out * 0.12, 0, 0.0), (-out * 0.12, 0, -0.42)], 0.022, 0.022, up=(0, 1, 0))
    w.bar("grip", "spar", [(out * 1.0, -0.24, -0.15), (out * 1.0, 0.24, -0.15)], 0.045, 0.045)
    return w.form


def chest(w: Wright, name: str, at, size=(0.95, 0.50, 0.42)) -> None:
    """A sea chest without its lid."""
    at, (x, y, z), t = np.asarray(at, float), size, 0.03
    for sx in (1, -1):
        w.box(name, "oak", at + (sx * (x / 2 - t / 2), 0, z / 2), (t, y, z))
        w.box(name, "oak", at + (0, sx * (y / 2 - t / 2), z / 2), (x - 2 * t, t, z))
        w.bar(f"{name}_strap", "iron", [at + (sx * x * 0.32, y / 2 + 0.004, 0.02), at + (sx * x * 0.32, y / 2 + 0.004, z)], 0.05, 0.008, up=(0, 1, 0))
    w.box(name, "oak", at + (0, 0, t), (x - 2 * t, y - 2 * t, t))


def chest_lid(sheet: Sheet, size=(0.95, 0.50), *, name: str = "Lid") -> Form:
    """Hinged along X at the origin and lying toward +Y, with a round back."""
    w, (x, y) = Wright(Form(name), sheet), size
    curve = [(y * (0.5 - 0.5 * math.cos(q)), 0.14 * math.sin(q)) for q in np.linspace(0, math.pi, 7)]
    w.plate("lid", "oak", curve, x + 0.02, u=(0, 1, 0), v=(0, 0, 1), smooth=40)
    for s in (1, -1):
        w.bar("strap", "iron", [(s * x * 0.32, p, h + 0.004) for p, h in curve], 0.05, 0.010, up=(0, 0, 1))
    return w.form
