"""Shoes - uppers and soles. A sole is the same whatever stands on it."""

from __future__ import annotations

import numpy as np

from modelgen.parts.tailor import AROUND_LEG, Shoe, Tailor
from modelgen.plan import section

TOES_OUT = 0.012
# Front and back points in the side view, half width, squareness; top to toe. Rings start level and end facing the toe.
FOOT = (
    ((0.106, 0.116), (-0.094, 0.026), 0.0660, 2.4), ((0.142, 0.103), (-0.030, 0.022), 0.0650, 2.6),
    ((0.182, 0.094), (0.050, 0.022), 0.0700, 2.7), ((0.222, 0.086), (0.130, 0.022), 0.0740, 2.6),
    ((0.255, 0.070), (0.195, 0.022), 0.0670, 2.4), ((0.274, 0.046), (0.245, 0.024), 0.0450, 2.2),
)
SEABOOT = (
    ((0.066, 0.290), (-0.070, 0.290), 0.0640, 2.1), ((0.094, 0.345), (-0.092, 0.350), 0.0900, 2.1),
    ((0.095, 0.318), (-0.094, 0.322), 0.0905, 2.1), ((0.084, 0.255), (-0.084, 0.255), 0.0810, 2.1),
    ((0.074, 0.180), (-0.076, 0.170), 0.0700, 2.1), ((0.080, 0.135), (-0.084, 0.098), 0.0660, 2.2), *FOOT,
)
BOOT = (
    ((0.050, 0.150), (-0.056, 0.150), 0.0480, 2.1), ((0.062, 0.188), (-0.068, 0.194), 0.0600, 2.1),
    ((0.066, 0.170), (-0.070, 0.168), 0.0610, 2.1), ((0.078, 0.135), (-0.080, 0.098), 0.0620, 2.2), *FOOT,
)
SHOE = (
    ((0.048, 0.080), (-0.056, 0.075), 0.0440, 2.1), ((0.060, 0.112), (-0.074, 0.104), 0.0530, 2.1),
    ((0.078, 0.114), (-0.086, 0.070), 0.0600, 2.2), *FOOT,
)


def _shoe(t: Tailor, tag: str, side: int, plan, light, region: str) -> None:
    m, step, form = np.array([side, 1, 1]), t.step, t.form
    rows = []
    for f, b, w, q in plan:
        ring = section(f, b, w, AROUND_LEG, square=q, x=0.100, step=step)
        ring[:, 0] += TOES_OUT * np.clip(ring[:, 1] / 0.25, 0, 1.1)
        rows.append(ring)
    rows = np.array(rows) if step == 1 else np.array(rows)[light]
    boot = form.grid(f"boot{tag}", rows * m, region=region, wrap=True, flip=side > 0, chart="boot")
    form.disc(f"toe{tag}", boot.ring(-1), region=region, facing=(0, 1, 0), chart="toe", hard=False)
    # The sole: the outline seen from below, a finger thick.
    outline = np.array([(0.0, -0.100), (0.042, -0.090), (0.062, -0.050), (0.062, 0.010), (0.066, 0.080), (0.076, 0.150),
                        (0.072, 0.215), (0.044, 0.268), (0.0, 0.284), (-0.044, 0.268), (-0.070, 0.215), (-0.072, 0.150),
                        (-0.064, 0.080), (-0.062, 0.010), (-0.062, -0.050), (-0.042, -0.090)])[::step]
    flat = np.stack([0.100 + outline[:, 0] + TOES_OUT * np.clip(outline[:, 1] / 0.25, 0, 1.1), outline[:, 1]], axis=1)
    lay = lambda z, k=1.0: np.c_[(flat - flat.mean(axis=0)) * k + flat.mean(axis=0), np.full(len(flat), z)]   # noqa: E731
    sole = form.grid(f"sole{tag}", np.array([lay(0.0), lay(0.026), lay(0.030, 0.95), lay(0.034, 0.70)]) * m, region="sole", wrap=True,
                     flip=side < 0, chart="sole", hard_rows=(0, 1))
    form.disc(f"tread{tag}", sole.ring(0), region="sole", facing=(0, 0, -1), chart="tread", density=0.5)


SEABOOTS = Shoe(lambda t, tag, side: _shoe(t, tag, side, SEABOOT, [1, 3, 4, 6, 8, 9, 11], "rubber"), 0.345)
BOOTS = Shoe(lambda t, tag, side: _shoe(t, tag, side, BOOT, [1, 3, 4, 6, 7, 9], "hide"), 0.188)
SHOES = Shoe(lambda t, tag, side: _shoe(t, tag, side, SHOE, [1, 3, 5, 6, 8], "shoe"), 0.108)
