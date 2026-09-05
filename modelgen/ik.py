"""Analytic two-bone inverse kinematics — the Python twin of Flint's
``flint_core::ik::solve_two_bone`` (ADR 0070).

A chain root → mid → tip with fixed segment lengths ``a`` and ``b`` has a
closed-form pose for any tip target and a *pole* point that says which way the
mid joint bends: the law of cosines fixes the angle at the root, and the bend
plane is spanned by the root→target line and the pole. ModelGen uses it to pose
the Trike pilot's arms for previews and tests; the engine runs the same maths
every frame on the exported nodes, so what the tests prove here is what the
game shows.
"""

from __future__ import annotations

import math

from mathutils import Vector

_EPS = 1e-3


def solve_two_bone(root, target, pole, upper_len: float, fore_len: float):
    """Return ``(mid, tip)`` as :class:`Vector`, or ``None`` when the target sits
    on the root or the pole is colinear with the root→target line (no bend
    plane). Targets past the reach straighten the chain toward them; targets
    inside the fold limit land at the closest point on the reach line."""
    a, b = float(upper_len), float(fore_len)
    if a <= 0.0 or b <= 0.0:
        return None
    root, target, pole = Vector(root), Vector(target), Vector(pole)
    to_target = target - root
    d = to_target.length
    if d < 1e-6:
        return None
    t_hat = to_target / d
    d_c = min(max(d, abs(a - b) * (1.0 + _EPS)), (a + b) * (1.0 - _EPS))
    n = t_hat.cross(pole - root)
    if n.length < 1e-6:
        return None
    n.normalize()
    u = n.cross(t_hat)  # in-plane, perpendicular to the reach line, toward the pole
    cos_alpha = max(-1.0, min(1.0, (a * a + d_c * d_c - b * b) / (2.0 * a * d_c)))
    alpha = math.acos(cos_alpha)
    mid = root + t_hat * (a * math.cos(alpha)) + u * (a * math.sin(alpha))
    tip = root + t_hat * d_c
    return mid, tip
