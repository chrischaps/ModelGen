"""Head - one continuous skin over a skull that can be anybody's.

Two things are kept apart here, and that is the whole idea:

* **The shape** is a blend of anatomical masses (cranium, jaw, chin, cheekbone, brow, the
  parts of a nose), each a simple solid whose size and place come from a
  :class:`modelgen.face.Face`. Blended solids have no vertices to tangle, so whatever the
  controls say there is a surface, and it is one skin.
* **The mesh** is one fixed plan laid onto that surface: 25 rows from crown to collar by 32
  columns round, run along the features as a face modeller runs edge loops (down the side
  of the nose, round the mouth). Eyes, mouth and ears are holes in it, and lids, lips and
  ears grow from their edges in rings. Same rows, same columns, same names for everybody:
  weights, UVs and clips carry over from one face to the next.

The lids are not sculpted near the eyeball but measured from it, so an eye cannot come
through them. A crooked nose or a raised brow is a gentle bend of the finished head
(:meth:`Head.askew`), which moves an eye and its lids as one.

Measured in metres with the eyes at z = 0 and the figure facing +Y; :meth:`Head.plan` sets it on
a neck. Numpy only.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from modelgen.face import Face
from modelgen.form import Form

ROWS, COLS, HALF = 25, 32, 16          # crown to collar; round; the back to the front
CHIN = 1.397                           # where the underside of the chin sits on a figure
FORWARD_BY = 0.006                     # and how far the head sits ahead of the neck's root
# The holes, in rows and half-columns (0 the middle of the face, 16 the back).
EYE_HOLE, MOUTH_HOLE, EAR_HOLE = ((8, 12), (4, 8)), ((16, 18), (0, 4)), ((10, 14), (10, 12))
SIDE_AZIMUTH = np.radians([55.0, 78.0, 94.0, 109.0, 126.0, 144.0, 162.0, 180.0])       # columns 9 to 16
# Places round the lips, as shares of half the mouth's width: from the right corner over the top.
ACROSS = np.array([1.0, 0.93, 0.76, 0.52, 0.25, 0.0, -0.25, -0.52, -0.76, -0.93, -1.0, -0.93, -0.76, -0.52, -0.25, 0.0, 0.25, 0.52, 0.76, 0.93])


def _soft(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --- Solids, as signed distances ----------------------------------------------------------


def _ball(p, centre, radii):
    q = (p - np.asarray(centre)) / np.asarray(radii)
    k = np.sqrt((q * q).sum(-1))
    g = np.sqrt(((q / np.asarray(radii)) ** 2).sum(-1))
    return k * (k - 1.0) / np.maximum(g, 1e-9)


def _limb(p, a, b, ra, rb):
    """A rod from a to b, its thickness going from ra to rb."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    d = p - a - t[:, None] * ab
    return np.sqrt((d * d).sum(-1)) - (ra + (rb - ra) * t)


def _join(a, b, k):
    h = k - np.abs(a - b)
    np.maximum(h, 0.0, out=h)
    return np.minimum(a, b) - h * h * (0.25 / k)


def _carve(a, b, k):
    return -_join(-a, b, k)


class _Solids:
    """The balls and rods one head is blended from. They are the same at every call of its field, so
    the first writes them down and the rest measure them all at once: points come a few hundred at a
    time, and numpy then spends longer on being called than on the sums."""

    def __init__(self):
        self.balls, self.limbs, self.known = [], [], False

    def at(self, p):
        """``ball`` and ``limb`` for the points ``p``, to be asked in the same order every time."""
        if self.known:
            balls, limbs = iter(self._balls(p)), iter(self._limbs(p))
            return (lambda *_: next(balls)), (lambda *_: next(limbs))
        self.balls, self.limbs, self.known = [], [], True

        def ball(*solid):
            self.balls.append(solid)
            return _ball(p, *solid)

        def limb(*solid):
            self.limbs.append(solid)
            return _limb(p, *solid)

        return ball, limb

    def _balls(self, p):
        centre, radii = (np.array([s[k] for s in self.balls], float)[:, None] for k in (0, 1))
        q = (p - centre) / radii
        k = np.sqrt(np.einsum("sni,sni->sn", q, q))
        q /= radii
        return k * (k - 1.0) / np.maximum(np.sqrt(np.einsum("sni,sni->sn", q, q)), 1e-9)

    def _limbs(self, p):
        a, b, ra, rb = (np.array([s[k] for s in self.limbs], float) for k in range(4))
        ab, d = b - a, p - a[:, None]
        t = np.clip(np.einsum("sni,si->sn", d, ab) / np.einsum("si,si->s", ab, ab)[:, None], 0.0, 1.0)
        d -= t[..., None] * ab[:, None]
        return np.sqrt(np.einsum("sni,sni->sn", d, d)) - (ra[:, None] + (rb - ra)[:, None] * t)


# --- The head -----------------------------------------------------------------------------


class Head:
    """Somebody's head: where their features are, and the surface through them."""

    def __init__(self, face: Face | None = None):
        self.face = face or Face()
        v = self.v = self.face.shape()
        g = lambda n: v[n]                                                         # noqa: E731

        # Down the middle: everything hangs between the eyes and the chin.
        self.long = L = 0.112 * (1 + 0.135 * g("face_length")) + 0.0055 * g("chin_height") + 0.005 * g("eye_height")
        self.crown = 0.114 * (1 + 0.14 * g("crown_height")) - 0.005 * g("eye_height")
        self.wide = 0.0765 * (1 + 0.115 * g("head_width"))
        self.back = -0.106 * (1 + 0.10 * g("head_depth"))

        # Eyes. The ball is a little larger than life so the lids can lie on it. However wide apart
        # they are asked to be, they stay on the front of this head.
        brink = 0.75 * self.wide
        self.ball = R = min(0.0150 * (1 + 0.23 * g("eye_size")), (brink - 0.0095) / 1.92)
        self.eye_w = R * (0.90 + 0.03 * g("eye_width"))
        self.open_up = R * min(0.80, max(0.09, 0.41 + 0.17 * g("eye_open")))
        self.open_low = R * min(0.56, max(0.09, 0.33 + 0.09 * g("eye_open")))
        self.eye = np.array([max(0.0325 * (1 + 0.135 * g("eye_spacing")) + 0.40 * (R - 0.015), self.eye_w + 0.0092),
                             0.0765 - 0.0032 * g("eye_depth") - R, 0.0])
        self.eye[0] = min(self.eye[0], brink - self.eye_w)
        self.brow_z = 0.0188 + 1.1 * (R - 0.015) + 0.0042 * g("brow_height")

        # Nose, and what is under it. A big eye takes its room first.
        self.nose_z = max(min(-L * (0.430 + 0.055 * g("nose_length")), -self.open_low - 0.0245), -0.62 * L)
        below = -L - self.nose_z
        self.mouth_z = self.nose_z + below * (0.345 - 0.055 * g("mouth_height"))
        self.crease_z = self.mouth_z + (-L - self.mouth_z) * (0.43 - 0.03 * g("chin_height"))
        self.lip_y = 0.0880 + 0.0042 * g("mouth_out")
        out = 0.0205 * (1 + 0.27 * g("nose_out"))
        self.tip_r = min(0.0106 * (1 + 0.21 * g("tip_size")), 0.62 * out)            # a tip has to stand clear of the lip
        self.tip = np.array([0.0, self.lip_y + out, self.nose_z * (1 - (0.0090 + max(-0.0062, 0.0042 * g("tip_angle"))) / 0.0482) + 0.35 * (self.tip_r - 0.0106)])
        self.tip[2] = max(self.tip[2], self.nose_z - 0.0085 + self.tip_r)
        self.wing_r = 0.0068 * (1 + 0.12 * g("tip_size") + 0.17 * g("nostril_flare"))
        self.wing = np.array([0.0126 * (1 + 0.24 * g("nose_width") + 0.08 * g("nostril_flare")), self.lip_y - 0.0022 + 0.05 * out, self.nose_z + 0.0062])
        self.nasion = np.array([0.0, 0.0815 + 0.0042 * g("bridge_height"), 0.004])

        # Jaw and chin.
        self.chin_y = 0.0865 + 0.0070 * g("chin_out")
        self.corner = np.array([0.0465 * (1 + 0.150 * g("jaw_width")) + 0.15 * (self.wide - 0.0765), 0.001, -L * (0.63 + 0.080 * g("jaw_drop"))])
        self.mouth_w = min(0.0250 * (1 + 0.19 * g("mouth_width")), 0.66 * self.corner[0])
        self.lip_up = min(0.0076 * max(0.20, 1 + 0.48 * g("upper_lip")), max(0.0012, 0.80 * (self.nose_z - self.mouth_z - 0.0085)))
        self.lip_low = min(0.0090 * max(0.20, 1 + 0.45 * g("lower_lip")), 0.72 * (self.mouth_z - self.crease_z))
        self.ear_z = -0.014 + 0.005 * g("ear_height")
        self.ear_size = max(0.6, 1 + 0.21 * g("ear_size"))
        self.neck_r = 0.0470 * (1 + 0.130 * g("neck_width"))
        self._solids = _Solids()
        self._solve_mesh()

    # --- shape ------------------------------------------------------------------------------

    def field(self, p: np.ndarray) -> np.ndarray:
        """Signed distance (nearly) from the skin, negative inside. The two sides are the
        same here; :meth:`askew` tells them apart later."""
        g, L, mz = self.v.__getitem__, self.long, self.mouth_z
        p = np.array(p, float)
        p[:, 0] = np.sqrt(p[:, 0] ** 2 + 1e-8)
        ball, limb = self._solids.at(p)
        # Skull.
        mid, deep = (0.086 + self.back) / 2, (0.086 - self.back) / 2
        f = ball((0, mid, 0.033), (self.wide, deep, self.crown - 0.033))
        slope = g("forehead_slope")
        f = _join(f, ball((0, 0.044 - 0.0045 * slope, 0.050), (0.057 * (1 + 0.08 * g("forehead_width")), 0.0405 - 0.0015 * slope, 0.036)), 0.030)
        f = _join(f, ball((0, -0.052, -0.006), (0.056, 0.047 + 0.005 * g("nape"), 0.046)), 0.030)
        # The face under it, down to a jaw.
        f = _join(f, ball((0, 0.020, -0.46 * L), (0.77 * self.wide, 0.058, 0.60 * L)), 0.026)
        edge = g("jaw_edge")
        jaw = limb(self.corner, (0.0150 * max(0.3, 1 + 0.40 * g("chin_width")), self.chin_y - 0.021, -L + 0.0125), 0.0125, 0.0112)
        jaw = _join(jaw, limb(self.corner, (0.77 * self.wide, -0.004, -0.022), 0.0125, 0.0120), 0.012)
        f = _join(f, jaw, 0.026 - 0.006 * edge)
        f = _join(f, ball((0, 0.028, -L + 0.036), (0.86 * self.corner[0], 0.050, 0.031)), 0.018)
        # Cheekbone, cheek.
        bone = (0.0435 * (1 + 0.085 * g("cheekbone_width")) + 0.0018 * g("cheekbone_out"), 0.0430 + 0.0032 * g("cheekbone_out"),
                -0.0210 + 0.0045 * g("cheekbone_height") - 0.4 * (self.ball - 0.015))
        f = _join(f, ball(bone, (0.0175, 0.0190, 0.0115)), 0.018)
        arch = (0.905 * self.wide * (1 + 0.060 * g("cheekbone_width")) - 0.0085, 0.006, bone[2] + 0.007)
        f = _join(f, limb((bone[0] + 0.0060, bone[1] - 0.004, bone[2] + 0.001), arch, 0.0088 + 0.0008 * g("cheekbone_out"), 0.0080), 0.016)
        full = g("cheek_full")
        f = _join(f, ball((0.0285 + 0.0055 * full, 0.0455 + 0.0010 * full, 0.52 * self.nose_z + 0.48 * mz - 0.001 - 0.002 * full), np.full(3, 0.0215 * (1 + 0.16 * full))), 0.026)
        if full < 0:
            f = _carve(f, ball((0.0660, 0.0560, mz + 0.006), (0.0190, 0.0230, 0.0220)) + 0.0035 * (2 + full), 0.020)
        f = _carve(f, ball((self.wide + 0.0205 + 0.0022 * g("forehead_width"), 0.046, 0.022), (0.0230, 0.030, 0.030)), 0.016)      # temples
        # Mouth: a barrel of teeth behind the lips; chin; the fold between.
        f = _join(f, ball((0, self.lip_y - 0.0265, mz + 0.0025), (0.0300 * (1 + 0.07 * g("mouth_width")), 0.0280, 0.0235)), 0.016)
        chin = (0, self.chin_y - 0.0135, -L + 0.0138 + 0.0010 * g("chin_height"))
        f = _join(f, ball(chin, (0.0170 * max(0.4, 1 + 0.30 * g("chin_width")), 0.0135, 0.0136 + 0.0014 * g("chin_height"))), 0.014)
        f = _carve(f, ball((0, max(self.lip_y, self.chin_y) + 0.0045, self.crease_z), (0.0190, 0.0085, 0.0050)), 0.009)
        if g("chin_cleft") > 0:
            f = _carve(f, limb((0, self.chin_y + 0.0030, -L + 0.018), (0, self.chin_y + 0.0020, -L + 0.006), 0.0032, 0.0032) + 0.003 * (1 - g("chin_cleft")), 0.004)
        if g("jowls") > 0:
            f = _join(f, ball((0.0360, 0.0410, -L + 0.0150 - 0.0030 * g("jowls")), np.full(3, 0.0112 + 0.0045 * g("jowls"))), 0.014)
        # Neck.
        r = self.neck_r
        f = _join(f, limb((0, -0.0160, -0.045), (0, -0.0110, -L - 0.100), r, 1.03 * r), 0.018)
        if g("double_chin") > 0:
            f = _join(f, ball((0, 0.030, -L + 0.004 - 0.0070 * g("double_chin")), (0.038, 0.036, 0.013 + 0.004 * g("double_chin"))), 0.018)
        if g("neck_apple") > 0:
            f = _join(f, ball((0, r - 0.0165, -L - 0.022), np.array([0.008, 0.007, 0.010]) * (0.8 + 0.2 * g("neck_apple"))), 0.010)
        # Brow, then the sockets under it.
        ridge = max(0.0030, 0.0062 + 0.0021 * g("brow_ridge"))
        z = self.brow_z - 0.0012
        f = _join(f, limb((0.0090, 0.0805 + 0.0022 * g("brow_ridge"), z), (self.eye[0] + 0.0130, 0.0635 + 0.0018 * g("brow_ridge"), z - 0.001), ridge, 0.9 * ridge), 0.014)
        hollow = 1 + 0.10 * g("eye_depth")
        f = _carve(f, ball((self.eye[0], 0.0860, -0.001), (1.22 * self.ball + 0.002, 0.0150 * hollow, 0.95 * self.ball + 0.0005)), 0.012)
        f = _join(f, ball(self.eye, np.full(3, 1.13 * self.ball)), 0.0060)
        if g("eye_bags") > 0:
            f = _join(f, ball((self.eye[0], 0.0640, -self.open_low - 0.0085), (0.0135, 0.0085 + 0.0010 * g("eye_bags"), 0.0045 + 0.0011 * g("eye_bags"))), 0.005)
        full = g("cheek_full")
        if full < 0:                                                                   # gaunt: a hollow under the cheekbone
            d = p - (0.0500, 0.0, 0.42 * self.nose_z + 0.58 * mz)
            f = f - 0.0029 * full * np.exp(-((d[:, 0] / 0.0135) ** 2) - (d[:, 2] / 0.0165) ** 2) * _soft(p[:, 1], 0.015, 0.045)
        # Nose: it stands on the upper jaw as a pyramid; then a bridge in two lengths, a tip, two wings.
        f = _join(f, ball((0, self.lip_y - 0.0330, self.nose_z + 0.0030), (0.0330, 0.0280, 0.0190)), 0.014)
        flank = 1 + 0.14 * g("nose_width") + 0.08 * g("bridge_width")
        f = _join(f, limb((0, self.nasion[1] - 0.0115, 0.0), (0, self.lip_y - 0.0135, self.nose_z + 0.0115), 0.0092 * flank, 0.0158 * flank), 0.010)
        rb = 0.0076 * (1 + 0.20 * g("bridge_width"))
        a, b = self.nasion - (0, rb, 0), self.tip - (0, self.tip_r, 0)
        hump = (a + b) / 2 + (0, 0.0015 + 0.0034 * g("nose_hump"), 0.003)
        nose = _join(limb(a, hump, rb, 1.02 * rb), limb(hump, b, 1.02 * rb, 0.80 * self.tip_r), 0.006)
        nose = _join(nose, ball(b, (1.05 * self.tip_r, self.tip_r, 0.95 * self.tip_r)), 0.004)
        nose = _join(nose, limb(b, (0, self.lip_y - 0.004, self.nose_z + 0.004), 0.62 * self.tip_r, 0.0045), 0.004)
        f = _join(f, nose, 0.0085)
        f = _join(f, ball(self.wing, (self.wing_r, 1.45 * self.wing_r, 1.05 * self.wing_r)), 0.0028)
        # The groove over the lip, and the fold from wing to mouth corner.
        deep = 0.0010 + 0.0008 * g("philtrum")
        if deep > 0:
            f = _carve(f, limb((0, self.lip_y + 0.0040 - deep, self.nose_z - 0.003), (0, self.lip_y + 0.0052 - deep, mz + self.lip_up), 0.0030, 0.0030), 0.004)
        fold = g("cheek_fold")
        if fold > 0:
            f = self._fold(p, f, fold)
        return f

    def _fold(self, p, f, much):
        a = np.array([self.wing[0] + self.wing_r + 0.0020, self.lip_y - 0.002, self.nose_z + 0.008])
        b = np.array([self.mouth_w + 0.0085, self.lip_y - 0.0125, self.mouth_z - 0.002])
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
        near = p - a - t[:, None] * ab
        d = np.hypot(near[:, 0], near[:, 2])
        # A crease, and the cheek hanging a little over it.
        out = np.array([ab[2], -ab[0]]) / -math.hypot(ab[0], ab[2])
        over = np.hypot(near[:, 0] - 0.0070 * out[0], near[:, 2] - 0.0070 * out[1])
        shape = 0.0026 * np.exp(-((d / 0.0045) ** 2)) - 0.0013 * np.exp(-((over / 0.0060) ** 2))
        return f + much * shape * _soft(p[:, 1], 0.03, 0.06) * np.sin(math.pi * np.clip(0.1 + 0.85 * t, 0, 1))

    def cast(self, points, toward, offset=0.0, steps: int = 26, start: float | None = None):
        """Where the lines through ``points`` along ``toward`` meet the skin (or the shell
        ``offset`` metres outside it), coming from outside."""
        points, toward = np.asarray(points, float).reshape(-1, 3), np.asarray(toward, float).reshape(-1, 3)
        toward = toward / np.linalg.norm(toward, axis=1, keepdims=True)
        t = np.full(len(points), 0.075) if start is None else np.full(len(points), float(start))
        offset = np.broadcast_to(np.asarray(offset, float), len(points))
        left = np.arange(len(points))                      # those still on their way
        for _ in range(steps):
            off = self.field(points[left] + t[left, None] * toward[left]) - offset[left]
            t[left] = np.maximum(t[left] + np.where(off > 0, -0.94, -0.5) * off, -0.13)
            left = left[np.abs(off) > 2e-5]
            if not len(left):
                break
        return points + t[:, None] * toward

    # --- the plan laid on it ----------------------------------------------------------------------

    def _wanted(self):
        """Where each vertex is wanted (its place in the front view, or its bearing) and
        the direction to look for the skin in. Rows by half-columns, right side."""
        L, mz, nz, cz = self.long, self.mouth_z, self.nose_z, self.crease_z
        ex, w = self.eye[0], self.eye_w
        want, look = np.zeros((ROWS, HALF + 1, 3)), np.zeros((ROWS, HALF + 1, 3))
        even = np.radians(np.arange(HALF + 1) * 180.0 / HALF)
        front_az = np.radians([0, 4.5, 9, 13, 17.5, 22.5, 28.5, 35, 43])
        bearing = np.concatenate([front_az, SIDE_AZIMUTH])
        axis = -0.005

        # Crown: along spokes from the middle of the skull.
        core = np.array([0.0, (0.086 + self.back) / 2, 0.033])
        for i, (climb, spread_) in enumerate(((90, 1.0), (75, 1.0), (60, 0.8), (46, 0.45), (33, 0.15))):
            az = bearing + (even - bearing) * spread_
            up = math.radians(climb)
            look[i] = np.stack([np.sin(az) * math.cos(up), np.cos(az) * math.cos(up), np.full(HALF + 1, math.sin(up))], axis=1)
            want[i] = core + 0.085 * look[i]

        # The face: (x, z) in the front view for columns 0 to 8.
        xi, xo = max(ex - w - 0.0056, 0.0062), min(ex + w + 0.0080, 0.85 * self.wide)
        top = min(self.open_up + 0.0078, self.brow_z - 0.0028)
        low = -(self.open_low + 0.0125 + 0.0008 * max(0.0, self.v["eye_bags"]))
        eye_x = xi + (xo - xi) * np.array([0, 0.25, 0.5, 0.75, 1.0])
        nose_x = xi * np.array([0, 0.26, 0.52, 0.77])
        arch = np.array([0.66, 0.94, 1.0, 0.94, 0.66])
        wing, wr = self.wing[0], self.wing_r
        rim = self.mouth_w + 0.0085
        gx = self.corner[0]
        jaw_low = self.corner[2] - 0.0125
        jaw_z = lambda x: -L + (jaw_low + L) * np.clip(np.abs(x) / gx, 0, 1) ** 2.3        # noqa: E731
        line = lambda a, b, n: a + (b - a) * np.linspace(0, 1, n + 1)[1:]                 # noqa: E731
        face = {
            5: (np.array([0, .0068, .0136, .0204, .0270, .0338, .0405, .0465, .0520]), np.full(9, 0.064) - 0.004 * np.linspace(0, 1, 9) ** 2),
            6: (np.array([0, .0060, .0120, .0180, .0245, .0315, .0390, .0460, .0525]), np.linspace(self.brow_z + 0.0175, self.brow_z + 0.0145, 9)),
            7: (np.r_[nose_x * 1.1, xi * 1.12, eye_x[1:]], self.brow_z + np.array([-0.004, -0.003, -0.002, -0.0005, 0.0, 0.001, 0.0015, 0.0005, -0.002])),
            8: (np.r_[nose_x, eye_x], np.r_[np.array([0.62, 0.62, 0.64, 0.66]) * top, arch * top]),
            9: (np.r_[nose_x * 0.95, eye_x[0] * 0.98, eye_x[1:]], np.r_[np.full(4, 0.24 * top), arch * 0.5 * top]),
            10: (np.r_[nose_x * 0.95, eye_x[0] * 0.97, eye_x[1:]], np.r_[np.full(4, -0.18 * top), np.zeros(5)]),
            11: (np.r_[nose_x, eye_x], np.r_[np.full(4, 0.55 * low), arch * 0.5 * low]),
            12: (np.r_[np.array([0, 0.29, 0.58, 0.84]) * (xi + 0.0012), xi + 0.0022, eye_x[1:]], np.r_[np.full(4, 0.95 * low), arch * low]),
        }
        tz, tr = self.tip[2], self.tip_r
        cheek = lambda x4, z4, x8, z8: (line(x4, x8, 4), line(z4, z8, 4))                 # noqa: E731
        c8 = min(xo + 0.0010, 0.80 * self.wide)
        x13 = min(wing + wr + 0.0035, eye_x[0] + 0.62 * (eye_x[1] - eye_x[0]))
        x, z = cheek(x13, 0.5 * (low + tz) - 0.001, c8, 0.42 * low + 0.58 * tz + 0.0015)
        face[13] = (np.r_[0, 0.0042, 0.0084, min(wing * 1.02, x13 - 0.0035), x13, x], np.r_[np.full(4, 0.5 * (0.95 * low + tz + 0.5 * tr)), 0.5 * (low + tz) - 0.001, z])
        x4 = wing + wr + 0.0014
        x, z = cheek(x4, self.wing[2] + 0.001, c8, nz + 0.0110)
        face[14] = (np.r_[0, 0.48 * tr, 0.80 * tr + 0.35 * max(0.0, wing - 0.75 * wr - 0.80 * tr), wing + 0.45 * wr, x4, x], np.r_[tz + 0.25 * tr, tz + 0.25 * tr, tz + 0.10 * tr, self.wing[2] + 0.0014, self.wing[2] + 0.001, z])
        x4 = wing + wr + 0.0018
        n1 = min(0.42 * tr, 0.36 * (wing + 0.40 * wr))
        x, z = cheek(x4, nz - 0.0005, c8 - 0.0008, nz + 0.0020)
        face[15] = (np.r_[0, n1, n1 + 0.44 * (wing + 0.40 * wr - n1), wing + 0.40 * wr, x4, x],
                    np.r_[tz - 0.72 * tr, tz - 0.70 * tr, nz + 0.0012, nz + 0.0010, nz + 0.0005, z])
        up4 = nz + 0.42 * (mz - nz)
        x, z = cheek(0.90 * rim, up4, c8 - 0.0018, nz - 0.0070)
        face[16] = (np.r_[0, 0.0045, 0.0100, 0.0170 * rim / 0.0335, 0.90 * rim, x], np.r_[nz - 0.0020, nz - 0.0020, nz - 0.0022, nz + 0.16 * (mz - nz) - 0.002, up4, z])
        x, z = cheek(rim, mz, min(c8 - 0.0028, gx + 0.0060), 0.60 * mz + 0.40 * nz)
        face[17] = (np.r_[rim * np.array([0, 0.25, 0.5, 0.75]), rim, x], np.r_[np.full(5, mz), z])
        jx = min(0.0520, gx + 0.0030)
        x, z = cheek(0.84 * rim, 0.35 * mz + 0.65 * cz, jx, 0.5 * (mz + cz) + 0.0055)
        face[18] = (np.r_[rim * np.array([0, 0.22, 0.44, 0.65]), 0.84 * rim, x], np.r_[cz, cz, cz + 0.0004, cz + 0.0014, 0.35 * mz + 0.65 * cz, z])
        cw = min(max(0.6, 1 + 0.16 * self.v["chin_width"]), 0.72 * jx / 0.0270)
        across = np.array([0, 0.0062, 0.0124, 0.0186]) * cw
        x4 = 0.0270 * cw
        front = -L + 0.45 * (cz + L)
        x, z = cheek(x4, front + 0.0018, 0.96 * jx, 0.45 * jaw_z(0.96 * jx) + 0.55 * (0.5 * (mz + cz) + 0.0055))
        face[19] = (np.r_[across, x4, x], np.r_[np.full(3, front), front + 0.0006, front + 0.0018, z])
        xs = np.r_[across * 0.95, line(0.95 * across[3], 0.93 * jx, 5)]
        face[20] = (xs, jaw_z(xs) + 0.0016)
        face[21] = (xs * 0.92, jaw_z(xs * 0.92) + np.linspace(-0.0015, -0.012, 9))

        # Nor do columns: each stands at least a little outside the last.
        for i in range(12, 22):
            x = face[i][0]
            for c in range(2 if i in (13, 14, 15) else 5, 9):
                x[c] = max(x[c], x[c - 1] + 0.0032)
        # Rows never cross, however short the nose or large the eye: between two that are fixed,
        # the rest share the room there is.
        for first, last, columns in ((5, 8, range(9)), (8, 14, range(4)), (12, 16, range(4, 9)), (16, 20, range(5, 9))):
            for c in columns:
                z = np.array([face[i][1][c] for i in range(first, last + 1)])
                gaps = np.maximum(z[:-1] - z[1:], 0.14 * (z[0] - z[-1]) / (last - first) * 2)
                z = z[0] - (z[0] - z[-1]) * np.concatenate([[0.0], np.cumsum(gaps)]) / gaps.sum()
                for i, value in zip(range(first, last + 1), z):
                    face[i][1][c] = value
        turned = np.radians([0, 0, 0, 0, 3, 8, 15, 26, 40])
        # A hooked tip hangs lower than the lip begins: look up under it.
        ball = np.array([self.tip[1] - tr - self.lip_y + 0.002, tz - nz + 0.002])
        hang = max(0.0, math.degrees(math.asin(min(0.97, 1.03 * tr / np.linalg.norm(ball))) - math.atan2(ball[1], ball[0])))
        tilt = {5: 14, 6: 6, 14: 4, 15: -max(42.0, hang + 12), 16: -(12 + hang), 20: -40, 21: -78}
        side_tilt = {5: 22, 6: 16, 7: 10, 8: 6, 20: -20, 21: -35}
        ear, reach = self.ear_z, 0.0235 * self.ear_size
        side = {5: 0.064, 6: 0.053, 7: 0.043, 8: 0.5 * (0.043 + ear + reach) + 0.003, 10: ear + reach, 12: ear, 14: ear - 0.95 * reach, 20: jaw_low - 0.001, 21: jaw_low - 0.014}
        back = {5: 0.058, 6: 0.046, 7: 0.036, 8: 0.026, 10: 0.006, 12: -0.012, 14: -0.030, 20: jaw_low + 0.010, 21: jaw_low - 0.004}
        for table in (side, back):
            for i in (9, 11, 13):
                table[i] = (table[i - 1] + table[i + 1]) / 2
            for i, share in ((15, 0.20), (16, 0.38), (17, 0.54), (18, 0.70), (19, 0.86)):
                table[i] = table[14] + (table[20] - table[14]) * share
        depth = np.interp(np.arange(ROWS), [5, 7, 12, 14, 15, 16, 20, 21], [0.082, 0.086, 0.086, 0.106, 0.095, 0.090, 0.078, 0.052])
        for i, (x, z) in face.items():
            want[i, :9] = np.stack([x, depth[i] * np.sqrt(np.clip(1 - (x / 0.076) ** 2, 0.05, 1)), z], axis=1)
            first = tilt.get(i, 0.0) * (np.array([1, 1, 1, 0.6, 0, 0, 0, 0, 0]) if i in (14, 15, 16) else 1.0)        # only under the nose
            ahead = np.radians(first + (side_tilt.get(i, 0.0) - first) * _soft(np.arange(9), 4, 10))
            look[i, :9] = np.stack([np.sin(turned) * np.cos(ahead), np.cos(turned) * np.cos(ahead), np.sin(ahead)], axis=1)
            az = SIDE_AZIMUTH
            zs = np.interp(np.arange(9, 17), [8, 10, 11, 12, 16], [z[8], 0.10 * z[8] + 0.90 * side[i], side[i], 0.93 * side[i] + 0.07 * back[i], back[i]])
            if i in (10, 11, 13, 14):                                              # the ear's root is an oval
                zs[[1, 3]] += 0.26 * (ear - zs[2])
            lean = math.radians(side_tilt.get(i, 0.0))
            look[i, 9:] = np.stack([np.sin(az) * math.cos(lean), np.cos(az) * math.cos(lean), np.full(8, math.sin(lean))], axis=1)
            want[i, 9:] = np.stack([0.070 * np.sin(az), axis + 0.070 * np.cos(az), zs], axis=1)
        # The neck.
        for i, (front, behind, share, dip) in {22: (-L - 0.012, jaw_low - 0.022, 0.6, -30), 23: (-L - 0.045, -L - 0.040, 1.0, 0),
                                               24: (-L - 0.092, -L - 0.082, 1.0, 0)}.items():
            az = bearing + (even - bearing) * share
            lean = np.radians(dip * _soft(np.cos(az), 0.2, 1.0))
            look[i] = np.stack([np.sin(az) * np.cos(lean), np.cos(az) * np.cos(lean), np.sin(lean)], axis=1)
            zs = front + (behind - front) * _soft(np.arange(HALF + 1), 0, 13)
            want[i] = np.stack([0.05 * np.sin(az), -0.012 + 0.05 * np.cos(az), zs], axis=1)
        return want, look

    def _solve_mesh(self) -> None:
        want, look = self._wanted()
        self._look = look
        at = self.cast(want, look).reshape(want.shape)
        # The column behind the face stands between its neighbours, wherever the face ends.
        edge = np.arctan2(at[5:22, 8, 0], at[5:22, 8, 1] + 0.005)
        az = edge + 0.42 * (SIDE_AZIMUTH[1] - edge)
        flat = np.hypot(look[5:22, 9, 0], look[5:22, 9, 1])
        look[5:22, 9, 0], look[5:22, 9, 1] = np.sin(az) * flat, np.cos(az) * flat
        want[5:22, 9, 0], want[5:22, 9, 1] = 0.070 * np.sin(az), -0.005 + 0.070 * np.cos(az)
        # Again with the depth now known: in front to land where the front view wants a point,
        # at the sides to land at the height it was wanted at.
        seen = want[5:22].copy()
        at[5:22, 9] = want[5:22, 9]
        for _ in range(2):
            seen[:, :9, 1] = at[5:22, :9, 1]
            seen[:, 9:, :2] = at[5:22, 9:, :2]
            at[5:22] = self.cast(seen, look[5:22], start=0.03).reshape(seen.shape)
        self._under_nose(at, look)
        self.right = self._relax(at, look)
        # Nostrils: one vertex each, pressed up into the nose.
        self.right[15, 2] += np.array([0.0, -0.0008, 0.0020]) * (0.8 + 0.2 * self.v["nostril_flare"])
        self.right[:, 0, 0] = self.right[:, HALF, 0] = 0.0
        self.right[0] = (0.0, self.right[0, 0, 1], self.right[0, 0, 2])

    def _under_nose(self, at: np.ndarray, look: np.ndarray) -> None:
        """The underside of the nose is out of sight from the front, and further out of sight
        the lower its tip hangs. So it is found from below: the bottom of the tip, the
        nostrils, and the line where the nose meets the lip."""
        tip, r = self.tip, self.tip_r
        x = at[15, :3, 0]
        middle = self.lip_y + 0.40 * (tip[1] - self.lip_y)
        start = np.array([[0.0, tip[1] - r, tip[2]], [x[1], tip[1] - 1.05 * r, tip[2]], [x[2], middle, self.nose_z + 0.004]])
        down = np.array([[0.0, 0.42, -0.91], [0.10, 0.36, -0.93], [0.16, 0.20, -0.97]])
        at[15, :3] = self.cast(start, down, start=1.15 * r)
        roof = self.nose_z + 0.001
        if at[15, 2, 2] > roof:                                       # beside a thin tip there may be only air
            at[15, 2] = start[2] + down[2] * (roof - start[2, 2]) / down[2, 2]
        look[15, :3] = down
        base = np.array([[0.0, self.lip_y, self.nose_z - 0.0020], [0.0045, self.lip_y, self.nose_z - 0.0020], [0.0100, self.lip_y - 0.001, self.nose_z - 0.0022]])
        out = np.tile([0.0, 0.84, -0.54], (3, 1))
        at[16, :3] = self.cast(base, out, start=0.002)
        look[16, :3] = out

    def _relax(self, at: np.ndarray, look: np.ndarray, turns: int = 4) -> np.ndarray:
        """Even out the mesh over the surface where no feature pins it: each free point goes
        some way to the middle of its neighbours and is set back on the skin."""
        free = np.zeros((ROWS, HALF + 1))
        free[13:20, 5:16], free[20, 4:16], free[21:23, 1:16] = 0.55, 0.25, 0.45
        free[17:19, 5], free[19, 1:5] = 0.45, 0.25
        free[12, 1:4], free[13, 1:5], free[9:12, 1:4] = 0.35, 0.35, 0.25
        free[5:7, 1:16], free[8:16, 13:16], free[9:13, 9] = 0.30, 0.40, 0.40
        free[13:15, 10:13] = 0.0                                                       # the ear's root
        i, c = np.nonzero(free)
        share = free[i, c][:, None]
        for _ in range(turns):
            middle = (at[i - 1, c] + at[i + 1, c] + at[i, c - 1] + at[i, c + 1]) / 4
            at[i, c] = self.cast(at[i, c] + share * (middle - at[i, c]), look[i, c], start=0.02)
        for row in range(15, 20):                                     # a long ear's root pushes the cheek's rows down
            at[row, 9:14, 2] = np.minimum(at[row, 9:14, 2], at[row - 1, 9:14, 2] - 0.0022)
            at[row, 9:14] = self.cast(at[row, 9:14], look[row, 9:14] * (1, 1, 0), start=0.02)
        return at

    def whole(self) -> np.ndarray:
        """Rows by columns all the way round: from the back, by the right, to the face."""
        left = self.right[:, 1:HALF] * (-1, 1, 1)
        return np.concatenate([self.right[:, ::-1], left], axis=1)

    @staticmethod
    def column(c: int, side: int = 1) -> int:
        """The mesh column of half-column ``c`` on the right (1) or left (-1)."""
        return (HALF - side * c) % COLS

    # --- lids, lips, ears: rings that grow from the holes, right side ---------------------------------

    EYE_EDGE = tuple([(10, 4), (9, 4), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8), (9, 8), (10, 8), (11, 8), (12, 8), (12, 7), (12, 6), (12, 5), (12, 4), (11, 4)])
    MOUTH_EDGE = tuple([(17, 4), (16, 4), (16, 3), (16, 2), (16, 1), (16, 0), (16, -1), (16, -2), (16, -3), (16, -4), (17, -4), (18, -4), (18, -3), (18, -2), (18, -1),
                        (18, 0), (18, 1), (18, 2), (18, 3), (18, 4)])
    EAR_EDGE = tuple([(12, 10), (11, 10), (10, 10), (10, 11), (10, 12), (11, 12), (12, 12), (13, 12), (14, 12), (14, 11), (14, 10), (13, 10)])

    def _edge(self, places) -> np.ndarray:
        return np.array([self.right[i, abs(c)] * (1 if c >= 0 else -1, 1, 1) for i, c in places])

    def _off_ball(self, p: np.ndarray, share: float) -> np.ndarray:
        """Push points out to at least ``share`` of the eyeball's radius from its middle."""
        d = p - self.eye
        far = np.linalg.norm(d, axis=1, keepdims=True)
        return self.eye + d * np.maximum(1.0, share * self.ball / np.maximum(far, 1e-9))

    def _on_ball(self, x, z, share: float) -> np.ndarray:
        """Points at (x, z) from the eye's middle, on a ball ``share`` times its size."""
        r = share * self.ball
        y = np.sqrt(np.maximum(r * r - x * x - z * z, (0.42 * r) ** 2))
        return self.eye + np.stack([x, y, z], axis=1)

    def opening(self, turn: np.ndarray, grow_x: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """The line of the lids at ``turn`` radians round the eye: pi the inner corner, 0 the outer."""
        g = self.v.__getitem__
        sharp = 1.12 - 0.16 * g("eye_round")
        s, c = np.sin(turn), np.cos(turn)
        high = np.where(s > 0, self.open_up, self.open_low) * np.sign(s) * np.abs(s) ** sharp
        skew = np.where(s > 0, -0.08, 0.10) * np.abs(s) * self.eye_w               # high point towards the nose, low point away from it
        tilt = math.radians(3.0 + 7.5 * g("eye_tilt"))
        x = grow_x * self.eye_w * c + skew
        duct = np.clip(-c, 0, 1) ** 6                                              # the inner corner runs on and dips
        x, high = x - 0.0011 * duct, high - 0.0007 * duct
        return x * math.cos(tilt) - high * math.sin(tilt), high * math.cos(tilt) + x * math.sin(tilt)

    def eye_rings(self) -> np.ndarray:
        """Six rings of 16 from the socket's edge to the inside of the lid."""
        g = self.v.__getitem__
        turn = math.pi - np.arange(16) * math.tau / 16
        s = np.sin(turn)
        upper = np.clip(s, 0, 1)
        edge = self._edge(self.EYE_EDGE)
        x, z = self.opening(turn)
        hood = 0.38 + 0.38 * np.clip(g("lid_heavy") / 1.4, -1, 0) + 0.62 * np.clip(g("lid_heavy") / 1.4, 0, 1)                    # 0 the whole lid shows, 1 the brow's skin lies on the lashes
        show = (0.0062 - 0.0052 * hood) * upper**0.7 + 0.0030 * np.clip(-s, 0, 1)
        cx, cz = self.opening(turn, 1.07)
        crease = self._on_ball(cx, cz + np.sign(s) * show, 1.135)
        crease = self._off_ball(crease - np.array([0.0, 0.0011, 0.0]), 1.10)
        # The soft skin between socket and crease: over the crease when it is heavy.
        half = 0.42 + 0.22 * hood * upper
        flat = edge + (crease - edge) * half[:, None]
        soft = self.cast(flat, np.tile([0.0, 1.0, 0.0], (16, 1)))
        soft[:, 1] += (0.0010 + 0.0028 * hood) * upper + 0.0006 * max(0.0, g("eye_bags")) * np.clip(-s, 0, 1)
        soft[:, 2] -= 0.0030 * hood * upper
        soft = self._off_ball(soft, 1.16)
        lash = self._on_ball(*self.opening(turn, 1.0), 1.10)
        nx, nz = self.opening(turn, 0.985)
        inner = self._on_ball(nx * 0.99, nz * 0.93, 1.02)
        tuck = self._on_ball(nx * 1.0, nz + np.sign(s) * 0.0022, 1.012)
        return np.array([edge, soft, crease, lash, inner, tuck])

    def _lip_lines(self, u: np.ndarray):
        """The parting line, and how far the red goes above and below it, at ``u`` (-1..1 across)."""
        g = self.v.__getitem__
        a = np.abs(u)
        part = self.mouth_z + 0.0036 * (0.35 + g("mouth_corners")) * a**2.0 - 0.0006 * np.exp(-((u / 0.18) ** 2)) + 0.0004
        swell = np.clip(1 - a**2.1, 0, 1) ** 0.75
        bow = 0.10 + 0.10 * np.clip(g("cupid_bow"), -1, 2)
        up = self.lip_up * swell * (1 + bow * (np.exp(-(((a - 0.26) / 0.17) ** 2)) - 1.25 * np.exp(-((u / 0.13) ** 2))))
        low = self.lip_low * np.clip(1 - a**2.6, 0, 1) ** 0.70
        return part, up, low

    def mouth_rings(self) -> np.ndarray:
        """Six rings of 20 from the edge of the hole to inside the lips."""
        g = self.v.__getitem__
        edge = self._edge(self.MOUTH_EDGE)
        across = ACROSS
        top = np.array([0, *[1] * 9, 0, *[-1] * 9])
        part, up, low = self._lip_lines(across)
        red = np.where(top > 0, up, -low)
        corner = (top == 0)
        x = across * self.mouth_w
        plump = np.clip(1 - np.abs(across) ** 2.2, 0, 1) ** 0.6
        lead = np.where(top > 0, 1, -1) * 0.0010 * g("overbite") * plump
        ahead = np.tile([0.0, 1.0, 0.0], (20, 1))
        flat = lambda px, pz: self.cast(np.stack([px, np.full(20, 0.08), pz], axis=1), ahead)   # noqa: E731
        around = part + red + top * 0.0030
        around = np.where(top > 0, np.minimum(around, edge[:, 2] - 0.0014), np.where(top < 0, np.maximum(around, edge[:, 2] + 0.0014), around))
        outside = flat(x * 1.02 + np.where(corner, np.sign(across) * 0.0042, np.sign(across) * 0.0022 * np.abs(across) ** 3), around)
        border = flat(x + np.where(corner, np.sign(across) * 0.0012, 0), part + red)
        border[:, 1] += 0.0007 * plump + lead
        size = np.where(top > 0, 0.0028 * (self.lip_up / 0.0076) ** 0.7, 0.0040 * (self.lip_low / 0.0090) ** 0.7)
        full = flat(x, part + 0.46 * red)
        full[:, 1] += size * plump + lead - 0.0003
        # Closed lips lap a little, the upper in front: lips that only touched would leave a bright thread of tooth between them.
        meet = flat(x * 0.995, part - np.where(top > 0, 0.00035, np.where(top < 0, -0.00015, 0.0)) * plump)
        meet[:, 1] += 0.0004 * plump + 0.6 * lead - 0.0014 - np.where(top < 0, 0.0005, 0.0) * plump
        inside = meet + np.stack([-0.06 * x, np.full(20, -0.0160), top * 0.0045], axis=1)
        return np.array([edge, outside, border, full, meet, inside])

    def ear_rings(self) -> np.ndarray:
        """The ear as :meth:`_ear` lays it, stood off a little more where the skull would swallow it."""
        for more in (0, 7, 14, 21, 28, 35):
            rings = self._ear(math.radians(more))
            if self.field(rings[2:4, 3:10].reshape(-1, 3)).min() > 0.0002:
                break
        return rings

    def _ear(self, more: float) -> np.ndarray:
        """Six rings of 12: the root, behind the shell, round its rim, and down into the bowl."""
        g = self.v.__getitem__
        edge = self._edge(self.EAR_EDGE)
        turn = np.arange(12) * math.tau / 12                 # 0 in front, a quarter at the top, half behind
        lies = edge[6] - edge[0]                             # how the skull runs under it
        stand = math.atan2(lies[0], -lies[1]) + math.radians(min(74.0, max(16.0, 36.0 + 16.0 * g("ear_out")))) + more
        lean = math.radians(9.0)
        aft = np.array([math.sin(stand), -math.cos(stand), 0.0])
        up = np.array([0.0, -math.sin(lean), math.cos(lean)])
        up = up - aft * (up @ aft)
        up /= np.linalg.norm(up)
        out = np.cross(up, aft)
        out = out if out[0] > 0 else -out
        root = edge[0] + 0.0010 * out
        width, tall = 0.0315 * self.ear_size, 0.0310 * self.ear_size
        s, c = np.sin(turn), np.cos(turn)
        a = 0.5 - 0.5 * np.sign(c) * np.abs(c) ** 0.85
        a = a * np.where(s < 0, 1 - 0.34 * np.abs(s) ** 1.3, 1 + 0.12 * s)
        b = s * np.where(s > 0, 1.0 + 0.30 * np.clip(g("ear_point"), 0, 2) * np.exp(-(((turn - 1.9) / 0.35) ** 2)), 0.92 + 0.13 * g("ear_lobe"))
        a = a + 0.10 * np.clip(g("ear_point"), 0, 2) * np.exp(-(((turn - 1.9) / 0.35) ** 2))
        place = lambda k, ca, cb, lift: root + ((ca + (a - ca) * k) * width)[:, None] * aft + ((cb + (b - cb) * k) * tall)[:, None] * up + np.asarray(lift)[..., None] * out  # noqa: E731
        front = ((1 + c) / 2) ** 2.2                       # the front edge stays on the cheek
        rings = [edge]
        for k, ca, cb, lift, stick in ((0.82, 0.45, 0.0, -0.0022, 0.95), (1.0, 0.45, 0.0, -0.0018, 0.90), (0.95, 0.45, 0.0, 0.0030, 0.80), (0.72, 0.47, 0.03, -0.0022, 0.62),
                                       (0.36, 0.34, -0.12, -0.0125, 0.15)):
            p = place(k, ca, cb, np.full(12, lift))
            hug = edge + (0.0018 * aft) * len(rings) + (0.0, 0.0009, 0.0014, 0.0010, -0.0030, -0.0060)[len(rings)] * out
            rings.append(p + (hug - p) * (front * stick)[:, None])
        rings[1] = rings[1] + (edge - rings[1]) * 0.35
        return np.array(rings)

    def over(self, bearing, climb, offset=0.0) -> np.ndarray:
        """Points on the skull seen from its middle, ``climb`` radians up: where a hat's crown goes."""
        bearing, climb = np.broadcast_arrays(np.atleast_1d(np.asarray(bearing, float)), np.atleast_1d(np.asarray(climb, float)))
        d = np.stack([np.sin(bearing) * np.cos(climb), np.cos(bearing) * np.cos(climb), np.sin(climb)], axis=1)
        return self.plan(self.cast(np.array([0.0, (0.086 + self.back) / 2, 0.033]) + 0.085 * d, d, offset))

    @property
    def middle(self) -> np.ndarray:
        """The middle of the skull, where :meth:`over` looks from."""
        return self.plan((0.0, (0.086 + self.back) / 2, 0.033))[0]

    # --- what makes the two sides differ --------------------------------------------------------------

    def askew(self, p) -> np.ndarray:
        """Bend the finished head: gentle everywhere, and level across an eye, so ball and lids go together."""
        p = np.array(p, float).reshape(-1, 3)
        g = self.v.__getitem__
        x, y, z = p.T
        ahead = _soft(y, 0.020, 0.060)
        side = np.tanh(x / 0.012)
        dx = 0.0055 * g("nose_crook") * np.exp(-(((z - self.tip[2] - 0.004) / 0.020) ** 2)) * np.exp(-((x / 0.022) ** 2)) * _soft(y, 0.070, 0.100)
        dx = dx + 0.0055 * g("jaw_crook") * _soft(-z, -self.nose_z, self.long) * ahead
        dz = 0.0026 * g("mouth_crook") * np.tanh(x / 0.020) * np.exp(-(((z - self.mouth_z) / 0.016) ** 2)) * ahead
        dz = dz + 0.0034 * g("brow_crook") * side * _soft(z, self.open_up + 0.004, self.brow_z) * (1 - _soft(z, 0.045, 0.075)) * ahead
        off = np.hypot(np.abs(x) - self.eye[0], z)
        dz = dz + 0.0026 * g("eye_crook") * np.sign(x) * (1 - _soft(off, 1.25 * self.ball, 1.25 * self.ball + 0.016)) * ahead
        return np.stack([x + dx, y, z + dz], axis=1)

    def plan(self, p) -> np.ndarray:
        """From the head's own measurements to where it sits on a figure's plan."""
        return self.askew(p) + (0.0, FORWARD_BY, CHIN + self.long)

    def near(self, p) -> np.ndarray:
        """How far points of the plan are from the skin: :meth:`field` from a figure's side. What is askew is left out."""
        return self.field(np.asarray(p, float).reshape(-1, 3) - (0.0, FORWARD_BY, CHIN + self.long))

    # --- questions a figure asks of it, in the plan's measurements ---------------------------------------

    def spot(self, name: str, side: int = 1) -> np.ndarray:
        """Where a feature is (``side`` -1 for the left): what paint, joints, a beard and a hat are placed by."""
        up, low = self.opening(np.array([math.pi / 2]))[1][0], self.opening(np.array([-math.pi / 2]))[1][0]
        lid = lambda z: self._on_ball(np.zeros(1), np.array([z]), 1.10)[0]                    # noqa: E731
        i = {"cheek": (15, 6), "temple": (7, 8), "nape": (16, 16), "crown": (0, 0), "forehead": (5, 0), "crow": (10, 8), "nostril": (15, 2)}
        spots = {
            "eye": self.eye, "lid": lid(up), "lid_low": lid(low), "brow": (0.0420, 0.0720, self.brow_z), "nose": self.tip, "wing": self.wing,
            "nose_base": (0, self.lip_y, self.nose_z), "mouth": (0, self.lip_y, self.mouth_z), "mouth_corner": (self.mouth_w, self.lip_y - 0.012, self.mouth_z),
            "chin": (0, self.chin_y, -self.long + 0.014), "under_chin": (0, self.chin_y - 0.02, -self.long), "jaw": (0, -0.006, -0.030),
            "jaw_corner": self.corner, "ear": (self.wide - 0.004, -0.018, self.ear_z),
        }
        ahead = lambda px, pz: self.cast(np.array([[px, 0.08, pz]]), np.array([[0.0, 1.0, 0.0]]))[0]                    # noqa: E731
        lips = {"corner": (4, 0), "lip_up": (3, 5), "lip_low": (3, 15)}                        # a ring of the mouth, and a place round it
        if name in lips:
            spots[name] = self.mouth_rings()[lips[name]]
        elif name in ("apple", "apple_up"):                                                    # of the cheek, and which way it rises
            spots[name] = ahead(1.26 * self.eye[0], 0.62 * self.nose_z + (0.012 if name == "apple_up" else 0.0))
        elif name == "brow_up":
            spots[name] = ahead(0.0420, self.brow_z + 0.018) + np.subtract(spots["brow"], ahead(0.0420, self.brow_z))
        return self.plan((self.right[i[name]] if name in i else np.asarray(spots[name], float)) * (side, 1, 1))[0]

    def front(self, x, z, offset=0.0) -> np.ndarray:
        """Points on the face at (x, z) of the plan, ``offset`` metres proud of it."""
        x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)))
        p = np.stack([x, np.full(len(x), 0.08), z - CHIN - self.long], axis=1)
        return self.plan(self.cast(p, np.tile([0.0, 1.0, 0.0], (len(p), 1)), offset))

    def round(self, bearing, z, offset=0.0) -> np.ndarray:
        """Points round the head at ``bearing`` radians from straight ahead and height ``z`` of the plan."""
        bearing, z = np.broadcast_arrays(np.atleast_1d(np.asarray(bearing, float)), np.atleast_1d(np.asarray(z, float)))
        d = np.stack([np.sin(bearing), np.cos(bearing), np.zeros(len(z))], axis=1)
        return self.plan(self.cast(0.07 * d + np.stack([np.zeros(len(z)), np.full(len(z), -0.005), z - CHIN - self.long], axis=1), d, offset))

    def faults(self) -> list[str]:
        """What is wrong with this head: skin turned in on itself, or an eye coming through
        its lids. Read by the tests over hundreds of strangers."""
        out = []
        look = self._look
        holes = {(i, c) for (r0, r1), (c0, c1) in (EYE_HOLE, MOUTH_HOLE, EAR_HOLE) for i in range(r0, r1) for c in range(c0, c1)}
        r = self.right
        for i in range(ROWS - 1):
            for c in range(HALF):
                if (i, c) in holes:
                    continue
                quad = [r[i, c], r[i, c + 1], r[i + 1, c + 1], r[i + 1, c]]
                toward = look[i, c] + look[i, c + 1] + look[i + 1, c + 1] + look[i + 1, c]
                for a, b, d in ((0, 1, 2), (0, 2, 3)):
                    n = np.cross(quad[b] - quad[a], quad[d] - quad[a])
                    size = np.linalg.norm(n)
                    if size > 1e-9 and n @ toward < -0.10 * size * np.linalg.norm(toward):
                        out.append(f"skin folds at row {i}, column {c}")
        for name, rings in (("lids", self.eye_rings()[:4]), ("mouth", self.mouth_rings()[:4])):
            after = np.roll(rings, -1, axis=1)
            u, v = after[:-1] - rings[:-1], rings[1:] - rings[:-1]
            n = np.cross(u, v) + np.cross(after[1:] - rings[1:], after[1:] - after[:-1])
            n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
            for k, row in enumerate(n):
                turned = np.einsum("ij,ij->i", row, np.roll(row, -1, axis=0))
                if turned.min() < -0.5:
                    out.append(f"{name} fold at ring {k}, place {int(turned.argmin())}")
        if self.field(self.ear_rings()[2:4, 3:10].reshape(-1, 3)).min() < -0.0005:
            out.append("the ear sinks into the head")
        lids = self.eye_rings()[1:5]
        for rings in (lids, (lids + np.roll(lids, -1, axis=1)) / 2, (lids[1:] + lids[:-1]) / 2):
            near = np.linalg.norm(rings - self.eye, axis=2).min() / self.ball
            if near < 1.0:
                out.append(f"the eye comes through its lid ({near:.3f})")
        return list(dict.fromkeys(out))

    # --- into a form ------------------------------------------------------------------------------------------

    def lay(self, form: Form, detail: int = 0, *, density: float = 1.7, first_row: int = 0, iris: str = "eye") -> None:
        """Add the head to ``form``: skin, lids, lips, the inside of the mouth, ears and eyes.
        ``first_row`` leaves out what hair or a hat covers. ``iris`` is the middle of the eye's region, for a model shown without its paint."""
        step = 1 + detail
        rows = self.whole()
        flat = self.plan(rows).reshape(rows.shape)
        shares = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=2).max(axis=1))])
        holes = set()
        for (r0, r1), (c0, c1) in (EYE_HOLE, MOUTH_HOLE, EAR_HOLE):
            for i in range(r0 // step, r1 // step):
                for c in range(c0 // step, c1 // step):
                    holes |= {(i, HALF // step - 1 - c), (i, HALF // step + c)}
        start = first_row // step

        skin = form.grid("head", flat[first_row::step, ::step], region=lambda i, j: None if (i + start, j) in holes else "skin", wrap=True, density=density, flip=True,
                         stations=((shares - shares[first_row]) / (shares[-1] - shares[first_row]))[first_row::step])
        find = lambda i, c, side: int(skin.ids[(i - first_row) // step, self.column(c, side) // step])     # noqa: E731
        eyes, ears, mouth = self.eye_rings(), self.ear_rings(), self.mouth_rings()
        keep = slice(None) if detail == 0 else [0, 2, 3, 5]
        for tag, side in ((".R", 1), (".L", -1)):
            m = np.array([side, 1, 1])
            put = lambda rings: self.plan(rings * m).reshape(rings.shape)                                    # noqa: E731
            edge = [find(i, c, side) for i, c in self.EYE_EDGE[::step]]
            lids = form.grid(f"lids{tag}", put(eyes)[keep, ::step], region="skin", wrap=True, first=edge, chart="lids", flip=side < 0, density=density)
            # The lid is folded under the brow and ends in a rim. Shaded by its own surface it would bring
            # the fold's darkness down with it, so it is shaded as the ball it covers.
            crease, lash = (lids.ring(k) for k in ((2, 3) if detail == 0 else (1, 2)))
            form.harden(lash)
            ball = self.plan(self.eye * m)[0]
            form.look([*lids.ring(0), *(lids.ring(1) if detail == 0 else ()), *crease, *lash], {v: form.points[v] - ball for v in (*crease, *lash)})
            self._eyeball(form, tag, side, detail, iris)
            edge = [find(i, c, side) for i, c in self.EAR_EDGE[::step]]
            shell = form.grid(f"ear{tag}", put(ears)[slice(None) if detail == 0 else [0, 2, 4], ::step], region="skin", wrap=True, first=edge, chart="ear",
                              flip=side < 0, density=0.85 * density)
            form.disc(f"ear_in{tag}", shell.ring(-1), region="skin", facing=(side, 0, 0), chart="ear_in", hard=False)
        edge = [find(i, abs(c), 1 if c >= 0 else -1) for i, c in self.MOUTH_EDGE[::step]]
        rings = self.plan(mouth).reshape(mouth.shape)[slice(None) if detail == 0 else [0, 2, 3, 4, 5], ::step]
        first_red = 2 if detail == 0 else 1
        lips = form.grid("mouth", rings, region=lambda i, j: "inside" if i >= len(rings) - 2 else "lips" if i >= first_red else "skin", wrap=True, first=edge, density=1.25 * density, flip=True)
        form.disc("mouth_in", lips.ring(-1), region="inside", facing=(0, 1, 0), hard=False, density=0.4)
        if detail == 0:
            form.grid("teeth", self.plan(self.teeth()).reshape(2, -1, 3), region="teeth", density=1.25 * density)

    def teeth(self) -> np.ndarray:
        """The upper row, as one strip behind the lip: out of sight until a mouth opens."""
        lips = self.mouth_rings()[4, 10::-1]                                    # where they meet, from the left corner to the right
        a = np.array([-1.16, -0.70, -0.34, 0.0, 0.34, 0.70, 1.16])               # past the corners, which a smile takes further apart
        x = self.mouth_w * a
        y = np.interp(x, lips[:, 0], lips[:, 1]) - np.where(np.abs(a) > 1, 0.0085, 0.0050)
        # At the sides they stand higher, because a smile takes the lip up there.
        return np.array([np.stack([x, y - back, self.mouth_z + z + more * a**2], axis=1) for back, z, more in ((0.0015, 0.0075, 0.0060), (0.0, -0.0026, 0.0030))])

    def _eyeball(self, form: Form, tag: str, side: int, detail: int, iris: str) -> None:
        rings, sides = (6, 12) if detail == 0 else (3, 8)
        r = self.ball * (1.0 if detail == 0 else 0.93)
        t, q = np.radians([84, 62, 42, 27.5, 12, 0] if detail == 0 else [80, 30, 0]), math.tau * np.arange(sides) / sides
        rows = np.array([self.eye + r * np.stack([np.sin(a) * np.cos(q), np.full(sides, np.cos(a)), np.sin(a) * np.sin(q)], axis=1) for a in t])
        rows[:, :, 0] *= side
        # Carried over as a whole: a ball that was bent would not turn in its lids.
        middle = self.eye * (side, 1, 1)
        rows = rows - middle + self.plan(middle)[0]
        form.grid(f"eye{tag}", rows, region=lambda i, j: iris if i >= rings - 3 + detail else "eye", wrap=True, flip=side > 0, chart="eye", density=2.4)

    def brows(self, form: Form, detail: int = 0, *, full: float = 1.0, tuft: float = 0.0) -> None:
        """Eyebrows: a thick tuft each, laid along the brow. ``full`` is how much hair is in them;
        ``tuft`` turns the outer end up and out, as an old man's does."""
        g = self.v.__getitem__
        start = 0.0125 * (1 + 0.32 * g("brow_spacing"))
        end = self.eye[0] + self.eye_w + 0.0045
        t = np.array([0.0, 0.22, 0.48, 0.76, 1.0])
        x = start + (end - start) * t
        z = self.brow_z - 0.0008 + 0.0046 * g("brow_angle") * (t - 0.40) * 2 + (0.0016 + 0.0036 * g("brow_arch")) * np.sin(math.pi * t**1.25) - 0.0050 * t**3
        z = np.maximum(z, self.open_up + 0.0070)
        z = z + tuft * np.array([0.0, 0.0005, 0.0018, 0.0052, 0.0092])
        thick = max(0.30, 1 + 0.36 * g("brow_thick")) * full
        r = (np.array([0.0020, 0.0040, 0.0040, 0.0030, 0.0010]) + tuft * np.array([0.0006, 0.0004, 0.0008, 0.0014, 0.0004])) * thick
        ahead = np.tile([0.0, 1.0, 0.0], (5, 1))
        line = self.cast(np.stack([x, np.full(5, 0.08), z], axis=1), ahead, 0.0006 + tuft * np.array([0.0, 0.0006, 0.0020, 0.0040, 0.0072]))
        for tag, side in ((".R", 1), (".L", -1)):
            path = self.plan(line * (side, 1, 1))
            path, rr = (path, r) if detail == 0 else (path[::2], r[::2])
            form.tube(f"brow{tag}", path, radius=rr, sides=6 if detail == 0 else 4, region="hair", up=(0, 0, 1), flatten=1.15, chart="brow", density=1.4)

    # --- weights ------------------------------------------------------------------------------------------------

    def jaw_share(self, p) -> np.ndarray:
        """How much of the plan's points goes with the jaw, from their place alone."""
        q = np.asarray(p, float).reshape(-1, 3) - (0, FORWARD_BY, CHIN + self.long)
        hinge, mouth = np.array([-0.006, -0.030]), np.array([self.lip_y - 0.012, self.mouth_z])
        along = mouth - hinge
        line = hinge[1] + (q[:, 1] - hinge[0]) * along[1] / along[0]
        return _soft(line - q[:, 2], -0.004, 0.014) * _soft(q[:, 1], -0.004, 0.034) * (1 - _soft(-self.long - q[:, 2], 0.004, 0.030))

    def feeling_shares(self, p) -> dict[str, np.ndarray]:
        """How much of the plan's points goes with each joint a feeling moves, from their place alone; what is
        left over goes on with the skull and the jaw. A mouth's corner takes the cheek beside it along, a brow
        takes the forehead, and none of them takes the nose, the ears or what is under a hat."""
        x, y, z = (np.asarray(p, float).reshape(-1, 3) - (0, FORWARD_BY, CHIN + self.long)).T
        W, M, front = self.mouth_w, self.mouth_z, _soft(y, 0.020, 0.050)
        a, out, up = np.abs(x), {}, z - M
        # The corner: at its fullest where the lips meet, and with a crease there, as there is in life.
        far = np.hypot((a - W) / np.where(a > W, 0.027, 1.05 * W), up / np.where(up > 0, 0.70 * (self.nose_z - M) + 0.011, 0.023))
        corner = np.where(a > W, 1 - _soft(far, 0.04, 1.0), np.clip(1 - far, 0, 1) ** 1.4) * front
        lip = np.clip(1 - (a / (1.25 * W)) ** 2, 0, 1) * front
        above = lip * np.where(up >= 0, 1 - _soft(up, 0.25 * (self.nose_z - M), 0.95 * (self.nose_z - M)), 0)
        below = lip * np.where(up < 0, 1 - _soft(-up, 0.35 * (M - self.crease_z), 1.35 * (M - self.crease_z)), 0)
        cheek = 1 - _soft(np.sqrt(((a - 0.041) / 0.024) ** 2 + ((z - 0.62 * self.nose_z) / 0.021) ** 2), 0.10, 1.0)
        cheek = cheek * _soft(a, self.wing[0] + 0.003, self.wing[0] + 0.016) * front
        over = z - self.brow_z
        brow = np.where(over > 0, 1 - _soft(over, 0.004, 0.024), 1 - _soft(-over, 0.003, 0.012)) * (1 - _soft(a, 0.050, 0.066)) * (0.35 + 0.65 * _soft(a, 0.003, 0.017)) * front
        for tag, side in ((".R", _soft(x, -0.007, 0.007)), (".L", _soft(-x, -0.007, 0.007))):
            out |= {"corner" + tag: corner * side, "cheek" + tag: cheek * side, "brow" + tag: brow * side}
        out["lip_up"], out["lip_low"] = above * (1 - corner), below * (1 - corner)
        full = np.maximum(1.0, sum(out.values()))
        return {k: v / full for k, v in out.items()}

    def weigh(self, form: Form, detail: int = 0, first_row: int = 0) -> None:
        """Weights for everything :meth:`lay` and :meth:`brows` made: chest, neck, head, jaw, eye, lids, brow,
        cheeks and lips. They are measured once, on the plain head, and are the same for everybody."""
        from modelgen.skin import hold

        def felt(at, base: dict, much: float = 1.0) -> dict:
            """``base`` with what a feeling moves at the plan's point ``at`` laid over it."""
            shares = {b: much * float(s[0]) for b, s in plain.feeling_shares(at).items()}
            rest = 1 - sum(shares.values())
            return {b: float(x) for b, x in ({b: x * rest for b, x in base.items()} | shares).items() if x > 1e-3}

        step = 1 + detail
        plain = plain_head()
        skin, lips = plain.plan(plain.whole()).reshape(ROWS, COLS, 3), plain.mouth_rings()
        lips = plain.plan(lips).reshape(lips.shape)[slice(None) if detail == 0 else [0, 2, 3, 4, 5], ::step]
        grid = form.grids["head"]
        neck = {24: {"neck": 0.65, "chest": 0.35}, 23: {"neck": 0.85, "head": 0.15}, 22: {"neck": 0.55, "head": 0.45}}
        for k, ring in enumerate(grid.ids):
            row = first_row + k * step
            if row in neck:
                hold(form, ring, neck[row])
                continue
            for v, at, s in zip(ring, skin[row, ::step], plain.jaw_share(skin[row, ::step])):
                back = 0.35 * _soft(-(at[1] - FORWARD_BY), 0.02, 0.06) if row >= 20 else 0.0                    # the nape gives a little
                w = {"head": 1 - s - back, "jaw": s, "neck": back}
                hold(form, [v], felt(at, w))
        for tag in (".R", ".L"):
            lids = form.grids[f"lids{tag}"]
            n = lids.ids.shape[1]
            turn = np.sin(math.pi - np.arange(n) * math.tau / n)
            depth = [0.0, 0.0, 0.55, 1.0, 1.0, 1.0] if detail == 0 else [0.0, 0.55, 1.0, 1.0]
            socket = plain.plan(plain.eye_rings()[0] * (1 if tag == ".R" else -1, 1, 1))[::step]
            for k, ring in enumerate(lids.ids[1:], 1):
                for v, s, at in zip(ring, turn, socket):
                    share = float(depth[k] * abs(s) ** 0.6)       # as the opening narrows, so that a blink meets all along
                    lid = "lid" if s > 0 else "lid_low"
                    held = felt(at, {"head": 1.0}, 0.75 if detail == 0 and k == 1 else 0.0)      # the soft skin over the lid hangs from the brow
                    hold(form, [v], {b: x for b, x in ({b: x * (1 - share) for b, x in held.items()} | {lid + tag: share}).items() if x > 1e-3})
            hold(form, form.grids[f"eye{tag}"].ids.ravel(), {f"eye{tag}": 1})
            hold(form, form.grids[f"ear{tag}"].ids[1:].ravel(), {"head": 1})
            if f"brow{tag}" in form.grids:
                hold(form, form.grids[f"brow{tag}"].ids.ravel(), {f"brow{tag}": 1})
        if "teeth" in form.grids:
            hold(form, form.grids["teeth"].ids.ravel(), {"head": 1})
            for end, tag in ((0, ".L"), (-1, ".R")):              # nobody sees the ends, and they go where the cheek goes, or an "oh" would leave them outside it
                hold(form, form.grids["teeth"].ids[:, end], {"head": 0.25, f"corner{tag}": 0.75})
        mouth = form.grids["mouth"]
        n = mouth.ids.shape[1]
        lower = np.array([0.5 if k in (0, n // 2) else float(k > n // 2) for k in range(n)])
        near = [0.35, 0.8, 1.0, 1.0, 1.0] if detail == 0 else [0.8, 1.0, 1.0, 1.0]
        for much, ring, at in zip(near, mouth.ids[1:], lips[1:]):
            here = plain.jaw_share(at)
            for k, (v, s) in enumerate(zip(ring, here + (lower - here) * much)):
                w = {b: x * (1 - much) for b, x in felt(at[k], {"head": 1 - s, "jaw": s}).items()}
                a = abs(float(ACROSS[k * step]))                              # between a bow drawn from its ends, for a smile, and a ring, for an "oh"
                end = 0.5 * a**1.7 + 0.5 * (1 - math.sqrt(1 - a * a))
                lips_own = {"corner" + (".R" if ACROSS[k * step] > 0 else ".L"): much * end, "lip_low" if lower[k] > 0.5 else "lip_up": much * (1 - end)}
                for b, x in lips_own.items():
                    w[b] = w.get(b, 0.0) + x
                hold(form, [v], {b: float(x) for b, x in w.items() if x > 1e-3})


@lru_cache(maxsize=64)
def head_of(face: Face) -> Head:
    """The head for a face, kept: a figure asks for it several times over."""
    return Head(face)


def plain_head() -> Head:
    return head_of(Face())


def bust(face: Face | None = None, detail: int = 0, name: str = "Bust") -> Form:
    """A head alone, for looking at."""
    form, head = Form(name), head_of(face or Face())
    head.lay(form, detail, iris="iris")
    head.brows(form, detail)
    head.weigh(form, detail)
    return form
