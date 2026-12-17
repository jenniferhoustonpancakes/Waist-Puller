import os
import re
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QSlider, QFileDialog, QVBoxLayout, QHBoxLayout, QComboBox,
    QDoubleSpinBox, QSpinBox, QCheckBox, QScrollArea, QFrame, QSizePolicy, QStyle,
    QDialog, QLineEdit, QFormLayout, QProgressBar, QMessageBox
)
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PyQt5.QtCore import Qt, QPoint, QObject, QEvent

# ---------- curve generators ----------
def curve_linear(u):          return u
def curve_sinusoidal(u, p=2.0):
    u = np.clip(u, 0.0, 1.0)
    base = u * u * (3.0 - 2.0 * u)
    return np.power(base, p)
def curve_ease_in(u, p=3.0):  return np.power(np.clip(u, 0.0, 1.0), p)
def curve_ease_out(u, p=3.0): return 1.0 - np.power(1.0 - np.clip(u, 0.0, 1.0), p)
def curve_smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)
def curve_power(u, p=2.0):    return np.power(np.clip(u, 0.0, 1.0), p)


PROFILES = [
    ("Linear",          lambda p: (lambda u: curve_linear(u))),
    ("Sinusoidal",      lambda p: (lambda u: curve_sinusoidal(u, p))),
    ("Ease-in (fast)",  lambda p: (lambda u: curve_ease_in(u, p))),
    ("Ease-out (slow)", lambda p: (lambda u: curve_ease_out(u, p))),
    ("Smoothstep",      lambda p: (lambda u: curve_smoothstep(u))),
    ("Power",           lambda p: (lambda u: curve_power(u, p))),
]

PULL_MODES = [
    "Horizontal (sides only)",
    "Vertical (top/bottom only)",
    "Both (all four edges)",
]

CENTER_METHODS = [
    "Horizontal scan (narrowest row)",
    "Perpendicular scan (perpendicular to side lines)",
    "Any-to-any (shortest line between the grey areas)",
    "Shortest chord + diagonal crossing (perpendicular projection)",
    "Manual (click two sides, then Center-X)",
]

# Saturation of the pull strength (see _warp_once): effective pull = CAP*tanh(strength/CAP)
PULL_CAP = 0.99


def pull_for_slider(k, strength_max):
    """Effective pull for strength-slider position k (0..1000)."""
    return PULL_CAP * float(np.tanh((k / 1000.0) * strength_max / PULL_CAP))


def slider_for_pull(s, strength_max):
    """Nearest integer slider position (0..1000) that gives effective pull s."""
    if strength_max <= 1e-9:
        return 0
    s = min(max(s, 0.0), PULL_CAP * 0.999999)
    strength = PULL_CAP * float(np.arctanh(s / PULL_CAP))
    return int(min(max(round(1000.0 * strength / strength_max), 0), 1000))


# Protected zones (green circles): up to PROTECT_MAX, each with its own centre
# and a shared radius. Default positions for zones 2-4 sit near the upper
# corners of the default box, where upper arms usually are.
PROTECT_MAX = 4
PROTECT_DEFAULTS = [(0.50, 0.55), (0.30, 0.30), (0.70, 0.30), (0.50, 0.75)]

# Auto Dataset: (waist-to-hip ratio, default trigger word)
DATASET_TARGETS = [
    (0.20, "whr20"),
    (0.30, "whr30"),
    (0.40, "whr40"),
    (0.50, "whr50"),
    (0.60, "whr60"),
]


def dataset_stem(prefix, trigger):
    """File stem for an Auto Dataset pair: '<prefix>-<trigger>' (e.g. 0-whr20)."""
    return "%s-%s" % (prefix, safe_name(trigger))


def safe_name(text):
    """File-name-safe version of text (no path separators / reserved characters)."""
    return re.sub(r'[\\/:*?"<>|\s]+', "_", text.strip()).strip("._")


# ---------- auto-center-x debug blink ----------
AUTO_CENTER_BLINK_COUNT    = 5      # number of on/off cycles
AUTO_CENTER_BLINK_INTERVAL = 500    # milliseconds (half on, half off = 2 × 500)


# ---------- curve pull (two user-drawn curves pulled towards each other) ----------
PULL_METHODS = [
    "Box squeeze (original)",
    "Curve pull (two curves)",
]

CURVE_SUB = 48          # smoothness: samples between two neighbouring pull lines
CURVE_HIT_TOLERANCE = 10  # pixels: max distance for double-click to hit a curve/pull segment


def hermite_curve(P, a):
    """Smooth curve through the dots P ((n,2) array) evaluated at the
    fractional dot positions a (0 = first dot, n-1 = last dot). Cubic Hermite
    with chord-length tangents (a non-uniform Catmull-Rom): it passes exactly
    through every dot and does not loop when dots are unevenly spaced."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
    a = np.asarray(a, dtype=np.float64)
    n = len(P)
    if n == 1:
        return np.repeat(P, a.size, axis=0).reshape(a.shape + (2,))
    a = np.clip(a, 0.0, n - 1.0)
    seg = np.maximum(np.hypot(*np.diff(P, axis=0).T), 1e-6)
    tau = np.concatenate([[0.0], np.cumsum(seg)])
    m = np.zeros_like(P)
    if n > 2:
        m[1:-1] = (P[2:] - P[:-2]) / (tau[2:] - tau[:-2])[:, None]
    m[0] = (P[1] - P[0]) / seg[0]
    m[-1] = (P[-1] - P[-2]) / seg[-1]
    i = np.minimum(np.floor(a).astype(np.int64), n - 2)
    lam = (a - i)[..., None]
    hh = seg[i][..., None]
    l2 = lam * lam
    l3 = l2 * lam
    return ((2 * l3 - 3 * l2 + 1) * P[i] + (l3 - 2 * l2 + lam) * hh * m[i]
            + (-2 * l3 + 3 * l2) * P[i + 1] + (l3 - l2) * hh * m[i + 1])


EDGE_HOLD = 0.12        # default "edge hold" (fraction of the pull line's length)


def pull_profile_hp(x, hp, reach, hold=0.0):
    """Backward map across a pull line, in units of the line's length with
    0.5 = the middle of the line (0.5 = where each curve sits).

    x    : distance of the OUTPUT pixel from the middle (0 .. 0.5+reach)
    hp   : where the curve ends up, as a distance from the middle (0.5 = not
           moved, smaller = pulled closer); may differ per pixel
    hold : width (same units) of a band just outside the curve that moves
           rigidly WITH the curve, so a silhouette lying slightly outside the
           dots is pulled as far as the dots themselves
    Returns the distance from the middle the pixel is taken from.

    Inside the curve everything is compressed evenly; in the hold band the
    content is translated; beyond it a smooth, monotone taper returns to the
    identity at the end of the reach."""
    h = 0.5
    R = h + reach
    hp = np.clip(hp, 1e-3, h)
    b = min(max(float(hold), 0.0), 0.6 * reach)
    inner = x * (h / hp)
    a1 = hp + b
    span = np.maximum(R - a1, 1e-9)
    s = (R - (h + b)) / span
    m = np.minimum(1.0, 3.0 * s)            # keeps the taper monotone
    tt = np.clip((x - a1) / span, 0.0, 1.0)
    t2 = tt * tt
    t3 = t2 * tt
    taper = ((2 * t3 - 3 * t2 + 1) * (h + b) + (t3 - 2 * t2 + tt) * span * m
             + (-2 * t3 + 3 * t2) * R + (t3 - t2) * span * m)
    g = np.where(x <= hp, inner, np.where(x <= a1, h + (x - hp), taper))
    return np.where(x >= R, x, g)


def pull_profile_inverse_hp(xs, hp, reach, hold=0.0):
    """Where does the content that sits at distance xs (from the middle of a
    line) end up? Inverse of pull_profile_hp (monotone, so bisection)."""
    R = 0.5 + reach
    xs = np.asarray(xs, dtype=np.float64)
    lo = np.zeros_like(xs)
    hi = np.full_like(lo, R)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        up = pull_profile_hp(mid, hp, reach, hold) < xs
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return np.where(xs >= R, xs, 0.5 * (lo + hi))


def pull_profile(x, p, reach, hold=0.0):
    """pull_profile_hp for 'p = fraction of each half-line that is closed'."""
    return pull_profile_hp(x, 0.5 * (1.0 - np.asarray(p, dtype=np.float64)), reach, hold)


def pull_profile_inverse(xs, p, reach, hold=0.0):
    return pull_profile_inverse_hp(xs, 0.5 * (1.0 - np.asarray(p, dtype=np.float64)),
                                   reach, hold)


class CurveRig:
    """Geometry of the two-curve pull, in image pixels.

    A, B     : (n,2) dots of curve A / curve B
    pairs    : list of (ia, ib) dot index pairs = the pull lines, sorted along
               the body from one end to the other
    waist_k  : index (in pairs) of the narrowest line
    reach    : how far past each curve the warp reaches, as a fraction of the
               pull line's own length
    overrides: (side, i, j) dot-index spans whose PROJECTED curve part is
               straightened towards the chord between the projected end dots
               (blended with ov_w, set by the editor on every call)
    hold     : width of the rigid band outside the curves (fraction of the
               pull line's length)
    top_pts, hip_pts : the T / H delimiter dots, in pixels. Each curve rolls
               off to zero pull at ITS OWN T and H dot, so nothing outside
               the T..H band on either side moves and the projected curve
               terminates exactly on those dots.

    The region between the first and the last pull line is covered by a
    "ruled surface": at every position s along the body there is a straight
    line from curve A to curve B (s = k is exactly the k-th pull line, in
    between the line slides smoothly along both curves). A pixel is described
    by (s, t): t = 0 on curve A, 1 on curve B. Pulling moves content along
    these lines only, so every point of curve A travels along its own pull
    line towards its partner on curve B, and vice versa.
    """

    def __init__(self, A, B, pairs, waist_k, reach, bias=0.5, top_pts=None,
                 overrides=None, hold=0.0, hip_pts=None):
        self.ok = False
        self._cache = {}
        self.ov_w = 0.0         # override-curve strength 0..1 (set by the editor)
        self._ov = []
        self.hold = 0.0
        if len(pairs) < 2:
            return
        A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
        B = np.asarray(B, dtype=np.float64).reshape(-1, 2)
        if len(A) < 2 or len(B) < 2:
            return
        K = len(pairs)
        # Pull lines that share a dot (one dot paired with two or more dots on
        # the other curve) would all start at exactly the same spot of that
        # curve: the region between them collapses to a point, where the pull
        # jumps from one line's direction/strength to the next. Open those
        # fans up slightly along the curve instead (see _spread_shared).
        ia = self._spread_shared([q[0] for q in pairs], len(A))
        ib = self._spread_shared([q[1] for q in pairs], len(B))
        sub = CURVE_SUB
        sp = np.arange((K - 1) * sub + 1, dtype=np.float64) / sub
        k = np.minimum(sp.astype(np.int64), K - 2)
        f = sp - k
        self.aS = ia[k] + f * (ia[k + 1] - ia[k])       # curve A dot position per sample
        self.bS = ib[k] + f * (ib[k + 1] - ib[k])
        self.SA = hermite_curve(A, self.aS)
        self.SB = hermite_curve(B, self.bS)
        self.D = self.SB - self.SA
        # bias: 0 = pull centre on curve A, 1 = on curve B, 0.5 = middle.
        # The ruled-surface "middle" line follows this bias so both sides
        # close toward the circle-X rather than the geometric midpoint.
        self.bias = float(np.clip(bias, 0.02, 0.98))
        mid = (1.0 - self.bias) * self.SA + self.bias * self.SB
        self.L = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
        self.M = len(self.SA)
        self.K = K
        self.waist_k = int(min(max(waist_k, 0), K - 1))
        self.Lw = float(self.L[self.waist_k * sub])
        self.Lend = float(self.L[-1])
        self.reach = float(reach)
        self.hold = min(max(float(hold), 0.0), 0.6 * self.reach)
        # Override curves: (side, first sample, last sample) of the part of
        # curve A / B between two dots that gets flattened.
        for side, i, j in (overrides or []):
            par = self.aS if side == 'A' else self.bS
            hit = np.nonzero((par >= min(i, j) - 1e-9) & (par <= max(i, j) + 1e-9))[0]
            if hit.size >= 3:
                self._ov.append((side, int(hit[0]), int(hit[-1])))
        # T ("no pull above") and H ("no pull below") dots: hard per-side
        # delimiters. The two T dots (and the two H dots) can sit at very
        # different body positions (underarm vs. bust, hip vs. thigh), so each
        # curve gets its own no-pull-above / no-pull-below body coordinate
        # instead of one line through the dot mean. Outside its own T..H band
        # a curve does not move at all: the projected curve terminates exactly
        # on the T and H dots, and nothing beyond them is stretched. The
        # sample INDICES (jtA..jhB) are kept too: the margin renderer uses the
        # T/H segments as zero-displacement sources, so the pull cannot bleed
        # past the delimiter lines (no background below the hip line).
        self.LtA = self.LtB = 0.0
        self.LhA = self.LhB = self.Lend
        self.jtA = self.jtB = self.jhA = self.jhB = None
        self.Lt = 0.0                      # single-line fallback (one T dot)
        if top_pts is not None:
            top_pts = np.asarray(top_pts, dtype=np.float64).reshape(-1, 2)
            if len(top_pts) >= 2:
                pA, pB = self._assign_sides(top_pts)
                self.LtA, self.jtA = self._dot_on_curve(pA, self.SA)
                self.LtB, self.jtB = self._dot_on_curve(pB, self.SB)
                self.LtA = min(self.LtA, self.Lw)
                self.LtB = min(self.LtB, self.Lw)
                self.Lt = min(self.LtA, self.LtB)
            elif len(top_pts) == 1:
                mid_line = (1.0 - self.bias) * self.SA + self.bias * self.SB
                d2 = np.sum((mid_line - top_pts[0]) ** 2, axis=1)
                self.Lt = float(self.L[int(np.argmin(d2))])
                self.Lt = min(self.Lt, self.Lw - 1e-3 * max(self.Lend, 1.0))
                self.Lt = max(self.Lt, 0.0)
                self.LtA = self.LtB = self.Lt
        if hip_pts is not None:
            hip_pts = np.asarray(hip_pts, dtype=np.float64).reshape(-1, 2)
            if len(hip_pts) >= 2:
                pA, pB = self._assign_sides(hip_pts)
                self.LhA, self.jhA = self._dot_on_curve(pA, self.SA)
                self.LhB, self.jhB = self._dot_on_curve(pB, self.SB)
                self.LhA = max(self.LhA, self.Lw)
                self.LhB = max(self.LhB, self.Lw)
            elif len(hip_pts) == 1:
                mid_line = (1.0 - self.bias) * self.SA + self.bias * self.SB
                d2 = np.sum((mid_line - hip_pts[0]) ** 2, axis=1)
                lh = float(self.L[int(np.argmin(d2))])
                self.LhA = self.LhB = float(np.clip(lh, self.Lw, self.Lend))
        lo = np.minimum(self.SA - self.reach * self.D, self.SB + self.reach * self.D)
        hi = np.maximum(self.SA - self.reach * self.D, self.SB + self.reach * self.D)
        self.bbox = (float(lo[:, 0].min()) - 2, float(lo[:, 1].min()) - 2,
                     float(hi[:, 0].max()) + 2, float(hi[:, 1].max()) + 2)
        self.ok = True

    def _assign_sides(self, pts):
        """Which of two delimiter dots belongs to curve A and which to B
        (the assignment with the smaller total distance to the curves —
        same rule as the T/H projection in the target-curve code)."""
        dA = [float(np.min(np.hypot(*(self.SA - p).T))) for p in pts]
        dB = [float(np.min(np.hypot(*(self.SB - p).T))) for p in pts]
        if dA[0] + dB[1] <= dB[0] + dA[1]:
            return pts[0], pts[1]
        return pts[1], pts[0]

    def _dot_on_curve(self, p, S):
        """(body coordinate, sample index) of the surface sample on curve S
        nearest to delimiter dot p. The dots snap onto the numbered dots, and
        the dense sampling passes exactly through every dot position, so
        this is the sample the dot itself occupies."""
        j = int(np.argmin(np.sum((S - np.asarray(p, dtype=np.float64)) ** 2,
                                 axis=1)))
        return float(self.L[j]), j

    def _clamp_delims(self, Lv, hpA, hpB):
        """Hard T/H limits: outside a side's T..H band the curve does not
        move — also against the override chords (the base envelope already
        zeroes there; this guards the chord blend)."""
        hpA = np.where((Lv < self.LtA) | (Lv > self.LhA), 0.5, hpA)
        hpB = np.where((Lv < self.LtB) | (Lv > self.LhB), 0.5, hpB)
        return hpA, hpB

    SHARED_SPREAD = 0.35    # fan opening, in dot spacings either side of the shared dot

    @classmethod
    def _spread_shared(cls, idx, n_dots):
        """idx: the dot index each pull line uses on one curve, in line order.
        Lines that use the SAME dot are moved apart along the curve, evenly
        within +-SHARED_SPREAD of that dot (never past the curve's ends, and
        not far enough to reach the neighbouring dots' lines), so the pull
        changes continuously along the curve where a fan of lines meets it.
        Dots used by only one line stay exactly where they are."""
        idx = np.asarray(idx, dtype=np.float64)
        out = idx.copy()
        K = len(idx)
        i = 0
        while i < K:
            j = i
            while j + 1 < K and idx[j + 1] == idx[i]:
                j += 1
            m = j - i + 1
            if m >= 2:
                c = float(idx[i])
                descending = (i > 0 and idx[i - 1] > c) or (j + 1 < K and idx[j + 1] < c)
                lo = max(c - cls.SHARED_SPREAD, 0.0)
                hi = min(c + cls.SHARED_SPREAD, n_dots - 1.0)
                out[i:j + 1] = np.linspace(hi, lo, m) if descending else np.linspace(lo, hi, m)
            i = j + 1
        return out

    # --- where is a pixel in the (s, t) frame? ---
    def _locate_flat(self, px, py):
        SA, D, M = self.SA, self.D, self.M
        x0, y0, x1, y1 = self.bbox
        idx = np.nonzero((px >= x0) & (px <= x1) & (py >= y0) & (py <= y1))[0]
        empty = dict(idx=idx[:0], t=np.zeros(0), Dx=np.zeros(0), Dy=np.zeros(0),
                     Lv=np.zeros(0), jf=np.zeros(0))
        if idx.size == 0:
            return empty
        qx = px[idx]
        qy = py[idx]

        def f(j):
            return D[j, 0] * (qy - SA[j, 1]) - D[j, 1] * (qx - SA[j, 0])

        f0 = f(np.zeros(idx.size, dtype=np.int64))
        fe = f(np.full(idx.size, M - 1, dtype=np.int64))
        sg = np.where(f0 > 0, 1.0, np.where(f0 < 0, -1.0,
                      np.where(fe > 0, -1.0, np.where(fe < 0, 1.0, 1.0))))
        valid = (f0 * fe) <= 0
        lo = np.zeros(idx.size, dtype=np.int64)
        hi = np.full(idx.size, M - 1, dtype=np.int64)
        for _ in range(int(np.ceil(np.log2(max(M, 2)))) + 1):
            mid = (lo + hi) // 2
            same = (f(mid) * sg) >= 0
            lo = np.where(same, mid, lo)
            hi = np.where(same, hi, mid)
        hi = np.minimum(lo + 1, M - 1)
        flo = f(lo)
        fhi = f(hi)
        den = flo - fhi
        fr = np.where(np.abs(den) > 1e-12, flo / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
        fr = np.clip(fr, 0.0, 1.0)
        Ax = SA[lo, 0] + fr * (SA[hi, 0] - SA[lo, 0])
        Ay = SA[lo, 1] + fr * (SA[hi, 1] - SA[lo, 1])
        Dx = D[lo, 0] + fr * (D[hi, 0] - D[lo, 0])
        Dy = D[lo, 1] + fr * (D[hi, 1] - D[lo, 1])
        d2 = np.maximum(Dx * Dx + Dy * Dy, 1e-9)
        t = ((qx - Ax) * Dx + (qy - Ay) * Dy) / d2
        Lv = self.L[lo] + fr * (self.L[hi] - self.L[lo])
        keep = valid & (np.abs(t - 0.5) <= 0.5 + self.reach)
        return dict(idx=idx[keep], t=t[keep], Dx=Dx[keep], Dy=Dy[keep], Lv=Lv[keep],
                    jf=(lo + fr)[keep])

    def locate(self, X, Y):
        """(s, t) frame of every pixel (X, Y) that lies in the pull region.
        Results for big pixel grids are remembered, because the frame does not
        depend on the pull strength."""
        X = np.asarray(X)
        key = X.shape if (X.size > 50000 and X.ndim == 2) else None
        if key is not None and key in self._cache:
            return self._cache[key]
        res = self._locate_flat(np.asarray(X, dtype=np.float64).ravel(),
                                np.asarray(Y, dtype=np.float64).ravel())
        if key is not None:
            self._cache[key] = res
        return res

    def _env_one(self, Lv, Lt_ref, Lh_ref, profile):
        """Pull strength (0..1) along the body for ONE side: 1 at the
        narrowest line, 0 at/above that side's T dot and at/beyond its H
        dot, with the chosen profile."""
        up = max(self.Lw - Lt_ref, 1e-3 * self.Lend, 1e-6)
        dn = max(Lh_ref - self.Lw, 1e-3 * self.Lend, 1e-6)
        d = np.where(Lv <= self.Lw, (self.Lw - Lv) / up, (Lv - self.Lw) / dn)
        env = profile(0.5 * (1.0 + np.cos(np.pi * np.clip(d, 0.0, 1.0))))
        return np.where((Lv < Lt_ref) | (Lv > Lh_ref), 0.0, env)

    def envelope_sides(self, Lv, profile):
        """Per-side pull strength: the A and B curves each roll off to zero
        at their OWN T and H dots."""
        return (self._env_one(Lv, self.LtA, self.LhA, profile),
                self._env_one(Lv, self.LtB, self.LhB, profile))

    def envelope(self, Lv, profile):
        """(Compatibility) mean of the two per-side envelopes."""
        envA, envB = self.envelope_sides(Lv, profile)
        return 0.5 * (envA + envB)

    # --- the warp itself ---
    # Frame helpers: t (0 = curve A, 1 = curve B) <-> a symmetric frame where
    # the bias centre (circle-X) sits at 0.5.
    def _to_sym(self, t):
        c, eps = self.bias, 1e-6
        return np.where(t <= c, 0.5 * t / max(c, eps),
                        0.5 + 0.5 * (t - c) / max(1.0 - c, eps))

    def _from_sym(self, s):
        c = self.bias
        return np.where(s <= 0.5, s * 2.0 * c, c + (s - 0.5) * 2.0 * (1.0 - c))

    def _pull_hp(self, Lv, strength, profile, att):
        """Where the curves end up (distance from the middle, 0.5 = unmoved).
        Per-side: each curve rolls off to zero at its own T and H dots."""
        p0 = PULL_CAP * float(np.tanh(strength / PULL_CAP))
        envA, envB = self.envelope_sides(Lv, profile)
        pA = np.clip(p0 * envA * att, 0.0, 0.99)
        pB = np.clip(p0 * envB * att, 0.0, 0.99)
        return 0.5 * (1.0 - pA), 0.5 * (1.0 - pB)

    def _chords(self, strength, profile, atten_fn):
        """Override curves: for each one, where the straight line between the
        PROJECTED positions of its two end dots crosses every pull line in
        between (as a 'where the curve should end up' value)."""
        if not self._ov or self.ov_w <= 0.0:
            return []
        c = float(self.bias)
        out = []
        for side, j0, j1 in self._ov:
            S = self.SA if side == 'A' else self.SB
            Q = self._track_core(S[[j0, j1]], strength, profile, atten_fn, False)
            E = Q[1] - Q[0]
            En = float(np.hypot(E[0], E[1]))
            if En < 1e-6:
                continue
            js = np.arange(j0, j1 + 1)
            Aj = self.SA[js]
            Dj = self.D[js]
            den = Dj[:, 0] * E[1] - Dj[:, 1] * E[0]
            sinang = np.abs(den) / np.maximum(np.hypot(Dj[:, 0], Dj[:, 1]) * En, 1e-12)
            num = (Q[0, 0] - Aj[:, 0]) * E[1] - (Q[0, 1] - Aj[:, 1]) * E[0]
            tch = np.where(sinang > 0.05, num / np.where(np.abs(den) > 1e-12, den, 1.0), np.nan)
            if side == 'A':
                hpc = 0.5 - tch / (2.0 * max(c, 1e-6))
            else:
                hpc = (tch - c) / (2.0 * max(1.0 - c, 1e-6))
            out.append((side, j0, j1, np.clip(hpc, 0.02, 0.5)))
        return out

    def _blend_ov(self, jf, hpA, hpB, chords):
        """Blend the per-side curve positions towards the override chords."""
        w = float(np.clip(self.ov_w, 0.0, 1.0))
        hpA = np.array(hpA, dtype=np.float64, copy=True)
        hpB = np.array(hpB, dtype=np.float64, copy=True)
        for side, j0, j1, hpc in chords:
            inr = np.nonzero((jf >= j0) & (jf <= j1))[0]
            if inr.size == 0:
                continue
            v = np.interp(jf[inr], np.arange(j0, j1 + 1), hpc)
            good = ~np.isnan(v)
            tgt = hpA if side == 'A' else hpB
            ids = inr[good]
            tgt[ids] = (1.0 - w) * tgt[ids] + w * v[good]
        return hpA, hpB

    def maps(self, X, Y, strength, profile, atten_fn=None):
        """Backward map (see WarpEditor._warp_maps): the source coordinates
        for destination pixels (X, Y). Content is pulled toward the bias
        centre (circle-X): closer to one curve means more pull from the other.

        Between the two curves the pull lines define the warp. Outside them
        (the margin) the pull lines would run into each other wherever the
        curves bend or several lines meet at one dot, so there the content is
        moved like the nearest point of the projected curve instead (see
        _apply_margin)."""
        X = np.asarray(X)
        Y = np.asarray(Y)
        src_x = np.asarray(X, dtype=np.float64).ravel().copy()
        src_y = np.asarray(Y, dtype=np.float64).ravel().copy()
        grid = (X.ndim == 2 and X.size >= 20000)
        loc = self.locate(X, Y)
        idx = loc["idx"]
        inner_flat = np.zeros(X.size, dtype=bool)
        if idx.size:
            att = atten_fn(src_x[idx], src_y[idx]) if atten_fn is not None else 1.0
            hpA, hpB = self._pull_hp(loc["Lv"], strength, profile, att)
            chords = self._chords(strength, profile, atten_fn)
            if chords:
                hpA, hpB = self._blend_ov(loc["jf"], hpA, hpB, chords)
            hpA, hpB = self._clamp_delims(loc["Lv"], hpA, hpB)
            t = loc["t"]
            s = self._to_sym(t)
            hps = np.where(s <= 0.5, hpA, hpB)
            xx = np.abs(s - 0.5)
            if grid:
                sel = xx <= hps                     # between the (moved) curves
            else:
                sel = np.ones(idx.size, dtype=bool)
            xs = pull_profile_hp(xx, hps, self.reach, 0.0 if grid else self.hold)
            dt = self._from_sym(0.5 + np.sign(s - 0.5) * xs) - t
            ii = idx[sel]
            src_x[ii] += (dt * loc["Dx"])[sel]
            src_y[ii] += (dt * loc["Dy"])[sel]
            inner_flat[ii] = True
        if grid:
            self._apply_margin(src_x.reshape(X.shape), src_y.reshape(X.shape), X, Y,
                               inner_flat.reshape(X.shape), strength, profile, atten_fn)
        return src_x.reshape(X.shape), src_y.reshape(Y.shape)

    def _apply_margin(self, sx, sy, X, Y, inner, strength, profile, atten_fn):
        """Outside the moved curves: every pixel is moved like the nearest
        point of the PROJECTED curve: rigidly for `hold` + the local pull
        outside it, then fading out over at least 1.25x the local pull, so the
        content outside cannot fold over itself or show the strip of body
        the curve just left.

        The T and H delimiter segments are added as ZERO-displacement sources:
        every pixel beyond them (below the hip line / above the T line) has
        its nearest source ON the delimiter instead of on a pulled curve
        sample, so the margin there stays exactly where it is — the hard
        delimiter rule, at any pull strength. Without this the nearest-curve-
        point field lets the pull bleed past the hip line and the fill-from-
        outside behaviour paints background below the hips."""
        H, W = X.shape
        if (abs(float(X[0, 1] - X[0, 0]) - 1.0) > 1e-6
                or abs(float(Y[1, 0] - Y[0, 0]) - 1.0) > 1e-6):
            return
        ox, oy = int(round(float(X[0, 0]))), int(round(float(Y[0, 0])))
        QA = self._track_core(self.SA, strength, profile, atten_fn, True)
        QB = self._track_core(self.SB, strength, profile, atten_fn, True)
        dA, dB = QA - self.SA, QB - self.SB
        dmax = float(max(np.hypot(*dA.T).max(), np.hypot(*dB.T).max()))
        Lmean = float(np.hypot(self.D[:, 0], self.D[:, 1]).mean())
        # Deeper in the margin use the LARGEST pull found within ~0.3 line
        # lengths along the curve: the strip a curve vacates is as deep as the
        # strongest pull next to it, not as the pull at the nearest point.
        step = max(float(np.hypot(*np.diff(QA, axis=0).T).mean()), 1e-3)
        win = max(1, int(0.3 * Lmean / step))

        def vmax(d):
            mag = np.hypot(d[:, 0], d[:, 1])
            out = d.copy()
            for j in range(len(d)):
                lo, hi = max(0, j - win), min(len(d), j + win + 1)
                big = d[lo + int(np.argmax(mag[lo:hi]))]
                # ...but never where the pull itself fades to nothing (the
                # ends of the curves): there the margin must stay put.
                g = min(1.0, mag[j] / max(0.25 * dmax, 1e-6))
                out[j] = d[j] + g * (big - d[j])
            return out

        eA, eB = vmax(dA), vmax(dB)
        hold_px = self.hold * Lmean
        base_taper = max(self.reach * Lmean - hold_px, 4.0)
        ext = hold_px + dmax + max(base_taper, 1.25 * dmax) + 3.0
        allQ = np.vstack([QA, QB])
        x0 = int(max(np.floor(allQ[:, 0].min() - ext) - ox, 0))
        x1 = int(min(np.ceil(allQ[:, 0].max() + ext) - ox + 1, W))
        y0 = int(max(np.floor(allQ[:, 1].min() - ext) - oy, 0))
        y1 = int(min(np.ceil(allQ[:, 1].max() + ext) - oy + 1, H))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return
        bw, bh = x1 - x0, y1 - y0
        mask = np.zeros((bh, bw), np.uint8)
        dxi = np.zeros((bh, bw), np.float32)
        dyi = np.zeros((bh, bw), np.float32)
        exi = np.zeros((bh, bw), np.float32)
        eyi = np.zeros((bh, bw), np.float32)
        for Q, d, e in ((QA, dA, eA), (QB, dB, eB)):
            pts = np.round(Q - [ox + x0, oy + y0]).astype(np.int32)
            for k in range(len(pts) - 1):
                p0 = (int(pts[k, 0]), int(pts[k, 1]))
                p1 = (int(pts[k + 1, 0]), int(pts[k + 1, 1]))
                cv2.line(mask, p0, p1, 255, 1)
                cv2.line(dxi, p0, p1, float(d[k, 0]), 1)
                cv2.line(dyi, p0, p1, float(d[k, 1]), 1)
                cv2.line(exi, p0, p1, float(e[k, 0]), 1)
                cv2.line(eyi, p0, p1, float(e[k, 1]), 1)
        # T and H delimiter segments: hard limits. They act as ZERO-
        # displacement field sources, so any pixel beyond them (below the hip
        # line / above the T line) has its nearest source ON the delimiter
        # instead of on a pulled curve sample above/below it — the margin
        # there stays exactly where it is. The segments only touch the curves
        # at their endpoint dots, where the displacement is already 0, so
        # overwriting there is harmless. (cv2 clips to the field window.)
        delims = []
        if self.jtA is not None and self.jtB is not None:
            delims.append((self.SA[self.jtA], self.SB[self.jtB]))
        if self.jhA is not None and self.jhB is not None:
            delims.append((self.SA[self.jhA], self.SB[self.jhB]))
        for P0, P1 in delims:
            a = (int(round(float(P0[0]) - ox - x0)), int(round(float(P0[1]) - oy - y0)))
            b = (int(round(float(P1[0]) - ox - x0)), int(round(float(P1[1]) - oy - y0)))
            cv2.line(mask, a, b, 255, 1)
            cv2.line(dxi, a, b, 0.0, 1)
            cv2.line(dyi, a, b, 0.0, 1)
            cv2.line(exi, a, b, 0.0, 1)
            cv2.line(eyi, a, b, 0.0, 1)
        zy, zx = np.nonzero(mask)
        if zy.size == 0:
            return
        dist, lab = cv2.distanceTransformWithLabels(
            np.where(mask > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5,
            labelType=cv2.DIST_LABEL_PIXEL)
        li = np.clip(lab - 1, 0, zy.size - 1)
        beta = np.clip(dist / max(hold_px, 1.0), 0.0, 1.0)       # 0 at the edge -> 1 at `hold`
        fx = (1.0 - beta) * dxi[zy, zx][li] + beta * exi[zy, zx][li]
        fy = (1.0 - beta) * dyi[zy, zx][li] + beta * eyi[zy, zx][li]
        dm = np.hypot(fx, fy)
        Ltap = np.maximum(base_taper, 1.25 * dm)
        # Rigid for `hold` + the pull itself (the strip the curve vacated is as
        # deep as the pull, and must be filled from OUTSIDE the old edge),
        # then a fade at least 1.25x as long as the pull.
        w = np.clip(1.0 - (dist - hold_px - dm) / Ltap, 0.0, 1.0)
        m = (~inner[y0:y1, x0:x1]) & (w > 0.0)
        sx[y0:y1, x0:x1][m] -= (w * fx)[m]
        sy[y0:y1, x0:x1][m] -= (w * fy)[m]

    def track(self, P, strength, profile, atten_fn=None):
        """Where do the source pixels P ((N,2)) end up after the pull?
        Exact (no iteration over the image): each pixel only slides along
        its own pull line. Uses the same bias centre, edge hold and override
        curves as maps()."""
        return self._track_core(P, strength, profile, atten_fn, True)

    def _track_core(self, P, strength, profile, atten_fn, use_ov):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
        out = P.copy()
        loc = self._locate_flat(P[:, 0].copy(), P[:, 1].copy())
        idx = loc["idx"]
        if idx.size == 0:
            return out
        t = loc["t"]
        s = self._to_sym(t)
        x = np.abs(s - 0.5)
        sgn = np.where(s >= 0.5, 1.0, -1.0)
        chords = self._chords(strength, profile, atten_fn) if use_ov else []
        jf, Lv = loc["jf"], loc["Lv"]
        base = P[idx]

        def hp_at(att):
            hpA, hpB = self._pull_hp(Lv, strength, profile, att)
            if chords:
                hpA, hpB = self._blend_ov(jf, hpA, hpB, chords)
            hpA, hpB = self._clamp_delims(Lv, hpA, hpB)
            return np.where(sgn < 0, hpA, hpB)

        if atten_fn is None:
            s_dest = 0.5 + sgn * pull_profile_inverse_hp(x, hp_at(1.0), self.reach, self.hold)
        else:
            # Protected zones weaken the pull depending on where the pixel ends
            # up: solve "backward map(destination) = source" along the line.
            R = 0.5 + self.reach
            lo = np.zeros_like(x)
            hi = np.full_like(x, R)
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                td = self._from_sym(0.5 + sgn * mid)
                pos_x = base[:, 0] + (td - t) * loc["Dx"]
                pos_y = base[:, 1] + (td - t) * loc["Dy"]
                up = pull_profile_hp(mid, hp_at(atten_fn(pos_x, pos_y)),
                                     self.reach, self.hold) < x
                lo = np.where(up, mid, lo)
                hi = np.where(up, hi, mid)
            s_dest = 0.5 + sgn * np.where(x >= R, x, 0.5 * (lo + hi))
        td = self._from_sym(s_dest)
        out[idx] = base + np.stack([(td - t) * loc["Dx"], (td - t) * loc["Dy"]], axis=1)
        return out

    def inside_mask(self, X, Y):
        """Boolean mask: is the pixel inside the pull region?"""
        X = np.asarray(X)
        loc = self.locate(X, Y)
        m = np.zeros(X.size, dtype=bool)
        m[loc["idx"]] = True
        return m.reshape(X.shape)


class WarpCanvas(QLabel):
    HANDLE_R = 9
    CENTER_R = 11
    MEAS_R   = 8
    MANUAL_R = 6          # red Manual Center-X end dots
    PROTECT_R = 9
    PUSH_R    = 9
    PUSH2_R   = 9
    HIT_R     = 22
    GUIDE_COLOR   = QColor(255, 255, 255, 128)
    CENTER_COLOR  = QColor(255, 60, 60, 130)
    PROTECT_COLOR = QColor(60, 220, 90, 160)
    PROTECT_ZONE_COLOR = QColor(60, 220, 90, 60)
    PUSH_COLOR    = QColor(240, 210, 40, 200)
    PUSH2_COLOR   = QColor(170, 105, 55, 200)
    TORSO_COLOR   = QColor(200, 200, 200, 80)
    WAIST_GUIDE_COLOR = QColor(255, 255, 255, 100)

    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setMinimumSize(320, 240)   # was 720x560: made the window too big for small screens
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)

        self.img = None
        self.img_w = 0
        self.img_h = 0
        self.qpix = None

        self.center_u = 0.5
        self.center_v = 0.5
        self.center_visible = True
        self._center_user_set = False   # True once the user drags the circle-X

        self.guides_visible = True
        self.torso_center_visible = True   # waist<->hip diagonals shown by default

        self.corner_TL = (0.28, 0.18)
        self.corner_TR = (0.72, 0.18)
        self.corner_BR = (0.72, 0.92)
        self.corner_BL = (0.28, 0.92)

        self.waist_t_L = 0.30
        self.waist_t_R = 0.70
        self.hip_t_L = 0.20
        self.hip_t_R = 0.80

        self.protect_pts = [tuple(p) for p in PROTECT_DEFAULTS]
        self.protect_count = 1
        self.protect_r_norm = 0.06
        self.protect_enabled = False

        self.push_u = 0.35
        self.push_v = 0.62
        self.push_enabled = False
        self.pancake_visible = True
        self.pancake_outside_guides = False

        self.push2_u = 0.65
        self.push2_v = 0.62
        self.push2_enabled = False

        self.pancake_strength = 0.5

        self.drag_target = None

        self.disp_x = self.disp_y = 0
        self.disp_w = self.disp_h = 0

        self.debug_line = None          # (pl_u, pl_v, pr_u, pr_v) in image-normalized coords, or None
        self.debug_line_visible = False

        # Manual Center-X selection state:
        #   0 = idle
        #   1 = first side picked; rubber-band line follows cursor
        #   2 = both sides picked; Circle-X slides along the line with the cursor
        #   3 = Centre-X placed (same as idle for interaction, but line is kept)
        self.manual_mode = 0
        self.manual_p1 = None           # (u, v) first side, image-normalized
        self.manual_p2 = None           # (u, v) second side
        self.manual_cursor = None       # (u, v) live cursor position while picking
        self.manual_center = None       # (u, v) final Centre-X on the line
        self._mdrag_t = None            # while dragging a red end dot: where the
        self._mdrag_sync = False        # Centre-X sits along the line / follows it

        # Curve pull (two drawn curves pulled towards each other)
        self.curve_mode = False
        self.cA = []                    # dots of curve A, image-normalized
        self.cB = []                    # dots of curve B
        self.c_pairs = []               # pull lines: (dot index on A, dot index on B)
        self.c_waist = None             # manual narrowest pull-line pair (None = auto)
        self.c_waist_geom = None        # geometric narrowest endpoints in px ((2,2)), or None
        self.c_state = 0                # see 'curve pull: drawing, pairing, dragging'
        self.c_pending = None           # first dot clicked while pairing
        self.c_cursor = None
        self.c_reach = 0.25             # reach beyond the curves (fraction of line length)
        self.c_hold = EDGE_HOLD         # band outside the curves that moves rigidly with them
        self.c_hip = [(0.25, 0.85), (0.75, 0.85)]
        self.c_hip_set = False          # True once the hip dots were placed / moved
        self.c_top = [(0.30, 0.20), (0.70, 0.20)]  # "T" top line (no pull above)
        self.c_top_set = False          # True once the user moved a T dot
        self.c_moved = None             # narrowest line after the pull (px), or None
        # "Override curve": flatten spans straighten the PROJECTED curve between
        # dot pairs ("O7 O8": O = orange curve B, B = blue curve A; handled by
        # CurveRig._chords), and pull magnifiers ("B6 2") multiply the pull
        # near a dot (handled by the editor's attenuation).
        self.c_overrides_text = ""
        self.c_overrides = {"A": [], "B": []}
        self._overrides_bad = []
        self.c_mag = {"A": {}, "B": {}}

    def set_image(self, bgr):
        self.img = bgr
        self.img_h, self.img_w = bgr.shape[:2]
        self.update_display()

    def update_display(self):
        if self.img is None:
            return
        rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        self.qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.qpix = QPixmap.fromImage(self.qimg)
        self.update()

    def widget_to_img_norm(self, pos: QPoint):
        if self.disp_w == 0 or self.disp_h == 0:
            return None
        u = (pos.x() - self.disp_x) / self.disp_w
        v = (pos.y() - self.disp_y) / self.disp_h
        return (min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0))

    def img_norm_to_widget(self, u, v):
        return QPoint(int(self.disp_x + u * self.disp_w),
                      int(self.disp_y + v * self.disp_h))

    def protect_radius_px(self):
        return self.protect_r_norm * min(self.img_w, self.img_h)

    def protect_active_points(self):
        """Centres (u, v) of the protected zones currently in use."""
        if not self.protect_enabled:
            return []
        n = max(1, min(int(self.protect_count), PROTECT_MAX))
        return list(self.protect_pts[:n])

    def top_point(self, t):
        t = min(max(t, 0.0), 1.0)
        u = self.corner_TL[0] * (1.0 - t) + self.corner_TR[0] * t
        v = self.corner_TL[1] * (1.0 - t) + self.corner_TR[1] * t
        return (u, v)

    def bottom_point(self, t):
        t = min(max(t, 0.0), 1.0)
        u = self.corner_BL[0] * (1.0 - t) + self.corner_BR[0] * t
        v = self.corner_BL[1] * (1.0 - t) + self.corner_BR[1] * t
        return (u, v)

    def waist_top_points(self):
        return (self.top_point(self.waist_t_L),
                self.top_point(self.waist_t_R))

    def hip_bottom_points(self):
        return (self.bottom_point(self.hip_t_L),
                self.bottom_point(self.hip_t_R))

    def waist_guide_direction(self):
        """Unit vector along which BOTH waist guides run. Chosen as the
        direction from the midpoint of the two waist dots to the midpoint
        of the two hip dots, so the guides always point toward the hips
        line, parallel to each other, and perpendicularity to the box
        edges no longer matters."""
        w, h = self.img_w, self.img_h
        (tuL, tvL), (tuR, tvR) = self.waist_top_points()
        (huL, hvL), (huR, hvR) = self.hip_bottom_points()

        # Midpoint of the waist dots (pixels).
        wmx = 0.5 * (tuL + tuR) * w
        wmy = 0.5 * (tvL + tvR) * h
        # Midpoint of the hip dots (pixels).
        hmx = 0.5 * (huL + huR) * w
        hmy = 0.5 * (hvL + hvR) * h

        vx = hmx - wmx
        vy = hmy - wmy
        L = max((vx * vx + vy * vy) ** 0.5, 1e-9)
        return vx / L, vy / L

    def waist_guides(self):
        """Two parallel dashed lines from the top-edge waist dots, both in
        the shared guide direction, running down to the bottom edge."""
        gx, gy = self.waist_guide_direction()

        (tuL, tvL), (tuR, tvR) = self.waist_top_points()
        TLx = self.corner_TL[0]; TLy = self.corner_TL[1]
        TRx = self.corner_TR[0]; TRy = self.corner_TR[1]
        BLx = self.corner_BL[0]; BLy = self.corner_BL[1]
        BRx = self.corner_BR[0]; BRy = self.corner_BR[1]

        def cast(pu, pv):
            # intersection of (pu,pv) + s*(gx,gy) with the bottom edge
            Ex = BRx - BLx; Ey = BRy - BLy
            denom = gx * (-Ey) - gy * (-Ex)
            if abs(denom) < 1e-12:
                return ((pu, pv), (pu + gx, pv + gy))
            rx = BLx - pu; ry = BLy - pv
            s = (rx * (-Ey) - ry * (-Ex)) / denom
            return ((pu, pv), (pu + s * gx, pv + s * gy))

        return (cast(tuL, tvL), cast(tuR, tvR))

    def manual_method_active(self):
        """True while the Manual Center-X method is the selected one."""
        try:
            return self.editor.center_method_combo.currentText() == CENTER_METHODS[4]
        except AttributeError:
            return False

    def _pick(self, ev_pos: QPoint):
        if self.curve_mode:
            return self._pick_curve(ev_pos)
        (tuL, tvL), (tuR, tvR) = self.waist_top_points()
        (huL, hvL), (huR, hvR) = self.hip_bottom_points()

        # Listed in priority order. The black measurement dots are drawn on
        # top of everything, so they must also win when they sit exactly on a
        # white box corner (or any other handle); the red Manual end dots
        # come next. For equal distances the earlier entry wins.
        black = [
            ('waist_top_L', (tuL, tvL)),
            ('waist_top_R', (tuR, tvR)),
            ('hip_bot_L',   (huL, hvL)),
            ('hip_bot_R',   (huR, hvR)),
        ]
        red = []
        if (self.manual_mode == 0 and self.manual_p1 is not None
                and self.manual_p2 is not None):
            red = [('manual_p1', self.manual_p1), ('manual_p2', self.manual_p2)]
        rest = [
            ('corner_TL', self.corner_TL),
            ('corner_TR', self.corner_TR),
            ('corner_BR', self.corner_BR),
            ('corner_BL', self.corner_BL),
        ]
        if self.center_visible:
            rest.append(('center', (self.center_u, self.center_v)))
        for i, pt in enumerate(self.protect_active_points()):
            rest.append(('protect%d' % i, pt))
        if self.push_enabled:
            rest.append(('push', (self.push_u, self.push_v)))
        if self.push2_enabled:
            rest.append(('push2', (self.push2_u, self.push2_v)))

        def d2(pt):
            wp = self.img_norm_to_widget(pt[0], pt[1])
            return (wp.x() - ev_pos.x()) ** 2 + (wp.y() - ev_pos.y()) ** 2

        # 1) A click on a black / red dot's visible disc always grabs that dot.
        for group, radius in ((black, self.MEAS_R + 2), (red, self.MANUAL_R + 4)):
            best, best_d = None, radius ** 2
            for name, pt in group:
                d = d2(pt)
                if d <= best_d:
                    best_d, best = d, name
            if best is not None:
                return best

        # 2) Otherwise the nearest handle within the usual reach.
        best, best_d = None, self.HIT_R ** 2
        for name, pt in black + red + rest:
            d = d2(pt)
            if d < best_d:
                best_d, best = d, name
        return best

    def _begin_manual_drag(self):
        """Remember where the Centre-X sits along the red line so it can keep
        that position while an end dot is dragged."""
        self._mdrag_t = None
        self._mdrag_sync = False
        if (self.manual_center is None or self.manual_p1 is None
                or self.manual_p2 is None):
            return
        p1 = np.array(self.manual_p1, dtype=np.float64)
        p2 = np.array(self.manual_p2, dtype=np.float64)
        d = p2 - p1
        L2 = float(d @ d)
        if L2 < 1e-12:
            return
        c = np.array(self.manual_center, dtype=np.float64)
        self._mdrag_t = min(max(float(((c - p1) @ d) / L2), 0.0), 1.0)
        # Only drag the circle-X along if it is still at the placed Centre-X.
        self._mdrag_sync = (abs(self.center_u - c[0]) < 1e-4
                            and abs(self.center_v - c[1]) < 1e-4)

    def mousePressEvent(self, ev):
        if self.img is None:
            return
        if self.curve_mode and self.curve_press(ev):
            return
        if ev.button() != Qt.LeftButton:
            return

        # Manual Center-X picking (3-click sequence).
        #   mode 1: waiting for first side click
        #   mode 2: first side set; rubber-band to cursor; waiting for second side
        #   mode 3: both sides set; Circle-X slides on line; waiting for final click
        if self.manual_mode in (1, 2, 3):
            p = self.widget_to_img_norm(ev.pos())
            if p is None:
                return
            u, v = p
            if self.manual_mode == 1:
                self.manual_p1 = (u, v)
                self.manual_cursor = (u, v)
                self.manual_mode = 2
                self.editor.auto_center_btn.setText("Click side 2...")
                self.update()
                return
            if self.manual_mode == 2:
                self.manual_p2 = (u, v)
                self.manual_center = self._project_onto_manual_line(u, v)
                self.center_u, self.center_v = self.manual_center
                self.manual_mode = 3
                self.editor.auto_center_btn.setText("Click Center-X...")
                self.update()
                return
            if self.manual_mode == 3:
                self.manual_center = self._project_onto_manual_line(u, v)
                self.center_u, self.center_v = self.manual_center
                self.manual_mode = 0
                self.manual_cursor = None
                # Keep manual_p1 / manual_p2 / manual_center for Auto-fit.
                self.editor._on_manual_center_finished()
                self.editor.refresh_ratio()
                self.update()
                return

        self.drag_target = self._pick(ev.pos())
        if self.drag_target in ('manual_p1', 'manual_p2'):
            self._begin_manual_drag()
        self.update()

    def mouseMoveEvent(self, ev):
        if self.img is None:
            return

        # Live rubber-band / sliding X while in manual pick modes.
        if self.manual_mode in (1, 2, 3):
            p = self.widget_to_img_norm(ev.pos())
            if p is not None:
                self.manual_cursor = p
                if self.manual_mode == 3 and self.manual_p1 is not None and self.manual_p2 is not None:
                    # Slide Circle-X along the fixed line.
                    self.manual_center = self._project_onto_manual_line(p[0], p[1])
                    self.center_u, self.center_v = self.manual_center
                self.update()
            return

        if self.drag_target is None:
            self.curve_track_cursor(ev)
            return
        p = self.widget_to_img_norm(ev.pos())
        if p is None:
            return
        u, v = p

        if self.drag_target == 'center':
            if self.curve_mode:
                q = self.project_onto_narrowest(u, v)
                if q is not None:
                    self.center_u, self.center_v = q
                    self._center_user_set = True
            else:
                self.center_u = u
                self.center_v = v
        elif (self.drag_target[:2] in ('cA', 'cB')
              or self.drag_target.startswith('hip')
              or self.drag_target.startswith('top')):
            self.curve_drag(self.drag_target, u, v)
        elif self.drag_target.startswith('protect'):
            idx = int(self.drag_target[len('protect'):])
            self.protect_pts[idx] = (u, v)
        elif self.drag_target == 'push':
            self.push_u = u
            self.push_v = v
        elif self.drag_target == 'push2':
            self.push2_u = u
            self.push2_v = v
        elif self.drag_target == 'corner_TL':
            self.corner_TL = (u, v)
        elif self.drag_target == 'corner_TR':
            self.corner_TR = (u, v)
        elif self.drag_target == 'corner_BR':
            self.corner_BR = (u, v)
        elif self.drag_target == 'corner_BL':
            self.corner_BL = (u, v)

        elif self.drag_target in ('manual_p1', 'manual_p2'):
            if self.drag_target == 'manual_p1':
                self.manual_p1 = (u, v)
            else:
                self.manual_p2 = (u, v)
            if (self._mdrag_t is not None and self.manual_p1 is not None
                    and self.manual_p2 is not None):
                p1 = np.array(self.manual_p1, dtype=np.float64)
                p2 = np.array(self.manual_p2, dtype=np.float64)
                q = p1 + self._mdrag_t * (p2 - p1)
                self.manual_center = (float(q[0]), float(q[1]))
                if self._mdrag_sync:
                    self.center_u, self.center_v = self.manual_center

        elif self.drag_target in ('waist_top_L', 'waist_top_R'):
            TL = np.array(self.corner_TL, dtype=np.float64)
            TR = np.array(self.corner_TR, dtype=np.float64)
            d = TR - TL
            denom = float(d @ d)
            if denom > 1e-9:
                t = float(((np.array([u, v]) - TL) @ d) / denom)
                t = min(max(t, 0.0), 1.0)
                if self.drag_target == 'waist_top_L':
                    self.waist_t_L = min(t, self.waist_t_R - 0.01)
                else:
                    self.waist_t_R = max(t, self.waist_t_L + 0.01)

        elif self.drag_target in ('hip_bot_L', 'hip_bot_R'):
            BL = np.array(self.corner_BL, dtype=np.float64)
            BR = np.array(self.corner_BR, dtype=np.float64)
            d = BR - BL
            denom = float(d @ d)
            if denom > 1e-9:
                t = float(((np.array([u, v]) - BL) @ d) / denom)
                t = min(max(t, 0.0), 1.0)
                if self.drag_target == 'hip_bot_L':
                    self.hip_t_L = min(t, self.hip_t_R - 0.01)
                else:
                    self.hip_t_R = max(t, self.hip_t_L + 0.01)

        self.editor.refresh_ratio()
        self.update()

    def mouseReleaseEvent(self, ev):
        was_drag = self.drag_target is not None
        self.drag_target = None
        # Recompute geometric narrowest only after a drag ends (avoids stutter).
        if was_drag and self.curve_mode:
            self._update_geometric_waist()
            try:
                self.editor.refresh_ratio()
            except AttributeError:
                pass
        self.update()

    def _project_onto_manual_line(self, u, v):
        """Project (u,v) onto the segment manual_p1--manual_p2 and return the
        clamped point in image-normalized coordinates."""
        if self.manual_p1 is None or self.manual_p2 is None:
            return (u, v)
        p1 = np.array(self.manual_p1, dtype=np.float64)
        p2 = np.array(self.manual_p2, dtype=np.float64)
        d = p2 - p1
        L2 = float(d @ d)
        if L2 < 1e-12:
            return tuple(p1)
        t = float(((np.array([u, v]) - p1) @ d) / L2)
        t = min(max(t, 0.0), 1.0)
        q = p1 + t * d
        return (float(q[0]), float(q[1]))

    def ratio_values(self):
        if self.img is None:
            return (0.0, 0.0, 0.0)
        if self.curve_mode:
            waist_px, hip_px, ratio, _top, _wtr = self.curve_ratio_values()
            return (waist_px, hip_px, ratio)
        w, h = self.img_w, self.img_h

        (tuL, tvL), (tuR, tvR) = self.waist_top_points()
        (huL, hvL), (huR, hvR) = self.hip_bottom_points()

        # Waist width: perpendicular distance between the two waist guides.
        # Guides are parallel (see waist_guide_direction), so their
        # separation is the dot separation projected onto the direction
        # perpendicular to them, which is the top-edge direction.
        TLx = self.corner_TL[0] * w; TLy = self.corner_TL[1] * h
        TRx = self.corner_TR[0] * w; TRy = self.corner_TR[1] * h
        tdx = TRx - TLx; tdy = TRy - TLy
        tl = max((tdx*tdx + tdy*tdy) ** 0.5, 1e-9)
        tux, tuy = tdx/tl, tdy/tl
        wLx = tuL * w; wLy = tvL * h
        wRx = tuR * w; wRy = tvR * h
        waist_px = float(abs((wRx - wLx) * tux + (wRy - wLy) * tuy))

        # Hip: same idea using the bottom-edge direction.
        BLx = self.corner_BL[0] * w; BLy = self.corner_BL[1] * h
        BRx = self.corner_BR[0] * w; BRy = self.corner_BR[1] * h
        bdx = BRx - BLx; bdy = BRy - BLy
        bl = max((bdx*bdx + bdy*bdy) ** 0.5, 1e-9)
        bux, buy = bdx/bl, bdy/bl
        hLx = huL * w; hLy = hvL * h
        hRx = huR * w; hRy = hvR * h
        hip_px = float(abs((hRx - hLx) * bux + (hRy - hLy) * buy))

        ratio = waist_px / hip_px if hip_px > 1e-6 else 0.0
        return (waist_px, hip_px, ratio)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self.qpix is None:
            return

        aw, ah = self.width(), self.height()
        iw, ih = self.qpix.width(), self.qpix.height()
        scale = min(aw / iw, ah / ih)
        dw, dh = int(iw * scale), int(ih * scale)
        self.disp_w, self.disp_h = dw, dh
        self.disp_x = (aw - dw) // 2
        self.disp_y = (ah - dh) // 2

        p = QPainter(self)
        p.drawPixmap(self.disp_x, self.disp_y, dw, dh, self.qpix)
        p.setRenderHint(QPainter.Antialiasing, True)

        (tuL, tvL), (tuR, tvR) = self.waist_top_points()
        (huL, hvL), (huR, hvR) = self.hip_bottom_points()

        pts = [self.corner_TL, self.corner_TR, self.corner_BR, self.corner_BL]

        cw = self.img_norm_to_widget(self.center_u, self.center_v)

        if self.guides_visible and not self.curve_mode:
            p.setPen(QPen(QColor(80, 200, 255), 2, Qt.DashLine))
            for i in range(4):
                a = self.img_norm_to_widget(*pts[i])
                b = self.img_norm_to_widget(*pts[(i + 1) % 4])
                p.drawLine(a, b)

            p.setPen(QPen(self.WAIST_GUIDE_COLOR, 2, Qt.DashLine))
            for ((su, sv), (eu, ev_)) in self.waist_guides():
                p.drawLine(self.img_norm_to_widget(su, sv),
                           self.img_norm_to_widget(eu, ev_))

            if self.center_visible:
                p.setPen(QPen(QColor(200, 200, 200, 80), 1, Qt.DotLine))
                for cu, cv in pts:
                    p.drawLine(cw, self.img_norm_to_widget(cu, cv))

            if self.debug_line is not None and self.debug_line_visible:
                plu, plv, pru, prv = self.debug_line
                p.setPen(QPen(QColor(255, 60, 60, 230), 2, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawLine(self.img_norm_to_widget(plu, plv),
                           self.img_norm_to_widget(pru, prv))

            # Manual Center-X rubber-band / fixed line.
            if self.manual_mode >= 2 and self.manual_p1 is not None:
                p1w = self.img_norm_to_widget(*self.manual_p1)
                if self.manual_mode == 2 and self.manual_cursor is not None:
                    # Rubber-band from first side to cursor.
                    p2w = self.img_norm_to_widget(*self.manual_cursor)
                elif self.manual_p2 is not None:
                    p2w = self.img_norm_to_widget(*self.manual_p2)
                else:
                    p2w = None
                if p2w is not None:
                    # Just the line while picking. The red end dots only
                    # appear once the Centre-X has been placed (below).
                    p.setPen(QPen(QColor(255, 60, 60, 230), 2, Qt.DashLine))
                    p.setBrush(Qt.NoBrush)
                    p.drawLine(p1w, p2w)
            elif self.manual_mode == 0 and self.manual_p1 is not None and self.manual_p2 is not None:
                # Keep the finished manual line visible (dimmer) after selection.
                p1w = self.img_norm_to_widget(*self.manual_p1)
                p2w = self.img_norm_to_widget(*self.manual_p2)
                p.setPen(QPen(QColor(255, 60, 60, 140), 2, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawLine(p1w, p2w)

            if self.torso_center_visible:
                # Hip-dot -> opposite-waist-dot diagonals, dotted white in
                # the same style as the corner-fan lines. Their crossing is
                # a robust visual centre for leaning / side poses because
                # it is anchored to the measured waist and hip rather than
                # to the bounding box.
                p.setPen(QPen(QColor(255, 255, 255, 160), 1, Qt.DotLine))
                p.drawLine(self.img_norm_to_widget(huL, hvL),   # left hip
                           self.img_norm_to_widget(tuR, tvR))   # -> right waist
                p.drawLine(self.img_norm_to_widget(huR, hvR),   # right hip
                           self.img_norm_to_widget(tuL, tvL))   # -> left waist

        if self.push_enabled and self.push2_enabled and self.pancake_visible:
            Yx = self.push_u * self.disp_w + self.disp_x
            Yy = self.push_v * self.disp_h + self.disp_y
            Bx = self.push2_u * self.disp_w + self.disp_x
            By = self.push2_v * self.disp_h + self.disp_y

            mx = 0.5 * (Yx + Bx)
            my = 0.5 * (Yy + By)

            vx = Bx - Yx
            vy = By - Yy
            L = max((vx * vx + vy * vy) ** 0.5, 1e-6)
            ux, uy = vx / L, vy / L
            nx, ny = -uy, ux

            half = L / 2.0

            corners = [
                QPoint(int(mx - half * ux), int(my - half * uy)),
                QPoint(int(mx + half * nx), int(my + half * ny)),
                QPoint(int(mx + half * ux), int(my + half * uy)),
                QPoint(int(mx - half * nx), int(my - half * ny)),
            ]

            p.setPen(QPen(QColor(200, 200, 200, 200), 2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            for i in range(4):
                p.drawLine(corners[i], corners[(i + 1) % 4])

            p.setPen(QPen(QColor(255, 255, 255, 220), 2, Qt.DashLine))
            p.drawLine(corners[1], corners[3])

            yw = self.img_norm_to_widget(self.push_u, self.push_v)
            bw = self.img_norm_to_widget(self.push2_u, self.push2_v)
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(self.PUSH_COLOR)
            p.drawEllipse(yw, self.PUSH_R, self.PUSH_R)
            p.setBrush(self.PUSH2_COLOR)
            p.drawEllipse(bw, self.PUSH2_R, self.PUSH2_R)

        zones = self.protect_active_points()
        if zones:
            p.save()
            rpx = int(self.protect_radius_px() * (self.disp_w / max(self.img_w, 1)))
            p.setFont(QFont("Sans", 8, QFont.Bold))
            for i, (zu, zv) in enumerate(zones):
                pw = self.img_norm_to_widget(zu, zv)
                if rpx > 0:
                    p.setPen(QPen(self.PROTECT_COLOR, 2, Qt.DashLine))
                    p.setBrush(self.PROTECT_ZONE_COLOR)
                    p.drawEllipse(pw, rpx, rpx)
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.setBrush(self.PROTECT_COLOR)
                p.drawEllipse(pw, self.PROTECT_R, self.PROTECT_R)
                if len(zones) > 1:
                    p.setPen(QColor(0, 0, 0))
                    p.drawText(pw.x() - 3, pw.y() + 4, str(i + 1))
            p.restore()

        if self.guides_visible and not self.curve_mode:
            # Stacking order, bottom to top: white box corners, red Manual end
            # dots (draggable, shown once the Centre-X is placed), then the
            # black measurement dots, so a black dot is never hidden under a
            # white one.
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 180))
            for cu, cv in pts:
                p.drawEllipse(self.img_norm_to_widget(cu, cv), self.HANDLE_R, self.HANDLE_R)

            if (self.manual_mode == 0 and self.manual_p1 is not None
                    and self.manual_p2 is not None):
                p.setPen(QPen(QColor(255, 255, 255), 2))
                p.setBrush(QColor(255, 60, 60, 220))
                for q in (self.manual_p1, self.manual_p2):
                    p.drawEllipse(self.img_norm_to_widget(q[0], q[1]),
                                  self.MANUAL_R, self.MANUAL_R)

            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(QColor(0, 0, 0))
            for (u, v) in ((tuL, tvL), (tuR, tvR)):
                p.drawEllipse(self.img_norm_to_widget(u, v),
                              self.MEAS_R, self.MEAS_R)
            for (u, v) in ((huL, hvL), (huR, hvR)):
                p.drawEllipse(self.img_norm_to_widget(u, v),
                              self.MEAS_R, self.MEAS_R)

        if self.center_visible and not self.curve_mode:
            p.setPen(QPen(self.CENTER_COLOR, 3))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(cw, self.CENTER_R, self.CENTER_R)
            r = self.CENTER_R
            p.drawLine(cw.x() - r, cw.y() - r, cw.x() + r, cw.y() + r)
            p.drawLine(cw.x() - r, cw.y() + r, cw.x() + r, cw.y() - r)

        if self.curve_mode:
            self._paint_curve(p)
        self._paint_target(p)

        if self.curve_mode:
            waist_px, hip_px, ratio, top_px, wtr = self.curve_ratio_values()
        else:
            waist_px, hip_px, ratio = self.ratio_values()
            top_px, wtr = 0.0, 0.0
        p.setFont(QFont("Monospace", 12, QFont.Bold))
        metrics = p.fontMetrics()
        th = metrics.height()
        lines = [f"waist/hip = {ratio:.3f}"]
        if self.curve_mode:
            lines.append(f"waist/top = {wtr:.3f}")
        bx = self.disp_x + self.disp_w - 20
        by = self.disp_y + 12
        for i, txt in enumerate(lines):
            tw = metrics.horizontalAdvance(txt)
            x = self.disp_x + self.disp_w - tw - 20
            y = by + i * (th + 6)
            p.fillRect(x - 6, y, tw + 12, th + 4, QColor(0, 0, 0, 160))
            p.setPen(QColor(255, 255, 255))
            p.drawText(x, y + th - 2, txt)

        # Manual Center-X: a second, red estimate from the red line. It stays
        # while the Manual method is selected, and follows the dots live.
        if self.manual_method_active() and not self.curve_mode:
            _, hip_px, _ = self.ratio_values()
            q2 = self.manual_p2
            if self.manual_mode == 2 and self.manual_cursor is not None:
                q2 = self.manual_cursor              # live while picking side 2
            if self.manual_p1 is not None and q2 is not None and hip_px > 1e-6:
                wpx = float(np.hypot((q2[0] - self.manual_p1[0]) * self.img_w,
                                     (q2[1] - self.manual_p1[1]) * self.img_h))
                txt2 = f"manual est = {wpx / hip_px:.3f}"
            else:
                txt2 = "manual est = ---"
            tw2 = metrics.horizontalAdvance(txt2)
            bx2 = self.disp_x + self.disp_w - tw2 - 20
            by2 = by + th + 8
            p.fillRect(bx2 - 6, by2, tw2 + 12, th + 4, QColor(0, 0, 0, 160))
            p.setPen(QColor(255, 70, 70))
            p.drawText(bx2, by2 + th - 2, txt2)

        p.end()

    def _paint_target(self, p):
        """Dotted white lines: where the body outline ends up after the pull,
        between the T and H dots (curve pull) or between the box's top and
        bottom edge (box squeeze). Follows the 'show guides' switch."""
        if not self.guides_visible or self.img is None:
            return
        fn = getattr(self.editor, "target_curves_for_paint", None)
        if fn is None:
            return
        tc = fn(self.drag_target is not None)
        if not tc:
            return
        w, h = max(self.img_w, 1), max(self.img_h, 1)
        p.setPen(QPen(QColor(255, 255, 255, 240), 2, Qt.DotLine))
        p.setBrush(Qt.NoBrush)
        for side in tc["sides"]:
            wpts = [self.img_norm_to_widget(x / w, y / h) for x, y in side["dst"]]
            for i in range(len(wpts) - 1):
                p.drawLine(wpts[i], wpts[i + 1])

    # ---------- curve pull: drawing, pairing, dragging ----------
    # States (c_state): 0 idle (dots can be dragged), 1 drawing curve A,
    # 2 drawing curve B, 3 pairing dots, 4 picking the narrowest line.
    CURVE_DOT_R = 7
    CURVE_A_COLOR = QColor(80, 200, 255)
    CURVE_B_COLOR = QColor(255, 170, 60)

    def _cstatus(self, text):
        try:
            self.editor.set_curve_status(text)
        except AttributeError:
            pass

    def sorted_pairs(self):
        """Pull lines (ia, ib), ordered along curve A."""
        return sorted(self.c_pairs)

    def curve_pts_px(self, which):
        pts = self.cA if which == 'A' else self.cB
        return np.array(pts, dtype=np.float64).reshape(-1, 2) * [max(self.img_w, 1), max(self.img_h, 1)]

    def waist_pair(self):
        """The pull-line pair used as waist for the CurveRig envelope.
        Manual pick wins; otherwise the pair whose midpoint is closest to the
        geometric narrowest (or simply the shortest pair)."""
        pairs = self.sorted_pairs()
        if not pairs:
            return None
        if self.c_waist in pairs:
            return self.c_waist
        A = self.curve_pts_px('A')
        B = self.curve_pts_px('B')
        if self.c_waist_geom is not None:
            mid_g = 0.5 * (self.c_waist_geom[0] + self.c_waist_geom[1])
            mids = 0.5 * (A[[p[0] for p in pairs]] + B[[p[1] for p in pairs]])
            d2 = np.sum((mids - mid_g) ** 2, axis=1)
            return pairs[int(np.argmin(d2))]
        lens = [float(np.linalg.norm(A[ia] - B[ib])) for ia, ib in pairs]
        return pairs[int(np.argmin(lens))]

    def waist_points_px(self):
        """Endpoints of the narrowest waist line in image pixels.
        Prefers the geometric (Hermite-curve) narrowest when available and
        no manual pair has been picked; otherwise the chosen / shortest pair."""
        if self.c_waist_geom is not None and self.c_waist is None:
            return np.asarray(self.c_waist_geom, dtype=np.float64)
        wp = self.waist_pair()
        if wp is None:
            return None
        return np.array([self.curve_pts_px('A')[wp[0]], self.curve_pts_px('B')[wp[1]]])

    @staticmethod
    def _point_segment_dist(p, a, b):
        """Closest point on segment a--b to p. Returns (distance, point)."""
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-12:
            return float(np.linalg.norm(p - a)), a.copy()
        t = float(np.clip(((p - a) @ ab) / L2, 0.0, 1.0))
        q = a + t * ab
        return float(np.linalg.norm(p - q)), q

    def _sample_curve_px(self, which, n_per=24):
        """Dense samples along the Hermite curve through the dots, in pixels."""
        pts = self.curve_pts_px(which)
        if len(pts) < 2:
            return pts
        a = np.linspace(0.0, len(pts) - 1.0, (len(pts) - 1) * n_per + 1)
        return hermite_curve(pts, a)

    # ---------- "Override curve": projected flatten spans + pull magnifiers ----------
    def override_spans(self, which):
        """Override spans (i, j) with i < j (0-based dot indices on curve
        'A' or 'B'): the PROJECTED curve is straightened between these dots
        (the flatten itself happens inside CurveRig via the chord projection)."""
        return list(getattr(self, "c_overrides", {}).get(which, []))

    def magnifier_entries(self):
        """Active pull magnifiers as [(which, i, factor)], sorted."""
        out = []
        for which in ("A", "B"):
            for i, m in sorted((self.c_mag.get(which) or {}).items()):
                out.append((which, int(i), float(m)))
        return out

    def set_curve_overrides_text(self, text):
        """Store the raw text; the actual parsing happens in
        _apply_overrides_text() (called from curve_changed, so the entries are
        always validated against the current dot counts)."""
        self.c_overrides_text = text or ""

    def _apply_overrides_text(self):
        """Parse the override text into flatten spans and pull magnifiers.
        Comma-separated entries, the two forms mixed freely:
          'O7 O8'  two dot refs -> flatten span between them: the PROJECTED
                   curve between the dots is straightened to the chord
                   (amount = Pancake strength, 0..1)
          'B6 2'   dot + factor -> pull magnifier: the pull near that dot is
                   multiplied by the factor (2 = twice as far towards the
                   centre; <1 softens; 0 freezes it; cap 10)
        Letters: O/orange -> curve B, B/blue (also C/cyan, A) -> curve A.
        Dot numbers are the 1-based numbers drawn on the dots. Entries whose
        dots do not currently exist are dropped until they exist again."""
        self.c_overrides = {"A": [], "B": []}
        self.c_mag = {"A": {}, "B": {}}
        self._overrides_bad = []
        text = getattr(self, "c_overrides_text", "") or ""

        def parse_ref(tok):
            m = re.match(r"^([A-Za-z]+)\D*(\d+)$", tok)
            if not m:
                return None
            letter = m.group(1).strip().lower()
            if letter.startswith("o"):                   # orange -> curve B
                which = "B"
            elif letter.startswith(("b", "c", "a")):     # blue/cyan -> curve A
                which = "A"
            else:
                return None
            i = int(m.group(2)) - 1
            n = len(self.cA if which == "A" else self.cB)
            if not (0 <= i < n):
                return None
            return (which, i)

        def parse_factor(tok):
            t = tok.lower().strip("x*")                  # allow 2x / x2 / *2
            try:
                v = float(t)
            except ValueError:
                return None
            return float(min(max(v, 0.0), 10.0))

        for chunk in re.split(r"[,;]+", text):
            chunk = chunk.strip()
            if not chunk:
                continue
            toks = [t for t in re.split(r"[\s\-=_:x*X×]+", chunk) if t]
            if len(toks) != 2:
                self._overrides_bad.append(chunk)
                continue
            r1, r2 = parse_ref(toks[0]), parse_ref(toks[1])
            if r1 is not None and r2 is not None:
                (w1, i1), (w2, i2) = r1, r2
                if w1 != w2 or i1 == i2:
                    self._overrides_bad.append(chunk)
                    continue
                i, j = (i1, i2) if i1 < i2 else (i2, i1)
                self.c_overrides[w1].append((i, j))
                continue
            mag = None
            if r1 is not None and r2 is None:
                mag = (r1[0], r1[1], parse_factor(toks[1]))
            elif r1 is None and r2 is not None:
                mag = (r2[0], r2[1], parse_factor(toks[0]))
            if mag is not None and mag[2] is not None:
                self.c_mag[mag[0]][mag[1]] = mag[2]
                continue
            self._overrides_bad.append(chunk)

    def _update_geometric_waist(self):
        """True shortest distance between the two smooth Hermite curves
        (not the straight chords between control dots). Samples each curve
        densely, then finds the minimum point-to-segment distance both ways.
        Called after mouse release / discrete edits, not while dragging."""
        if len(self.cA) < 2 or len(self.cB) < 2:
            self.c_waist_geom = None
            return
        A = self._sample_curve_px('A', n_per=24)
        B = self._sample_curve_px('B', n_per=24)
        if len(A) < 2 or len(B) < 2:
            self.c_waist_geom = None
            return
        best_d = None
        best = None
        # Every sample on A -> closest point on every B segment
        for i in range(len(A)):
            for j in range(len(B) - 1):
                d, q = self._point_segment_dist(A[i], B[j], B[j + 1])
                if best_d is None or d < best_d:
                    best_d = d
                    best = (A[i].copy(), q)
        # Every sample on B -> closest point on every A segment
        for j in range(len(B)):
            for i in range(len(A) - 1):
                d, q = self._point_segment_dist(B[j], A[i], A[i + 1])
                if best_d is None or d < best_d:
                    best_d = d
                    best = (q, B[j].copy())
        if best is None or best_d is None:
            self.c_waist_geom = None
            return
        self.c_waist_geom = np.array([best[0], best[1]], dtype=np.float64)
        # Keep circle-X on the (possibly moved) narrowest line; prefer the
        # diagonal-intersection default when it has not been hand-placed yet.
        if not getattr(self, "_center_user_set", False):
            self.snap_center_to_narrowest(prefer_intersection=True)
        else:
            self.snap_center_to_narrowest(prefer_intersection=False)


    def curve_diagonal_endpoints(self):
        """Underarm↔opposite-hip corners of the delimiter dots: each T dot to
        the H dot on the OTHER curve (instead of the curves' first/last
        dots). Which curve a T/H dot sits on is decided by proximity to the
        drawn curves (the dots snap onto any numbered dot), so a T dot
        snapped onto e.g. an orange dot still pairs with the opposite side's
        H dot. Returns ((T dot, opposing H dot), (T dot, opposing H dot))
        or None. At the default placement (T = first dots, H = last dots)
        these are exactly the old A0↔B-last / B0↔A-last diagonals."""
        if len(self.cA) < 2 or len(self.cB) < 2:
            return None
        wh = np.array([max(self.img_w, 1), max(self.img_h, 1)], dtype=np.float64)
        A = self.curve_pts_px('A')
        B = self.curve_pts_px('B')

        def side_of(uv):
            p = np.asarray(uv, dtype=np.float64) * wh
            return ('A' if float(np.min(np.hypot(*(A - p).T)))
                         <= float(np.min(np.hypot(*(B - p).T))) else 'B')

        t_sides = [side_of(q) for q in self.c_top]
        h_sides = [side_of(q) for q in self.c_hip]
        used, out = set(), []
        for i, t in enumerate(self.c_top):
            pick = None
            for j in range(len(self.c_hip)):
                if j in used:
                    continue
                if h_sides[j] != t_sides[i]:       # H dot on the opposite curve
                    pick = j
                    break
            if pick is None:                       # sides do not alternate: index order
                pick = next(j for j in range(len(self.c_hip)) if j not in used)
            used.add(pick)
            out.append((t, self.c_hip[pick]))
        return tuple(out)

    def curve_diagonal_intersection(self):
        """Crossing of the two underarm↔hip diagonals, image-normalized, or None."""
        ends = self.curve_diagonal_endpoints()
        if ends is None:
            return None
        (a0, b1), (b0, a1) = ends
        p1 = np.array(a0, dtype=np.float64)
        p2 = np.array(b1, dtype=np.float64)
        p3 = np.array(b0, dtype=np.float64)
        p4 = np.array(a1, dtype=np.float64)
        d1 = p2 - p1
        d2 = p4 - p3
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            return tuple(0.5 * (p1 + p2))
        # p1 + s*d1 = p3 + u*d2
        s = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
        q = p1 + s * d1
        return (float(q[0]), float(q[1]))

    def project_onto_narrowest(self, u, v):
        """Project (u,v) image-normalized onto the current narrowest segment.
        Returns (u,v) on the segment, or None if no waist line."""
        wp = self.waist_points_px()
        if wp is None:
            return None
        w, h = max(self.img_w, 1), max(self.img_h, 1)
        p1 = wp[0] / np.array([w, h], dtype=np.float64)
        p2 = wp[1] / np.array([w, h], dtype=np.float64)
        d = p2 - p1
        L2 = float(d @ d)
        if L2 < 1e-16:
            return (float(p1[0]), float(p1[1]))
        t = float(np.clip(((np.array([u, v]) - p1) @ d) / L2, 0.0, 1.0))
        q = p1 + t * d
        return (float(q[0]), float(q[1]))

    def narrowest_bias(self):
        """Where the circle-X sits on the narrowest line: 0 = curve A end,
        1 = curve B end. Defaults to 0.5 if unknown."""
        wp = self.waist_points_px()
        if wp is None:
            return 0.5
        w, h = max(self.img_w, 1), max(self.img_h, 1)
        p1 = wp[0] / np.array([w, h], dtype=np.float64)  # A side
        p2 = wp[1] / np.array([w, h], dtype=np.float64)  # B side
        d = p2 - p1
        L2 = float(d @ d)
        if L2 < 1e-16:
            return 0.5
        c = np.array([self.center_u, self.center_v], dtype=np.float64)
        return float(np.clip(((c - p1) @ d) / L2, 0.0, 1.0))

    def snap_center_to_narrowest(self, prefer_intersection=True):
        """Place circle-X on the narrowest line. If prefer_intersection, use
        the point closest to the underarm↔hip diagonal crossing; otherwise
        keep the current centre projected onto the line."""
        wp = self.waist_points_px()
        if wp is None:
            return
        if prefer_intersection:
            cross = self.curve_diagonal_intersection()
            if cross is not None:
                q = self.project_onto_narrowest(*cross)
                if q is not None:
                    self.center_u, self.center_v = q
                    return
        q = self.project_onto_narrowest(self.center_u, self.center_v)
        if q is not None:
            self.center_u, self.center_v = q

    def curve_key(self, w, h, waist_k):
        return (tuple(self.cA), tuple(self.cB), tuple(self.c_pairs), waist_k,
                round(float(self.c_reach), 4), round(float(self.c_hold), 4),
                round(float(self.narrowest_bias()), 4),
                tuple(self.c_top), tuple(self.c_hip), w, h,
                tuple(self.override_spans('A')), tuple(self.override_spans('B')))

    def curve_ratio_values(self):
        w, h = max(self.img_w, 1), max(self.img_h, 1)
        wp = self.waist_points_px()
        if self.c_moved is not None:
            waist_px = float(np.linalg.norm(self.c_moved[1] - self.c_moved[0]))
        elif wp is not None:
            waist_px = float(np.linalg.norm(wp[1] - wp[0]))
        else:
            waist_px = 0.0
        hp = np.array(self.c_hip, dtype=np.float64) * [w, h]
        hip_px = float(np.linalg.norm(hp[1] - hp[0]))
        ratio = waist_px / hip_px if hip_px > 1e-6 else 0.0
        tp = np.array(self.c_top, dtype=np.float64) * [w, h]
        top_px = float(np.linalg.norm(tp[1] - tp[0]))
        wtr = waist_px / top_px if top_px > 1e-6 else 0.0
        return (waist_px, hip_px, ratio, top_px, wtr)

    def default_top(self):
        """Put the black T dots on the first (top) dots of each curve until moved."""
        if self.c_top_set:
            return
        if len(self.cA) < 1 or len(self.cB) < 1:
            return
        self.c_top = [tuple(self.cA[0]), tuple(self.cB[0])]

    def default_hip(self):
        """Put the black hip dots on the LAST dots of each curve (until you
        move them): the hip line is the bottom end of the curves."""
        if self.c_hip_set:
            return
        if len(self.cA) < 1 or len(self.cB) < 1:
            return
        self.c_hip = [tuple(self.cA[-1]), tuple(self.cB[-1])]

    def curve_changed(self):
        self._apply_overrides_text()
        self.c_moved = None
        # Discrete edit (not a live drag): refresh geometric narrowest.
        self._update_geometric_waist()
        try:
            self.editor.refresh_ratio()
        except AttributeError:
            pass
        self.update()

    # --- state changes ---
    def curve_begin_draw(self):
        self.cA, self.cB, self.c_pairs = [], [], []
        self.c_waist = None
        self.c_waist_geom = None
        self.c_hip_set = False
        self.c_top_set = False
        self._center_user_set = False
        self.c_pending = None
        self._draw_pending = True   # fresh draw session: overrides blank on completion
        self.c_state = 1
        self.setCursor(Qt.CrossCursor)
        self._cstatus("Curve A: click points along one side of the waist (top to bottom). "
                      "Right-click = undo, Enter or double-click = finish.")
        self.curve_changed()

    def curve_begin_pair(self):
        if len(self.cA) < 2 or len(self.cB) < 2:
            self._cstatus("Draw both curves first.")
            return
        self.c_state = 3
        self.c_pending = None
        self.setCursor(Qt.CrossCursor)
        self._cstatus("Pairing: click a dot on one curve, then the dot facing it on "
                      "the other curve. Right-click a dot to remove its line. Enter = done.")
        self.update()

    def curve_begin_waist(self):
        if len(self.sorted_pairs()) < 2:
            self._cstatus("Make at least two pull lines first.")
            return
        self.c_state = 4
        self.setCursor(Qt.CrossCursor)
        self._cstatus("Click the pull line that is the narrowest point of the waist. "
                      "('Find narrowest line' re-runs the automatic search.)")
        self.update()

    def curve_pair_in_order(self):
        """Initial pairing after drawing: the i-th dot of curve A is paired
        with the i-th dot of curve B, one-to-one, in the order the dots were
        drawn (both curves top to bottom — the white dashed guide while
        drawing curve B shows exactly these pairings). Extra dots on either
        curve stay unpaired. Returns True when a pairing was made."""
        nA, nB = len(self.cA), len(self.cB)
        if nA < 2 or nB < 2:
            return False
        self.c_pairs = [(i, i) for i in range(min(nA, nB))]
        self.default_hip()
        self.default_top()
        self._cstatus(
            "%d pull lines made (dots paired in draw order; extras left "
            "unpaired). The geometric narrowest is found automatically; "
            "override it with 'Pick narrowest line', re-find it with 'Find "
            "narrowest line', or re-pair with 'Auto-pair dots in order'. "
            "All dots can be dragged." % len(self.c_pairs))
        self.curve_changed()
        return True

    def curve_auto_pair(self):
        """Pair dots by relative distance down each curve, with an extra bias
        near the waist so pull lines stay more parallel to the geometric
        narrowest (red dashed line). One-to-one only: every dot ends up in at
        most one pull line (cheapest candidate pairs first); extra dots on
        either curve stay unpaired. ('Auto-pair dots in order' button.)"""
        nA, nB = len(self.cA), len(self.cB)
        if nA < 2 or nB < 2:
            return False
        A = self.curve_pts_px('A')
        B = self.curve_pts_px('B')
        # Orient B so its ends are closer to A's ends.
        same = float(np.linalg.norm(A[0] - B[0]) + np.linalg.norm(A[-1] - B[-1]))
        rev  = float(np.linalg.norm(A[0] - B[-1]) + np.linalg.norm(A[-1] - B[0]))
        if rev < same:
            self.cB = self.cB[::-1]
            B = B[::-1]

        def params(P):
            seg = np.maximum(np.hypot(*np.diff(P, axis=0).T), 1e-6)
            tau = np.concatenate([[0.0], np.cumsum(seg)])
            return tau / max(float(tau[-1]), 1e-9)

        sa = params(A)
        sb = params(B)

        # Approximate geometric narrowest from dense Hermite samples so we can
        # bias pair directions toward it (especially near the waist).
        waist_dir = None
        s_waist = 0.5
        try:
            As = self._sample_curve_px('A', n_per=16)
            Bs = self._sample_curve_px('B', n_per=16)
            # Re-orient sample B to match oriented B above (same flip).
            if rev < same:
                # _sample_curve_px reads self.cB which was already flipped
                pass
            best_d, best_ab = None, None
            for i in range(len(As)):
                for j in range(len(Bs) - 1):
                    d, q = self._point_segment_dist(As[i], Bs[j], Bs[j + 1])
                    if best_d is None or d < best_d:
                        best_d, best_ab = d, (As[i], q)
            for j in range(len(Bs)):
                for i in range(len(As) - 1):
                    d, q = self._point_segment_dist(Bs[j], As[i], As[i + 1])
                    if best_d is None or d < best_d:
                        best_d, best_ab = d, (q, Bs[j])
            if best_ab is not None:
                va, vb = best_ab
                dvec = vb - va
                ln = float(np.linalg.norm(dvec))
                if ln > 1e-6:
                    waist_dir = dvec / ln
                # Arc-parameter of waist ≈ average of nearest A/B control params
                ia = int(np.argmin(np.sum((A - va) ** 2, axis=1)))
                ib = int(np.argmin(np.sum((B - vb) ** 2, axis=1)))
                s_waist = 0.5 * (float(sa[ia]) + float(sb[ib]))
        except Exception:
            waist_dir = None

        def pair_cost(i, j):
            # Arc-parameter mismatch (primary).
            cost = abs(float(sa[i]) - float(sb[j]))
            if waist_dir is None:
                return cost
            dvec = B[j] - A[i]
            ln = float(np.linalg.norm(dvec))
            if ln < 1e-9:
                return cost + 1.0
            dir_ij = dvec / ln
            # 0 = parallel to narrowest, 1 = perpendicular.
            ang = 1.0 - abs(float(np.dot(dir_ij, waist_dir)))
            # Stronger parallel preference near the waist.
            s_mid = 0.5 * (float(sa[i]) + float(sb[j]))
            near = float(np.exp(-((s_mid - s_waist) / 0.22) ** 2))
            return cost + 1.6 * near * ang

        # One-to-one assignment: cheapest (i, j) pair first, and a dot that is
        # already in a pull line is skipped, so no dot is shared between lines
        # (previously many-to-one was allowed either way). Extras stay
        # unpaired.
        cand = sorted((pair_cost(i, j), i, j)
                      for i in range(nA) for j in range(nB))
        used_a, used_b = set(), set()
        pairs = []
        for cost, i, j in cand:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
        self.c_pairs = sorted(pairs)
        # A previously picked narrowest line is kept (it still wins while it
        # exists); 'Find narrowest line' re-runs the automatic search.
        self.default_hip()
        self.default_top()
        self._cstatus(
            "%d pull lines made (auto pairing: one-to-one, parallel bias near "
            "waist; extras left unpaired). The geometric narrowest is found "
            "automatically; override it with 'Pick narrowest line', re-find "
            "it with 'Find narrowest line'. All dots can be dragged."
            % len(self.c_pairs))
        self.curve_changed()
        return True

    def curve_finish(self):
        st = self.c_state
        if st == 1:
            if len(self.cA) < 2:
                self._cstatus("Curve A needs at least 2 dots.")
                return
            self.c_state = 2
            self._cstatus("Curve B: now click points along the OTHER side of the waist. "
                          "The white dashed line shows the pull line each new dot "
                          "will make with its blue partner. Right-click = undo, "
                          "Enter or double-click = finish.")
        elif st == 2:
            if len(self.cB) < 2:
                self._cstatus("Curve B needs at least 2 dots.")
                return
            # Auto-pair works for unequal counts (extras stay unpaired).
            if self.curve_pair_in_order():
                self.c_state = 0
                self.unsetCursor()
            else:
                self.c_state = 3
                self.c_pending = None
                self._cstatus("Curves have %d and %d dots, so pair them yourself: click a "
                              "dot on one curve, then the dot facing it on the other. "
                              "Enter = done." % (len(self.cA), len(self.cB)))
        elif st in (3, 4):
            self.c_state = 0
            self.c_pending = None
            self.unsetCursor()
            self.default_hip()
            self.default_top()
            self._cstatus("%d pull lines. Drag any dot to adjust." % len(self.c_pairs))
        # A completed "1. Draw curves" session invalidates the old override
        # entries (they name the previous curves' dot numbers), so blank them.
        if getattr(self, "_draw_pending", False) and self.c_state == 0:
            self._draw_pending = False
            self._clear_overrides()
        self.curve_changed()

    def curve_cancel(self):
        """Esc: finish if enough dots are there, otherwise just stop."""
        if self.c_state in (1, 2):
            pts = self.cA if self.c_state == 1 else self.cB
            if len(pts) >= 2:
                self.curve_finish()
                return
            self.c_state = 0
            self.unsetCursor()
            self._draw_pending = False        # aborted, not a completed draw
            self._cstatus("Cancelled.")
        elif self.c_state in (3, 4):
            self.curve_finish()
            return
        self.update()

    def curve_clear(self):
        self.cA, self.cB, self.c_pairs = [], [], []
        self.c_waist = None
        self.c_waist_geom = None
        self.c_hip_set = False
        self.c_top_set = False
        self._center_user_set = False
        self.c_pending = None
        self._draw_pending = False
        self.c_state = 0
        self.unsetCursor()
        self._cstatus("Cleared. Press 'Draw curves' to start.")
        self.curve_changed()

    def _clear_overrides(self):
        """Blank the 'Override curve' field: a freshly drawn pair of curves
        invalidates the previous entries (they name the old curves' dot
        numbers). Goes through the editor's edit box so the field visibly
        empties and the usual textChanged handling runs."""
        try:
            self.editor.override_edit.setText("")
        except AttributeError:
            self.set_curve_overrides_text("")
            self.curve_changed()

    # --- mouse ---
    def _w(self, uv):
        return self.img_norm_to_widget(uv[0], uv[1])

    def _nearest_curve_dot(self, pos, reach=None):
        reach = self.HIT_R if reach is None else reach
        best, best_d = None, reach ** 2
        for which, pts in (('A', self.cA), ('B', self.cB)):
            for i, uv in enumerate(pts):
                wp = self._w(uv)
                d = (wp.x() - pos.x()) ** 2 + (wp.y() - pos.y()) ** 2
                if d <= best_d:
                    best_d, best = d, (which, i)
        return best

    def _nearest_pull_line(self, pos, reach=18.0):
        best, best_d = None, reach
        for ia, ib in self.sorted_pairs():
            a = self._w(self.cA[ia])
            b = self._w(self.cB[ib])
            ax, ay, bx, by = a.x(), a.y(), b.x(), b.y()
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else min(max(((pos.x() - ax) * dx + (pos.y() - ay) * dy) / L2, 0.0), 1.0)
            d = float(np.hypot(pos.x() - (ax + t * dx), pos.y() - (ay + t * dy)))
            if d <= best_d:
                best_d, best = d, (ia, ib)
        return best

    def curve_press(self, ev):
        """Mouse press in curve mode. Returns True if it was used up here
        (drawing / pairing / picking, or a right click); False in the idle
        state so the normal drag handling picks up the dots."""
        st = self.c_state
        if ev.button() == Qt.RightButton:
            if st == 1 and self.cA:
                self.cA.pop()
            elif st == 2 and self.cB:
                self.cB.pop()
            elif st == 3:
                hit = self._nearest_curve_dot(ev.pos())
                if hit is not None:
                    which, i = hit
                    self.c_pairs = [q for q in self.c_pairs
                                    if (q[0] if which == 'A' else q[1]) != i]
                    self.c_pending = None
                    self.default_hip()
                    self.default_top()
            self.curve_changed()
            return True
        if ev.button() != Qt.LeftButton:
            return True
        if st == 0:
            return False
        p = self.widget_to_img_norm(ev.pos())
        if p is None:
            return True
        if st == 1:
            self.cA.append(p)
        elif st == 2:
            self.cB.append(p)
        elif st == 3:
            hit = self._nearest_curve_dot(ev.pos())
            if hit is not None:
                if self.c_pending is None or self.c_pending[0] == hit[0]:
                    self.c_pending = hit
                else:
                    a_i = self.c_pending[1] if self.c_pending[0] == 'A' else hit[1]
                    b_i = hit[1] if hit[0] == 'B' else self.c_pending[1]
                    self.c_pairs = [q for q in self.c_pairs if q[0] != a_i and q[1] != b_i]
                    self.c_pairs.append((a_i, b_i))
                    self.c_pending = None
                    # A manually picked narrowest line stays as-is.
                    self.default_hip()
                    self.default_top()
        elif st == 4:
            hit = self._nearest_pull_line(ev.pos())
            if hit is not None:
                self.c_waist = hit
                self.c_state = 0
                self.unsetCursor()
                self._cstatus("Narrowest line set. Drag any dot to adjust.")
        self.curve_changed()
        return True

    def curve_track_cursor(self, ev):
        if self.curve_mode and self.c_state in (1, 2):
            self.c_cursor = self.widget_to_img_norm(ev.pos())
            self.update()

    def mouseDoubleClickEvent(self, ev):
        # While drawing: finish the current curve (the first click already added the dot).
        if (self.curve_mode and self.c_state in (1, 2) and self.img is not None
                and ev.button() == Qt.LeftButton):
            self.curve_finish()
            return
        # Idle curve mode: double-click near a curve segment (side A or B) or a
        # pull line inserts a new control point; double-right-click removes.
        if (self.curve_mode and self.c_state == 0 and self.img is not None):
            if ev.button() == Qt.LeftButton:
                if self._curve_insert_at_click(ev.pos()):
                    return
            elif ev.button() == Qt.RightButton:
                if self._curve_remove_at(ev.pos()):
                    return
        super().mouseDoubleClickEvent(ev)

    def _nearest_curve_segment(self, pos, reach=None):
        """Find the nearest straight segment between consecutive dots on
        curve A or curve B. Returns (which, i0, t, dist) where i0 is the
        lower index of the segment and t in [0,1] is the projection, or None.
        Distance is in widget pixels."""
        if reach is None:
            reach = float(CURVE_HIT_TOLERANCE)
        best = None
        best_d = reach
        px, py = pos.x(), pos.y()
        for which, pts in (('A', self.cA), ('B', self.cB)):
            if len(pts) < 2:
                continue
            for i in range(len(pts) - 1):
                a = self._w(pts[i])
                b = self._w(pts[i + 1])
                ax, ay, bx, by = a.x(), a.y(), b.x(), b.y()
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy
                if L2 < 1e-9:
                    t = 0.0
                    d = float(np.hypot(px - ax, py - ay))
                else:
                    t = min(max(((px - ax) * dx + (py - ay) * dy) / L2, 0.0), 1.0)
                    d = float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))
                if d <= best_d:
                    best_d = d
                    best = (which, i, t, d)
        return best

    def _curve_insert_at_click(self, pos):
        """Double-click near a curve segment (preferred) or a pull line:
        insert a new control point at the projected location."""
        # 1) Prefer a segment on curve A or B (the waist-defining polylines).
        seg = self._nearest_curve_segment(pos, reach=float(CURVE_HIT_TOLERANCE))
        if seg is not None:
            which, i0, t, _d = seg
            t = min(max(t, 0.05), 0.95)  # avoid landing exactly on an existing dot
            pts = self.cA if which == 'A' else self.cB
            p0, p1 = pts[i0], pts[i0 + 1]
            new_pt = ((1.0 - t) * p0[0] + t * p1[0],
                      (1.0 - t) * p0[1] + t * p1[1])
            insert_at = i0 + 1
            pts.insert(insert_at, new_pt)
            # Renumber pairs that reference this curve.
            if which == 'A':
                self.c_pairs = [(ia + (1 if ia >= insert_at else 0), ib)
                                for ia, ib in self.c_pairs]
                if self.c_waist is not None and self.c_waist[0] >= insert_at:
                    self.c_waist = (self.c_waist[0] + 1, self.c_waist[1])
            else:
                self.c_pairs = [(ia, ib + (1 if ib >= insert_at else 0))
                                for ia, ib in self.c_pairs]
                if self.c_waist is not None and self.c_waist[1] >= insert_at:
                    self.c_waist = (self.c_waist[0], self.c_waist[1] + 1)
            self.c_moved = None
            self._cstatus("Inserted a new dot on curve %s. Drag to adjust; "
                          "re-pair if needed." % which)
            self.curve_changed()
            return True

        # 2) Fallback: hit a pull line (between paired A/B dots) -> insert a
        #    paired pair of dots, one on each curve.
        if not self.sorted_pairs():
            return False
        hit = self._nearest_pull_line(pos, reach=float(CURVE_HIT_TOLERANCE))
        if hit is None:
            return False
        ia, ib = hit
        a = self._w(self.cA[ia])
        b = self._w(self.cB[ib])
        ax, ay, bx, by = a.x(), a.y(), b.x(), b.y()
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-9 else min(max(
            ((pos.x() - ax) * dx + (pos.y() - ay) * dy) / L2, 0.05), 0.95)
        pA = self.cA[ia]
        pB = self.cB[ib]
        new_pt = ((1.0 - t) * pA[0] + t * pB[0],
                  (1.0 - t) * pA[1] + t * pB[1])
        insert_a = ia + 1
        insert_b = ib + 1
        self.cA.insert(insert_a, new_pt)
        self.cB.insert(insert_b, new_pt)
        new_pairs = []
        for (xa, xb) in self.c_pairs:
            na = xa + (1 if xa >= insert_a else 0)
            nb = xb + (1 if xb >= insert_b else 0)
            new_pairs.append((na, nb))
        new_pairs.append((insert_a, insert_b))
        self.c_pairs = sorted(set(new_pairs))
        if self.c_waist is not None:
            wa, wb = self.c_waist
            self.c_waist = (wa + (1 if wa >= insert_a else 0),
                            wb + (1 if wb >= insert_b else 0))
        self.c_moved = None
        self._cstatus("Inserted a new paired dot on the pull line. Drag to adjust.")
        self.curve_changed()
        return True

    def _curve_remove_at(self, pos):
        """Double-right-click: remove the nearest numbered curve dot (and any
        pairs that used it), or remove the nearest pull-line pair if no dot is
        close."""
        hit_dot = self._nearest_curve_dot(pos, reach=self.CURVE_DOT_R + 8)
        if hit_dot is not None:
            which, idx = hit_dot
            if which == 'A':
                self.cA.pop(idx)
                self.c_pairs = [(ia - (1 if ia > idx else 0), ib)
                                for ia, ib in self.c_pairs if ia != idx]
                if self.c_waist is not None and self.c_waist[0] == idx:
                    self.c_waist = None
                elif self.c_waist is not None and self.c_waist[0] > idx:
                    self.c_waist = (self.c_waist[0] - 1, self.c_waist[1])
            else:
                self.cB.pop(idx)
                self.c_pairs = [(ia, ib - (1 if ib > idx else 0))
                                for ia, ib in self.c_pairs if ib != idx]
                if self.c_waist is not None and self.c_waist[1] == idx:
                    self.c_waist = None
                elif self.c_waist is not None and self.c_waist[1] > idx:
                    self.c_waist = (self.c_waist[0], self.c_waist[1] - 1)
            self.c_moved = None
            self.default_hip()
            self.default_top()
            self._cstatus("Removed a curve dot and its pull line(s).")
            self.curve_changed()
            return True
        # No dot hit: try removing a whole pull-line pair.
        hit = self._nearest_pull_line(pos, reach=float(CURVE_HIT_TOLERANCE))
        if hit is None:
            return False
        self.c_pairs = [q for q in self.c_pairs if q != hit]
        if self.c_waist == hit:
            self.c_waist = None
        self.c_moved = None
        self.default_hip()
        self.default_top()
        self._cstatus("Removed a pull line.")
        self.curve_changed()
        return True

    def _pick_curve(self, ev_pos):
        def d2(uv):
            wp = self._w(uv)
            return (wp.x() - ev_pos.x()) ** 2 + (wp.y() - ev_pos.y()) ** 2

        # H / T measurement dots take precedence over numbered curve dots.
        markers = [('hip0', self.c_hip[0]), ('hip1', self.c_hip[1]),
                   ('top0', self.c_top[0]), ('top1', self.c_top[1])]
        best, best_d = None, (self.MEAS_R + 4) ** 2
        for name, uv in markers:
            d = d2(uv)
            if d <= best_d:
                best_d, best = d, name
        if best is not None:
            return best

        cand = []
        for i, uv in enumerate(self.cA):
            cand.append(('cA%d' % i, uv))
        for i, uv in enumerate(self.cB):
            cand.append(('cB%d' % i, uv))
        best, best_d = None, (self.CURVE_DOT_R + 5) ** 2
        for name, uv in cand:
            d = d2(uv)
            if d <= best_d:
                best_d, best = d, name
        if best is not None:
            return best

        # Circle-X (on the narrowest line) — pickable in curve mode too.
        if self.center_visible:
            d = d2((self.center_u, self.center_v))
            if d <= (self.CENTER_R + 4) ** 2:
                return 'center'

        rest = list(cand) + markers
        for i, pt in enumerate(self.protect_active_points()):
            rest.append(('protect%d' % i, pt))
        if self.push_enabled:
            rest.append(('push', (self.push_u, self.push_v)))
        if self.push2_enabled:
            rest.append(('push2', (self.push2_u, self.push2_v)))
        if self.center_visible:
            rest.append(('center', (self.center_u, self.center_v)))
        best, best_d = None, self.HIT_R ** 2
        for name, uv in rest:
            d = d2(uv)
            if d < best_d:
                best_d, best = d, name
        return best

    def curve_drag(self, target, u, v):
        """Drag-and-drop of a curve dot or a hip dot. Hip dots snap onto
        nearby curve dots (so they sit cleanly on a waist-defining point)."""
        if target.startswith('cA') or target.startswith('cB'):
            i = int(target[2:])
            pts = self.cA if target[1] == 'A' else self.cB
            if i < len(pts):
                pts[i] = (u, v)
        elif target in ('hip0', 'hip1'):
            # Snap to nearest curve dot; may not share a position with a T dot.
            snap_r2 = (14.0 / max(min(self.disp_w, self.disp_h), 1)) ** 2
            best_uv, best_d = (u, v), snap_r2
            for pts in (self.cA, self.cB):
                for puv in pts:
                    if any((puv[0] - t[0]) ** 2 + (puv[1] - t[1]) ** 2 < 1e-10
                           for t in self.c_top):
                        continue
                    d = (puv[0] - u) ** 2 + (puv[1] - v) ** 2
                    if d < best_d:
                        best_d, best_uv = d, puv
            self.c_hip[int(target[3])] = best_uv
            self.c_hip_set = True
        elif target in ('top0', 'top1'):
            # Snap to nearest curve dot; may not share a position with an H dot.
            snap_r2 = (14.0 / max(min(self.disp_w, self.disp_h), 1)) ** 2
            best_uv, best_d = (u, v), snap_r2
            for pts in (self.cA, self.cB):
                for puv in pts:
                    if any((puv[0] - h_[0]) ** 2 + (puv[1] - h_[1]) ** 2 < 1e-10
                           for h_ in self.c_hip):
                        continue
                    d = (puv[0] - u) ** 2 + (puv[1] - v) ** 2
                    if d < best_d:
                        best_d, best_uv = d, puv
            self.c_top[int(target[3])] = best_uv
            self.c_top_set = True
        self.c_moved = None

    # --- painting ---
    def _curve_poly(self, which, n_per=14):
        pts = self.curve_pts_px(which)
        if len(pts) < 2:
            return []
        a = np.linspace(0.0, len(pts) - 1.0, (len(pts) - 1) * n_per + 1)
        c = hermite_curve(pts, a)
        w, h = max(self.img_w, 1), max(self.img_h, 1)
        return [self.img_norm_to_widget(x / w, y / h) for x, y in c]

    def _paint_curve(self, p):
        if not self.guides_visible:
            return
        w, h = max(self.img_w, 1), max(self.img_h, 1)

        def px2w(pt):
            return self.img_norm_to_widget(pt[0] / w, pt[1] / h)

        # curves
        for which, col in (('A', self.CURVE_A_COLOR), ('B', self.CURVE_B_COLOR)):
            poly = self._curve_poly(which)
            p.setPen(QPen(col, 2))
            for i in range(len(poly) - 1):
                p.drawLine(poly[i], poly[i + 1])
        # 'Override curve' spans: dashed chord across each flattened stretch
        # (the projected curve between the two dots is pulled towards it).
        for which in ('A', 'B'):
            opts = self.curve_pts_px(which)
            for (i, j) in self.override_spans(which):
                if 0 <= i < j < len(opts):
                    p.setPen(QPen(QColor(255, 255, 255, 160), 1, Qt.DashLine))
                    p.drawLine(self._w(opts[i]), self._w(opts[j]))
        # rubber band to the cursor while drawing
        if self.c_state in (1, 2) and self.c_cursor is not None:
            pts = self.cA if self.c_state == 1 else self.cB
            if pts:
                col = self.CURVE_A_COLOR if self.c_state == 1 else self.CURVE_B_COLOR
                p.setPen(QPen(col, 1, Qt.DotLine))
                p.drawLine(self._w(pts[-1]), self._w(self.c_cursor))
            # While drawing curve B: each placed dot KEEPS its white dashed
            # guide to the matching curve-A dot (the pull line it will form,
            # one-to-one in draw order), and a new guide follows the cursor
            # for the next dot. Extras beyond curve A's dot count get no
            # guide and stay unpaired.
            if self.c_state == 2 and self.cA:
                p.setPen(QPen(QColor(255, 255, 255, 150), 2, Qt.DashLine))
                for i in range(min(len(self.cB), len(self.cA))):
                    p.drawLine(self._w(self.cA[i]), self._w(self.cB[i]))
                j = len(self.cB)                 # index the next dot will get
                if j < len(self.cA):
                    p.setPen(QPen(QColor(255, 255, 255, 220), 2, Qt.DashLine))
                    p.drawLine(self._w(self.cA[j]), self._w(self.c_cursor))

        # pull lines (+ the reach, as faint ticks beyond the curves)
        pairs = self.sorted_pairs()
        wpair = self.waist_pair()
        if pairs and len(self.cA) and len(self.cB):
            A = self.curve_pts_px('A')
            B = self.curve_pts_px('B')
            for ia, ib in pairs:
                a, b = A[ia], B[ib]
                d = b - a
                p.setPen(QPen(QColor(255, 255, 255, 70), 1, Qt.DotLine))
                p.drawLine(px2w(a - self.c_reach * d), px2w(a))
                p.drawLine(px2w(b), px2w(b + self.c_reach * d))
                # Highlight the envelope pair (closest to geometric narrowest).
                if (ia, ib) == wpair and self.c_waist is not None:
                    p.setPen(QPen(QColor(255, 60, 200, 230), 3, Qt.DashLine))
                else:
                    p.setPen(QPen(QColor(255, 255, 255, 170), 2, Qt.DashLine))
                p.drawLine(px2w(a), px2w(b))
        # Geometric (or manual) narrowest line — drawn independently of pairs
        # so a dot-to-segment waist is visible even when it is not a pair.
        wp_pts = self.waist_points_px()
        if wp_pts is not None:
            a = px2w(wp_pts[0])
            b = px2w(wp_pts[1])
            p.setPen(QPen(QColor(255, 40, 40, 240), 3, Qt.DashLine))
            p.drawLine(a, b)
            p.setFont(QFont("Sans", 8, QFont.Bold))
            p.setPen(QColor(255, 40, 40))
            p.drawText((a.x() + b.x()) // 2 - 24, (a.y() + b.y()) // 2 - 6, "narrowest")

        # Underarm ↔ opposite-hip diagonals (same idea as the box method).
        # Their crossing is a robust visual centre for leaning / side poses.
        if self.torso_center_visible:
            ends = self.curve_diagonal_endpoints()
            if ends is not None:
                p.setPen(QPen(QColor(255, 255, 255, 160), 1, Qt.DotLine))
                for (p0, p1_) in ends:
                    p.drawLine(self._w(p0), self._w(p1_))

        # Red circle-X on the narrowest line (pull bias control).
        if self.center_visible:
            cw = self.img_norm_to_widget(self.center_u, self.center_v)
            p.setPen(QPen(self.CENTER_COLOR, 3))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(cw, self.CENTER_R, self.CENTER_R)
            r = self.CENTER_R
            p.drawLine(cw.x() - r, cw.y() - r, cw.x() + r, cw.y() + r)
            p.drawLine(cw.x() - r, cw.y() + r, cw.x() + r, cw.y() - r)

        # where the narrowest line ended up after the pull
        if self.c_moved is not None:
            p.setPen(QPen(QColor(80, 255, 120, 240), 3, Qt.DashLine))
            p.drawLine(px2w(self.c_moved[0]), px2w(self.c_moved[1]))

        # dots (50% transparent so underlying contours stay visible)
        p.setFont(QFont("Sans", 7, QFont.Bold))
        for which, pts, col in (('A', self.cA, self.CURVE_A_COLOR), ('B', self.cB, self.CURVE_B_COLOR)):
            fill = QColor(col)
            fill.setAlpha(128)
            for i, uv in enumerate(pts):
                wp = self._w(uv)
                pending = (self.c_pending == (which, i))
                edge = QColor(255, 255, 0, 200) if pending else QColor(255, 255, 255, 128)
                p.setPen(QPen(edge, 3 if pending else 2))
                p.setBrush(fill)
                p.drawEllipse(wp, self.CURVE_DOT_R, self.CURVE_DOT_R)
                p.setPen(QColor(0, 0, 0, 160))
                p.drawText(wp.x() - 3, wp.y() + 3, str(i + 1))

        # Top ("T") line — optional ceiling: no pull above this line.
        tp = [self._w(self.c_top[0]), self._w(self.c_top[1])]
        p.setPen(QPen(QColor(255, 255, 255, 100), 1, Qt.DotLine))
        p.drawLine(tp[0], tp[1])
        p.setPen(QPen(QColor(255, 255, 255, 128), 2))
        p.setBrush(QColor(0, 0, 0, 128))
        for q in tp:
            p.drawEllipse(q, self.MEAS_R, self.MEAS_R)
        p.setPen(QColor(255, 255, 255, 180))
        p.setFont(QFont("Sans", 7, QFont.Bold))
        for q in tp:
            p.drawText(q.x() - 3, q.y() + 3, "T")

        # Hip ("H") dots
        hp = [self._w(self.c_hip[0]), self._w(self.c_hip[1])]
        p.setPen(QPen(QColor(255, 255, 255, 100), 1, Qt.DotLine))
        p.drawLine(hp[0], hp[1])
        p.setPen(QPen(QColor(255, 255, 255, 128), 2))
        p.setBrush(QColor(0, 0, 0, 128))
        for q in hp:
            p.drawEllipse(q, self.MEAS_R, self.MEAS_R)
        p.setPen(QColor(255, 255, 255, 180))
        p.setFont(QFont("Sans", 7, QFont.Bold))
        for q in hp:
            p.drawText(q.x() - 3, q.y() + 3, "H")

    # ---------- auto center-x ----------
    def find_center_x(self, method, tolerance=20):
        if method == CENTER_METHODS[4]:
            # Manual: return the user-chosen Centre-X if available.
            if self.manual_center is not None:
                return self.manual_center
            if self.manual_p1 is not None and self.manual_p2 is not None:
                mid = 0.5 * (np.array(self.manual_p1) + np.array(self.manual_p2))
                return (float(mid[0]), float(mid[1]))
            return None
        if method == CENTER_METHODS[1]:
            return self._find_center_perpendicular(tolerance=tolerance)
        if method == CENTER_METHODS[2]:
            return self._find_center_any_to_any(tolerance=tolerance)
        if method == CENTER_METHODS[3]:
            return self._find_center_chord_at_diagonal_cross(tolerance=tolerance)
        return self._find_center_horizontal(tolerance=tolerance)

    def _find_center_horizontal(self, tolerance=20):
        """Original method: scan horizontal rows of the bounding box and pick
        the row whose grey->grey span is narrowest."""
        if self.img is None:
            return None

        h, w = self.img_h, self.img_w

        patch = 8
        corners = [
            self.img[0:patch, 0:patch],
            self.img[0:patch, w - patch:w],
            self.img[h - patch:h, 0:patch],
            self.img[h - patch:h, w - patch:w],
        ]
        means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
        grey = np.median(means, axis=0)

        TLx = self.corner_TL[0] * w; TLy = self.corner_TL[1] * h
        TRx = self.corner_TR[0] * w; TRy = self.corner_TR[1] * h
        BRx = self.corner_BR[0] * w; BRy = self.corner_BR[1] * h
        BLx = self.corner_BL[0] * w; BLy = self.corner_BL[1] * h

        n_scan = min(600, max(60, int(h * 0.6)))
        best_width = None
        best_v = None

        for i in range(n_scan):
            v = 0.1 + 0.8 * (i / max(n_scan - 1, 1))
            lx = TLx + (BLx - TLx) * v
            ly = TLy + (BLy - TLy) * v
            rx = TRx + (BRx - TRx) * v
            ry = TRy + (BRy - TRy) * v

            n_samples = max(64, int(np.hypot(rx - lx, ry - ly)))
            ts = np.linspace(0.0, 1.0, n_samples)
            sx = lx + (rx - lx) * ts
            sy = ly + (ry - ly) * ts

            ix = np.clip(sx.astype(np.int32), 0, w - 1)
            iy = np.clip(sy.astype(np.int32), 0, h - 1)
            row = self.img[iy, ix].astype(np.float32)

            diffs = np.abs(row - grey[None, :]).max(axis=1)
            is_grey = diffs <= tolerance

            non_grey = np.where(~is_grey)[0]
            if non_grey.size == 0:
                continue

            first = non_grey[0]
            last = non_grey[-1]
            width_px = last - first

            if best_width is None or width_px < best_width:
                best_width = width_px
                best_v = v

        if best_v is None:
            return None

        lx = TLx + (BLx - TLx) * best_v
        ly = TLy + (BLy - TLy) * best_v
        rx = TRx + (BRx - TRx) * best_v
        ry = TRy + (BRy - TRy) * best_v
        n_samples = max(64, int(np.hypot(rx - lx, ry - ly)))
        ts = np.linspace(0.0, 1.0, n_samples)
        sx = lx + (rx - lx) * ts
        sy = ly + (ry - ly) * ts
        ix = np.clip(sx.astype(np.int32), 0, w - 1)
        iy = np.clip(sy.astype(np.int32), 0, h - 1)
        row = self.img[iy, ix].astype(np.float32)
        diffs = np.abs(row - grey[None, :]).max(axis=1)
        is_grey = diffs <= tolerance
        non_grey = np.where(~is_grey)[0]
        if non_grey.size == 0:
            return None
        first = non_grey[0]
        last = non_grey[-1]
        t_center = 0.5 * (ts[first] + ts[last])
        px = lx + (rx - lx) * t_center
        py = ly + (ry - ly) * t_center

        return (px / w, py / h)

    def _find_center_perpendicular(self, tolerance=20):
        """Scan rows of the box (parallel to the top/bottom edges) and pick
        the row whose non-grey span is narrowest. 'Perpendicular' here means
        perpendicular to the box SIDE lines, i.e. along the top/bottom edge
        direction, which is what the box's own row lines are. This avoids
        the two-side-walk mismatch of the previous version where each side
        walked along its own normal and landed at different heights.
        """
        if self.img is None:
            return None

        h, w = self.img_h, self.img_w

        patch = 8
        corners = [
            self.img[0:patch, 0:patch],
            self.img[0:patch, w - patch:w],
            self.img[h - patch:h, 0:patch],
            self.img[h - patch:h, w - patch:w],
        ]
        means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
        grey = np.median(means, axis=0)

        TL = np.array([self.corner_TL[0] * w, self.corner_TL[1] * h])
        TR = np.array([self.corner_TR[0] * w, self.corner_TR[1] * h])
        BR = np.array([self.corner_BR[0] * w, self.corner_BR[1] * h])
        BL = np.array([self.corner_BL[0] * w, self.corner_BL[1] * h])

        n_scan = min(600, max(60, int(h * 0.6)))
        best_width = None
        best_v = None
        best_row = None

        for i in range(n_scan):
            v = 0.1 + 0.8 * (i / max(n_scan - 1, 1))

            L = TL + (BL - TL) * v
            R = TR + (BR - TR) * v

            n_samples = max(64, int(np.hypot(R[0] - L[0], R[1] - L[1])))
            ts = np.linspace(0.0, 1.0, n_samples)
            sx = L[0] + (R[0] - L[0]) * ts
            sy = L[1] + (R[1] - L[1]) * ts
            ix = np.clip(sx.astype(np.int32), 0, w - 1)
            iy = np.clip(sy.astype(np.int32), 0, h - 1)
            row = self.img[iy, ix].astype(np.float32)
            diffs = np.abs(row - grey[None, :]).max(axis=1)
            is_grey = diffs <= tolerance
            ng = np.where(~is_grey)[0]
            if ng.size == 0:
                continue

            first = ng[0]
            last = ng[-1]
            width_px = last - first

            if best_width is None or width_px < best_width:
                best_width = width_px
                best_v = v
                best_row = (sx[first], sy[first], sx[last], sy[last])

        if best_row is None:
            return None

        px = 0.5 * (best_row[0] + best_row[2])
        py = 0.5 * (best_row[1] + best_row[3])
        return (float(px / w), float(py / h))

    def _collect_side_silhouettes(self, tolerance=20):
        """Return two arrays (P_left, P_right) of silhouette points in image
        pixel coordinates, where 'left' and 'right' are defined in the BOX's
        own coordinate system: left = u_box < 0.5, right = u_box > 0.5.
        Points are found by walking inward from the box's side lines along
        their inward normals until leaving grey, but the walk direction and
        start point do not assume anything about image orientation.

        If a side line starts inside the subject (rather than in grey),
        we sample the whole side line at multiple heights and use whichever
        sample first hits non-grey as that side's silhouette point for that
        height. If no non-grey is hit at any height on that side, that side
        contributes no points for that height.

        Returns None if too few points are collected on either side.
        """
        if self.img is None:
            return None

        h, w = self.img_h, self.img_w

        # Grey reference.
        patch = 8
        corners = [
            self.img[0:patch, 0:patch],
            self.img[0:patch, w - patch:w],
            self.img[h - patch:h, 0:patch],
            self.img[h - patch:h, w - patch:w],
        ]
        means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
        grey = np.median(means, axis=0)

        def is_grey_at(x, y):
            ix = int(min(max(x, 0), w - 1))
            iy = int(min(max(y, 0), h - 1))
            return float(np.abs(self.img[iy, ix].astype(np.float32) - grey).max()) <= tolerance

        TL = np.array([self.corner_TL[0] * w, self.corner_TL[1] * h])
        TR = np.array([self.corner_TR[0] * w, self.corner_TR[1] * h])
        BR = np.array([self.corner_BR[0] * w, self.corner_BR[1] * h])
        BL = np.array([self.corner_BL[0] * w, self.corner_BL[1] * h])

        # Inward normals to the two side lines. "Inward" is determined by
        # the box interior, independent of image orientation.
        def inward_normal(p0, p1, opposite):
            d = p1 - p0
            n = np.array([-d[1], d[0]])
            if np.dot(n, opposite - p0) < 0:
                n = -n
            return n / max(np.linalg.norm(n), 1e-9)

        nL = inward_normal(TL, BL, TR)
        nR = inward_normal(TR, BR, TL)

        # For each sampled height, cast a perpendicular from each side line
        # inward. If the start is already non-grey, the silhouette on that
        # side for that height is the start point itself (subject reaches
        # the box edge). Otherwise step until leaving grey.
        step = 1.0
        max_steps = int(min(w, h) * 0.6)

        n_scan = min(300, max(40, int(h * 0.4)))

        left_pts = []
        right_pts = []

        for i in range(n_scan):
            v = 0.1 + 0.8 * (i / max(n_scan - 1, 1))

            L = TL + (BL - TL) * v
            R = TR + (BR - TR) * v

            # Left-side silhouette point at this height.
            if not is_grey_at(L[0], L[1]):
                # subject already at the box edge; record it
                left_pts.append((L[0], L[1], v))
            else:
                cx, cy = L[0], L[1]
                found = False
                for _ in range(max_steps):
                    cx += nL[0] * step
                    cy += nL[1] * step
                    if not is_grey_at(cx, cy):
                        left_pts.append((cx, cy, v))
                        found = True
                        break
                if not found:
                    # Entire walk stayed grey (box entirely on grey at this
                    # height). Skip this height for the left side.
                    pass

            # Right-side silhouette point at this height.
            if not is_grey_at(R[0], R[1]):
                right_pts.append((R[0], R[1], v))
            else:
                cx, cy = R[0], R[1]
                found = False
                for _ in range(max_steps):
                    cx += nR[0] * step
                    cy += nR[1] * step
                    if not is_grey_at(cx, cy):
                        right_pts.append((cx, cy, v))
                        found = True
                        break
                if not found:
                    pass

        if len(left_pts) < 2 or len(right_pts) < 2:
            return None

        # Sort by v so that pair (left_pts[i], right_pts[j]) is sensible
        # even if the box is skewed; but we don't enforce pairing here,
        # any-to-any wants all pairs.
        L = np.array([(x, y) for x, y, _ in left_pts], dtype=np.float64)
        R = np.array([(x, y) for x, y, _ in right_pts], dtype=np.float64)
        return L, R

    def _shortest_chord_px(self, bgr, tolerance=20):
        """Shortest straight line between the grey areas on the two sides of
        the waist, in ANY direction. Returns (pl, pr) as pixel coordinates
        (numpy arrays, pl on the box's left side) or None.

        The subject is taken as a mask (everything that is not the grey
        background). The waist is its narrowest "neck" between the box's top
        edge (underarms) and bottom edge (hips): the largest radius r for
        which the pixels lying at least r away from any grey pixel still
        form a connected path from the top edge to the bottom edge. Just above
        that radius the path breaks exactly at the neck. The shortest line
        across the neck is then found between the grey pixels touching the
        subject on its two sides, whatever angle that line happens to have.

        The box only says WHERE to look (between its top and bottom edges).
        The direction of those edges, and of the side lines, does not steer
        the measured line.
        """
        if bgr is None:
            return None
        h, w = bgr.shape[:2]

        patch = 8
        corners = [
            bgr[0:patch, 0:patch],
            bgr[0:patch, w - patch:w],
            bgr[h - patch:h, 0:patch],
            bgr[h - patch:h, w - patch:w],
        ]
        means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
        grey = np.median(means, axis=0)

        TL = np.array([self.corner_TL[0] * w, self.corner_TL[1] * h], dtype=np.float64)
        TR = np.array([self.corner_TR[0] * w, self.corner_TR[1] * h], dtype=np.float64)
        BR = np.array([self.corner_BR[0] * w, self.corner_BR[1] * h], dtype=np.float64)
        BL = np.array([self.corner_BL[0] * w, self.corner_BL[1] * h], dtype=np.float64)

        def quad_pt(u, v):
            top = TL + (TR - TL) * u
            bot = BL + (BR - BL) * u
            return top + (bot - top) * v

        # Search band: the box between its top and bottom edges, widened
        # sideways so a body wider than the box is still seen whole.
        ext = 0.6
        band = np.array([quad_pt(-ext, 0.0), quad_pt(1.0 + ext, 0.0),
                         quad_pt(1.0 + ext, 1.0), quad_pt(-ext, 1.0)])

        x0 = int(max(0, np.floor(band[:, 0].min()) - 2))
        x1 = int(min(w, np.ceil(band[:, 0].max()) + 3))
        y0 = int(max(0, np.floor(band[:, 1].min()) - 2))
        y1 = int(min(h, np.ceil(band[:, 1].max()) + 3))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        shift = np.array([x0, y0], dtype=np.float64)

        crop = bgr[y0:y1, x0:x1]
        diff = np.abs(crop.astype(np.float32) - grey.astype(np.float32)[None, None, :]).max(axis=2)
        S = (diff > tolerance).astype(np.uint8)            # 1 = subject
        # bridge 1-2 px grey specks inside the subject
        S = cv2.morphologyEx(S, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        try:
            dt = cv2.distanceTransform(S, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        except cv2.error:
            dt = cv2.distanceTransform(S, cv2.DIST_L2, 5)

        in_band = np.zeros(S.shape, np.uint8)
        cv2.fillPoly(in_band, [np.round(band - shift).astype(np.int32)], 1)
        in_band = in_band > 0

        def seg_mask(p, q):
            m = np.zeros(S.shape, np.uint8)
            pa = tuple(int(round(v)) for v in (p - shift))
            qa = tuple(int(round(v)) for v in (q - shift))
            cv2.line(m, pa, qa, 1, 3)
            return (m > 0) & in_band & (S > 0)

        top_seg = seg_mask(TL, TR)     # "between the underarms"
        bot_seg = seg_mask(BL, BR)     # "across the hips"
        if not top_seg.any() or not bot_seg.any():
            return None

        r_top = float(dt[top_seg].max())
        r_bot = float(dt[bot_seg].max())
        r_hi = min(r_top, r_bot)
        if r_hi < 0.5:
            return None

        def label_at(r):
            a_ = ((dt >= r) & in_band).astype(np.uint8)
            _, lab = cv2.connectedComponents(a_, connectivity=8)
            return lab

        def joined(r):
            lab = label_at(r)
            ls = np.unique(lab[top_seg])
            lb = np.unique(lab[bot_seg])
            ls = ls[ls > 0]
            lb = lb[lb > 0]
            return np.intersect1d(ls, lb).size > 0

        lo = 0.5
        if not joined(lo):
            return None                # top and bottom edges aren't on one subject
        hi = r_hi + 0.5
        for _ in range(16):
            if hi - lo < 0.15:
                break
            mid = 0.5 * (lo + hi)
            if joined(mid):
                lo = mid
            else:
                hi = mid

        # Just above the critical radius the top part T and bottom part B of
        # the subject are separate; the neck lies between them.
        lab = label_at(hi)
        ls = np.unique(lab[top_seg]); ls = ls[ls > 0]
        lb = np.unique(lab[bot_seg]); lb = lb[lb > 0]
        T = np.isin(lab, ls)
        B = np.isin(lab, lb)
        if not T.any():
            T = np.zeros(S.shape, bool)
            ty, tx = np.nonzero(top_seg)
            k = int(np.argmax(dt[ty, tx]))
            T[ty[k], tx[k]] = True
        if not B.any():
            B = np.zeros(S.shape, bool)
            by_, bx_ = np.nonzero(bot_seg)
            k = int(np.argmax(dt[by_, bx_]))
            B[by_[k], bx_[k]] = True

        dT = cv2.distanceTransform((~T).astype(np.uint8), cv2.DIST_L2, 5)
        byy, bxx = np.nonzero(B)
        k = int(np.argmin(dT[byy, bxx]))
        b_px = np.array([bxx[k], byy[k]], dtype=np.float64)
        tyy, txx = np.nonzero(T)
        j = int(np.argmin((txx - b_px[0]) ** 2 + (tyy - b_px[1]) ** 2))
        t_px = np.array([txx[j], tyy[j]], dtype=np.float64)
        m = 0.5 * (t_px + b_px)                    # centre of the neck

        # Grey pixels touching the subject, near the neck.
        R = int(np.ceil(2.0 * hi + 6))
        mx, my = int(round(m[0])), int(round(m[1]))
        wx0 = max(0, mx - R); wx1 = min(S.shape[1], mx + R + 1)
        wy0 = max(0, my - R); wy1 = min(S.shape[0], my + R + 1)
        Sw = S[wy0:wy1, wx0:wx1]
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
        edge = (Sw == 0) & (cv2.dilate(Sw, cross) > 0)
        ey, ex = np.nonzero(edge)
        if ex.size < 2:
            return None
        P = np.stack([ex + wx0, ey + wy0], axis=1).astype(np.float64)

        # Split them into the two sides of the neck: p1 = nearest grey pixel,
        # the sides are separated by the line through m perpendicular to m->p1.
        dm = np.hypot(P[:, 0] - m[0], P[:, 1] - m[1])
        p1 = P[int(np.argmin(dm))]
        nvec = p1 - m
        nn = float(np.hypot(nvec[0], nvec[1]))
        if nn < 1e-6:
            nvec = np.array([1.0, 0.0]); nn = 1.0
        nvec = nvec / nn
        side = (P - m) @ nvec
        A = P[side > 0]
        Bp = P[side < 0]
        if A.shape[0] == 0 or Bp.shape[0] == 0:
            return None

        step = 400
        best_d2 = None
        for i in range(0, A.shape[0], step):
            ch = A[i:i + step]
            d2 = ((ch[:, None, 0] - Bp[None, :, 0]) ** 2 +
                  (ch[:, None, 1] - Bp[None, :, 1]) ** 2)
            v_ = float(d2.min())
            if best_d2 is None or v_ < best_d2:
                best_d2 = v_
        dmin = float(np.sqrt(best_d2))
        if dmin <= 2.5:
            return None
        # Among the (near-)equally short lines - e.g. all the rows of a flat
        # waist - take the one centred on the neck, not simply the first.
        lim2 = (dmin + 0.02) ** 2
        best_key = None
        best_a = best_b = None
        for i in range(0, A.shape[0], step):
            ch = A[i:i + step]
            d2 = ((ch[:, None, 0] - Bp[None, :, 0]) ** 2 +
                  (ch[:, None, 1] - Bp[None, :, 1]) ** 2)
            ia, ib = np.nonzero(d2 <= lim2)
            if ia.size == 0:
                continue
            mids = 0.5 * (ch[ia] + Bp[ib])
            dm2 = (mids[:, 0] - m[0]) ** 2 + (mids[:, 1] - m[1]) ** 2
            k = int(np.argmin(dm2))
            if best_key is None or dm2[k] < best_key:
                best_key = float(dm2[k])
                best_a = ch[ia[k]]
                best_b = Bp[ib[k]]
        span = float(np.hypot(best_b[0] - best_a[0], best_b[1] - best_a[1]))
        if span <= 2.5:
            return None
        # Pull each end in by 1 px: from grey pixel to the subject's outermost
        # pixel, so the length matches a plain first-to-last-non-grey span.
        u = (best_b - best_a) / span
        pl = best_a + u + shift
        pr = best_b - u + shift
        if np.dot(pr - pl, TR - TL) < 0:
            pl, pr = pr, pl
        return (pl, pr)

    def _find_center_any_to_any(self, tolerance=20):
        """Midpoint of the shortest line between the grey areas around the
        waist (see _shortest_chord_px). The line can run at any angle."""
        chord = self._shortest_chord_px(self.img, tolerance)
        self._last_chord = chord
        if chord is None:
            return None
        pl, pr = chord
        mid = 0.5 * (pl + pr)
        return (float(mid[0] / self.img_w), float(mid[1] / self.img_h))

    def _find_center_chord_at_diagonal_cross(self, tolerance=20):
        """Shortest left↔right chord like any-to-any, then project the
        waist↔hip diagonal crossing onto that chord via the perpendicular
        through the crossing."""
        chord_pts = self._shortest_chord_px(self.img, tolerance)
        self._last_chord = chord_pts
        if chord_pts is None:
            return None
        pl, pr = chord_pts

        chord = pr - pl
        chord_len = float(np.linalg.norm(chord))
        if chord_len < 1e-6:
            return None
        chord_dir = chord / chord_len

        # Diagonal crossing in image pixels.
        w, h = self.img_w, self.img_h
        (tuL, tvL), (tuR, tvR) = self.waist_top_points()
        (huL, hvL), (huR, hvR) = self.hip_bottom_points()

        a1 = np.array([huL * w, hvL * h], dtype=np.float64)
        b1 = np.array([tuR * w, tvR * h], dtype=np.float64)
        a2 = np.array([huR * w, hvR * h], dtype=np.float64)
        b2 = np.array([tuL * w, tvL * h], dtype=np.float64)

        d1 = b1 - a1
        d2v = b2 - a2
        denom = d1[0] * d2v[1] - d1[1] * d2v[0]
        if abs(denom) < 1e-9:
            cross = 0.5 * (pl + pr)
        else:
            diff = a2 - a1
            s = (diff[0] * d2v[1] - diff[1] * d2v[0]) / denom
            cross = a1 + s * d1

        t_along = float(np.dot(cross - pl, chord_dir))
        t_along = min(max(t_along, 0.0), chord_len)
        proj = pl + t_along * chord_dir
        return (float(proj[0] / w), float(proj[1] / h))

    def _waist_row_endpoints(self, bgr, tolerance=20, method=None):
        """Run the chosen center-X finder on bgr, then measure the non-grey
        span along the row line through that row. Returns
        (waist_px, v_row, pl_px, pr_px) or None.

        For the row-scanning finders, pl/pr lie on the row line
        L(v_row)->R(v_row). For the two chord finders (any-to-any, and
        chord + diagonal crossing) pl/pr are the ends of the true shortest
        line between the grey areas, at whatever angle it runs, and waist_px
        is that line's length.
        """
        if bgr is None:
            return None
        if method is None:
            method = CENTER_METHODS[2]

        h, w = bgr.shape[:2]

        # ---- Manual Center-X: measure non-grey span along the user line ----
        if method == CENTER_METHODS[4]:
            if self.manual_p1 is None or self.manual_p2 is None:
                return None
            patch = 8
            corners = [
                bgr[0:patch, 0:patch],
                bgr[0:patch, w - patch:w],
                bgr[h - patch:h, 0:patch],
                bgr[h - patch:h, w - patch:w],
            ]
            means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
            grey = np.median(means, axis=0)

            p1 = np.array(self.manual_p1, dtype=np.float64) * np.array([w, h])
            p2 = np.array(self.manual_p2, dtype=np.float64) * np.array([w, h])
            # Extend the segment a little beyond the clicked points so the
            # silhouette edges are still captured after the waist is pulled in.
            mid = 0.5 * (p1 + p2)
            half = p2 - mid
            ext = 1.6
            a = mid - half * ext
            b = mid + half * ext

            n_samples = max(64, int(np.hypot(b[0] - a[0], b[1] - a[1])))
            ts = np.linspace(0.0, 1.0, n_samples)
            sx = a[0] + (b[0] - a[0]) * ts
            sy = a[1] + (b[1] - a[1]) * ts
            ix = np.clip(sx.astype(np.int32), 0, w - 1)
            iy = np.clip(sy.astype(np.int32), 0, h - 1)
            row = bgr[iy, ix].astype(np.float32)
            diffs = np.abs(row - grey[None, :]).max(axis=1)
            is_grey = diffs <= tolerance
            ng = np.where(~is_grey)[0]
            if ng.size < 2:
                return None
            first = ng[0]
            last = ng[-1]
            pl = np.array([sx[first], sy[first]], dtype=np.float64)
            pr = np.array([sx[last], sy[last]], dtype=np.float64)
            waist_px = float(np.linalg.norm(pr - pl))
            # Approximate box-local v from the centre of the segment.
            if self.manual_center is not None:
                u_c, v_c = self.manual_center
            else:
                u_c = 0.5 * (self.manual_p1[0] + self.manual_p2[0])
                v_c = 0.5 * (self.manual_p1[1] + self.manual_p2[1])
            # Map (u_c,v_c) into box v for compatibility with callers.
            TL = np.array(self.corner_TL, dtype=np.float64)
            TR = np.array(self.corner_TR, dtype=np.float64)
            BR = np.array(self.corner_BR, dtype=np.float64)
            BL = np.array(self.corner_BL, dtype=np.float64)
            ex = TR[0] - TL[0]; ey = TR[1] - TL[1]
            fx = BL[0] - TL[0]; fy = BL[1] - TL[1]
            det = ex * fy - ey * fx
            v_row = 0.5
            if abs(det) > 1e-9:
                inv = 1.0 / det
                dx = u_c - TL[0]; dy = v_c - TL[1]
                v_row = float(np.clip((-dx * ey + dy * ex) * inv, 0.05, 0.95))
            return (waist_px, v_row, pl, pr)

        patch = 8
        corners = [
            bgr[0:patch, 0:patch],
            bgr[0:patch, w - patch:w],
            bgr[h - patch:h, 0:patch],
            bgr[h - patch:h, w - patch:w],
        ]
        means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
        grey = np.median(means, axis=0)

        # Ask the finder where the waist is (temp swap img so finders see bgr).
        saved_img = self.img
        saved_w, saved_h = self.img_w, self.img_h
        self.img = bgr
        self.img_h, self.img_w = h, w
        self._last_chord = None
        try:
            uv = self.find_center_x(method, tolerance=tolerance)
        finally:
            self.img = saved_img
            self.img_w = saved_w
            self.img_h = saved_h

        if uv is None:
            return None

        u_c, v_c = uv
        TL = np.array(self.corner_TL, dtype=np.float64)
        TR = np.array(self.corner_TR, dtype=np.float64)
        BR = np.array(self.corner_BR, dtype=np.float64)
        BL = np.array(self.corner_BL, dtype=np.float64)

        # Recover box-local v_box from (u, v) in image-normalized space.
        ex = TR[0] - TL[0]; ey = TR[1] - TL[1]
        fx = BL[0] - TL[0]; fy = BL[1] - TL[1]
        gx = BR[0] - TR[0] - BL[0] + TL[0]
        gy = BR[1] - TR[1] - BL[1] + TL[1]
        det = ex * fy - ey * fx
        if abs(det) < 1e-9:
            return None
        inv = 1.0 / det
        dx = u_c - TL[0]
        dy = v_c - TL[1]
        u_box = (dx * fy - dy * fx) * inv
        v_box = (-dx * ey + dy * ex) * inv
        for _ in range(4):
            Fx = u_box * (ex + v_box * gx) + v_box * fx - dx
            Fy = u_box * (ey + v_box * gy) + v_box * fy - dy
            J00 = ex + v_box * gx; J01 = u_box * gx + fx
            J10 = ey + v_box * gy; J11 = u_box * gy + fy
            Jdet = J00 * J11 - J01 * J10
            if abs(Jdet) < 1e-12:
                break
            u_box -= (Fx * J11 - Fy * J01) / Jdet
            v_box -= (-Fx * J10 + Fy * J00) / Jdet

        v_row = float(np.clip(v_box, 0.05, 0.95))

        if method in (CENTER_METHODS[2], CENTER_METHODS[3]):
            chord = getattr(self, "_last_chord", None)
            if chord is None:
                return None
            pl_c, pr_c = chord
            return (float(np.linalg.norm(pr_c - pl_c)), v_row,
                    np.asarray(pl_c, dtype=np.float64),
                    np.asarray(pr_c, dtype=np.float64))

        # Row line endpoints.
        L = TL + (BL - TL) * v_row
        R = TR + (BR - TR) * v_row
        Lx, Ly = L[0] * w, L[1] * h
        Rx, Ry = R[0] * w, R[1] * h

        # Sample the row line and find the non-grey span.
        n_samples = max(64, int(np.hypot(Rx - Lx, Ry - Ly)))
        ts = np.linspace(0.0, 1.0, n_samples)
        sx = Lx + (Rx - Lx) * ts
        sy = Ly + (Ry - Ly) * ts
        ix = np.clip(sx.astype(np.int32), 0, w - 1)
        iy = np.clip(sy.astype(np.int32), 0, h - 1)
        row = bgr[iy, ix].astype(np.float32)
        diffs = np.abs(row - grey[None, :]).max(axis=1)
        is_grey = diffs <= tolerance
        ng = np.where(~is_grey)[0]
        if ng.size < 2:
            return None

        first = ng[0]
        last = ng[-1]
        pl = np.array([sx[first], sy[first]], dtype=np.float64)
        pr = np.array([sx[last], sy[last]], dtype=np.float64)
        waist_px = float(np.linalg.norm(pr - pl))
        return (waist_px, v_row, pl, pr)

    def snap_waist_dots_to_measured(self, bgr, tolerance=20, method=None):
        """Reposition the top-edge waist dots so the two PARALLEL dashed
        guides pass through the measured waist endpoints pl, pr.

        The guide direction is fixed (waist_guide_direction). Each dot is
        placed at the point on the top edge whose projection along the
        guide direction lands on pl (or pr).

        The Manual line (manual_p1 / manual_p2) is never modified here: it is
        the waist you defined, and later fits are measured from it.
        """
        res = self._waist_row_endpoints(bgr, tolerance=tolerance, method=method)
        if res is None:
            return False
        return self.snap_waist_dots_to_points(res[2], res[3])

    def snap_waist_dots_to_points(self, pl, pr):
        """Reposition the top-edge waist dots so the two parallel dashed
        guides pass through pixel positions pl and pr (see
        snap_waist_dots_to_measured for the geometry)."""
        w, h = self.img_w, self.img_h
        TL = np.array([self.corner_TL[0] * w, self.corner_TL[1] * h])
        TR = np.array([self.corner_TR[0] * w, self.corner_TR[1] * h])

        gx, gy = self.waist_guide_direction()
        # Top-edge unit direction in image pixels.
        top_dx = TR[0] - TL[0]
        top_dy = TR[1] - TL[1]
        top_len = float(np.hypot(top_dx, top_dy))
        if top_len < 1e-6:
            return False
        tux, tuy = top_dx / top_len, top_dy / top_len

        # For each fitted endpoint, find the point on the top edge whose
        # line along (gx, gy) passes through it. Solve
        #   TL + s*(tux, tuy) + q*(gx, gy) = p
        # for (s, q); the top-edge point is TL + s*(tux,tuy).
        def solve_s(p):
            # 2x2 system: s*(tux,tuy) + q*(gx,gy) = p - TL
            rx = p[0] - TL[0]
            ry = p[1] - TL[1]
            denom = tux * gy - tuy * gx
            if abs(denom) < 1e-12:
                return None
            s = (rx * gy - ry * gx) / denom
            return s

        pl = np.asarray(pl, dtype=np.float64)
        pr = np.asarray(pr, dtype=np.float64)
        s_L = solve_s(pl)
        s_R = solve_s(pr)

        # Fallback for Manual (or any case where the guide direction is
        # nearly parallel to the top edge): project pl/pr onto the top edge
        # along the direction of the measured segment itself, or simply
        # take the nearest point on the top edge.
        if s_L is None or s_R is None:
            def nearest_on_top(p):
                # Project p onto the infinite top-edge line, then clamp.
                rx = p[0] - TL[0]
                ry = p[1] - TL[1]
                s = (rx * tux + ry * tuy)
                return s
            if s_L is None:
                s_L = nearest_on_top(pl)
            if s_R is None:
                s_R = nearest_on_top(pr)

        t_L = float(s_L / top_len)
        t_R = float(s_R / top_len)
        # Ensure L is the smaller t.
        if t_L > t_R:
            t_L, t_R = t_R, t_L
            pl, pr = pr, pl
        t_L = float(np.clip(t_L, 0.0, 0.999))
        t_R = float(np.clip(t_R, 0.001, 1.0))
        if t_R <= t_L:
            return False

        self.waist_t_L = t_L
        self.waist_t_R = t_R

        # The circle-X and the Manual line are left alone; only the
        # measurement dots snap.
        return True

    # ---------- measure rendered waist & hips ----------
    def center_v_in_box(self, w, h):
        """Circle-X's v coordinate inside the quad (0 = top edge, 1 = bottom edge)."""
        TLx = self.corner_TL[0] * w; TLy = self.corner_TL[1] * h
        TRx = self.corner_TR[0] * w; TRy = self.corner_TR[1] * h
        BRx = self.corner_BR[0] * w; BRy = self.corner_BR[1] * h
        BLx = self.corner_BL[0] * w; BLy = self.corner_BL[1] * h
        cx = self.center_u * w; cy = self.center_v * h

        ex = TRx - TLx; ey = TRy - TLy
        fx = BLx - TLx; fy = BLy - TLy
        gx = BRx - TRx - BLx + TLx
        gy = BRy - TRy - BLy + TLy
        det = ex * fy - ey * fx
        if abs(det) < 1e-9:
            return 0.5
        inv = 1.0 / det
        dx = cx - TLx; dy = cy - TLy
        u = (dx * fy - dy * fx) * inv
        v = (-dx * ey + dy * ex) * inv
        for _ in range(4):
            Fx = u * (ex + v * gx) + v * fx - dx
            Fy = u * (ey + v * gy) + v * fy - dy
            J00 = ex + v * gx; J01 = u * gx + fx
            J10 = ey + v * gy; J11 = u * gy + fy
            Jdet = J00 * J11 - J01 * J10
            if abs(Jdet) < 1e-12:
                break
            u -= (Fx * J11 - Fy * J01) / Jdet
            v -= (-Fx * J10 + Fy * J00) / Jdet
        return float(v)

    def measure_rendered_whr(self, bgr, tolerance=20, waist_band=None, hip_band=None):
        """Return (waist_px, hip_px, ratio) measured on the rendered image.

        Waist: narrowest grey-to-grey span within waist_band (box v range).
               Default: a window centred on the circle-X row, because that is
               where the pull is strongest and so where the waist ends up.
               (A fixed band can miss the pinch row entirely, so the fit then
               keeps pulling long after the real waist is narrower than asked.)
        Hips:  widest grey-to-grey span within hip_band (default v 0.60..0.90).
        """
        if bgr is None:
            return (0.0, 0.0, 0.0)

        h, w = bgr.shape[:2]

        patch = 8
        corners = [
            bgr[0:patch, 0:patch],
            bgr[0:patch, w - patch:w],
            bgr[h - patch:h, 0:patch],
            bgr[h - patch:h, w - patch:w],
        ]
        means = np.array([c.reshape(-1, 3).mean(axis=0) for c in corners])
        grey = np.median(means, axis=0)

        TLx = self.corner_TL[0] * w; TLy = self.corner_TL[1] * h
        TRx = self.corner_TR[0] * w; TRy = self.corner_TR[1] * h
        BRx = self.corner_BR[0] * w; BRy = self.corner_BR[1] * h
        BLx = self.corner_BL[0] * w; BLy = self.corner_BL[1] * h

        if waist_band is None:
            vc = self.center_v_in_box(w, h)
            lo = min(max(vc - 0.25, 0.02), 0.70)
            hi = min(max(vc + 0.25, lo + 0.10), 0.98)
            waist_band = (lo, hi)
        if hip_band is None:
            hip_band = (0.60, 0.90)

        def scan_row(v):
            lx = TLx + (BLx - TLx) * v
            ly = TLy + (BLy - TLy) * v
            rx = TRx + (BRx - TRx) * v
            ry = TRy + (BRy - TRy) * v

            n_samples = max(64, int(np.hypot(rx - lx, ry - ly)))
            ts = np.linspace(0.0, 1.0, n_samples)
            sx = lx + (rx - lx) * ts
            sy = ly + (ry - ly) * ts
            ix = np.clip(sx.astype(np.int32), 0, w - 1)
            iy = np.clip(sy.astype(np.int32), 0, h - 1)
            row = bgr[iy, ix].astype(np.float32)
            diffs = np.abs(row - grey[None, :]).max(axis=1)
            is_grey = diffs <= tolerance
            ng = np.where(~is_grey)[0]
            if ng.size == 0:
                return None
            return float(ng[-1] - ng[0])

        def n_rows(band):
            return min(400, max(60, int(h * (band[1] - band[0]))))

        waist_min = None
        n_scan = n_rows(waist_band)
        for i in range(n_scan):
            v = waist_band[0] + (waist_band[1] - waist_band[0]) * (i / max(n_scan - 1, 1))
            width = scan_row(v)
            if width is None:
                continue
            if waist_min is None or width < waist_min:
                waist_min = width

        hip_max = None
        n_scan = n_rows(hip_band)
        for i in range(n_scan):
            v = hip_band[0] + (hip_band[1] - hip_band[0]) * (i / max(n_scan - 1, 1))
            width = scan_row(v)
            if width is None:
                continue
            if hip_max is None or width > hip_max:
                hip_max = width

        if waist_min is None or hip_max is None or hip_max < 1e-3:
            return (0.0, 0.0, 0.0)
        return (waist_min, hip_max, waist_min / hip_max)

    def show_debug_line(self, pl, pr):
        """Store a (pl, pr) pixel-space segment and animate it as a red
        dashed line for AUTO_CENTER_BLINK_COUNT cycles. Uses QTimer so the
        event loop keeps working; the canvas repaints automatically."""
        from PyQt5.QtCore import QTimer

        w, h = self.img_w, self.img_h
        if w < 1 or h < 1:
            return

        # Stop any previous blink before starting a new one.
        old = getattr(self, "_debug_timer", None)
        if old is not None and old.isActive():
            old.stop()

        self.debug_line = (pl[0] / w, pl[1] / h, pr[0] / w, pr[1] / h)
        self.debug_line_visible = True
        self.update()

        cycles_remaining = [AUTO_CENTER_BLINK_COUNT]
        state = {"on": True}

        timer = QTimer(self)
        timer.setInterval(AUTO_CENTER_BLINK_INTERVAL)

        def tick():
            state["on"] = not state["on"]
            self.debug_line_visible = state["on"]
            self.update()
            if not state["on"]:
                cycles_remaining[0] -= 1
                if cycles_remaining[0] <= 0:
                    timer.stop()
                    self.debug_line_visible = False
                    self.debug_line = None
                    self.update()

        timer.timeout.connect(tick)
        timer.start()
        self._debug_timer = timer

    def debug_segment_for_method(self, method, tolerance=20):
        """Return (pl_px, pr_px) for the currently-loaded image using the
        chosen center-X finder, so the caller can blink that segment."""
        res = self._waist_row_endpoints(self.img, tolerance=tolerance, method=method)
        if res is None:
            return None
        waist_px, v_row, pl, pr = res
        return (pl, pr)


class WheelGuard(QObject):
    """Sliders / combo boxes / spin boxes inside the scrolling control panel
    only react to the mouse wheel while they have keyboard focus (click them
    first). Otherwise the wheel scrolls the panel, so scrolling past a control
    can't silently change its value."""

    def __init__(self, scroll_area):
        super().__init__(scroll_area)
        self.scroll_area = scroll_area

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel:
            fw = QApplication.focusWidget()
            focused = fw is obj or (fw is not None and obj.isAncestorOf(fw))
            if not focused:
                QApplication.sendEvent(self.scroll_area.verticalScrollBar(), ev)
                return True
        return False


class AutoDatasetDialog(QDialog):
    """Window for Auto Dataset: auto-fits the loaded image to several
    waist-to-hip ratios (using the main window's settings) and writes
    matched image / caption pairs."""

    def __init__(self, editor, default_prefix, default_dir):
        super().__init__(editor)
        self.editor = editor
        self._image_stem = default_prefix        # the loaded image's own name
        self._running = False
        self._cancel = False
        self.setWindowTitle("Auto Dataset")
        self.setMinimumWidth(560)

        saved = getattr(editor, "_dataset_settings", None) or {}
        saved_trig = saved.get("triggers", {})

        form = QFormLayout()
        self.trigger_edits = []
        for ratio, default in DATASET_TARGETS:
            edit = QLineEdit(saved_trig.get("%.2f" % ratio, default))
            self.trigger_edits.append(edit)
            form.addRow("WHR %.2f trigger word" % ratio, edit)

        # Default prompt file: <image name>.txt beside the loaded image, if it
        # exists (0.png -> 0.txt). Otherwise only reuse a manual choice made
        # for this same image, never a caption that belongs to another one.
        paired = os.path.join(default_dir, default_prefix + ".txt") if default_dir else ""
        if paired and os.path.isfile(paired):
            prompt_default = paired
        elif saved.get("prompt_for") == default_prefix:
            prompt_default = saved.get("prompt", "")
        else:
            prompt_default = ""
        self.prompt_edit = QLineEdit(prompt_default)
        self.prompt_edit.setPlaceholderText("(optional) prompt .txt used to generate the image")
        btn_prompt = QPushButton("Browse...")
        btn_prompt.clicked.connect(self._browse_prompt)
        row = QHBoxLayout()
        row.addWidget(self.prompt_edit, 1)
        row.addWidget(btn_prompt)
        form.addRow("Prompt .txt file", row)

        self.prefix_edit = QLineEdit(default_prefix)
        form.addRow("File name prefix", self.prefix_edit)

        self.dir_edit = QLineEdit(saved.get("dir") or default_dir)
        btn_dir = QPushButton("Browse...")
        btn_dir.clicked.connect(self._browse_dir)
        row2 = QHBoxLayout()
        row2.addWidget(self.dir_edit, 1)
        row2.addWidget(btn_dir)
        form.addRow("Save to directory", row2)

        self.status = QLabel("Uses the main window's current box, circle-X, "
                             "pull settings, protected zones and Center X "
                             "method. Blank trigger words are skipped.")
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self._start)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        brow = QHBoxLayout()
        brow.addStretch(1)
        brow.addWidget(self.start_btn)
        brow.addWidget(self.close_btn)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        lay.addLayout(brow)

    # --- file choosers ---
    def _browse_prompt(self):
        start = self.prompt_edit.text().strip() or self.dir_edit.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self, "Prompt text file", start, "Text files (*.txt);;All files (*)")
        if path:
            self.prompt_edit.setText(path)

    def _browse_dir(self):
        path = QFileDialog.getExistingDirectory(
            self, "Save dataset to", self.dir_edit.text().strip())
        if path:
            self.dir_edit.setText(path)

    # --- running ---
    def _set_running(self, running):
        self._running = running
        self.start_btn.setEnabled(not running)
        self.close_btn.setText("Cancel" if running else "Close")

    def reject(self):
        # While a run is in progress, Close / Esc cancel it instead of closing.
        if self._running:
            self._cancel = True
            self.status.setText("Cancelling after the current step...")
            return
        super().reject()

    def _progress(self, job_idx, n_jobs, message, frac):
        self.status.setText(message)
        self.bar.setValue(int(100.0 * (job_idx + frac) / max(n_jobs, 1)))
        QApplication.processEvents()
        return self._cancel

    def _start(self):
        ed = self.editor
        if ed.img is None:
            QMessageBox.warning(self, "Auto Dataset", "Load an image first.")
            return

        jobs, seen = [], set()
        for (ratio, _), edit in zip(DATASET_TARGETS, self.trigger_edits):
            word = edit.text().strip()
            if not word:
                continue                                    # blank = skip
            key = safe_name(word).lower()
            if not key:
                QMessageBox.warning(self, "Auto Dataset",
                                    "The trigger word '%s' has no usable "
                                    "file-name characters." % word)
                return
            if key in seen:
                QMessageBox.warning(self, "Auto Dataset",
                                    "Two trigger words would give the same file "
                                    "name ('%s'). Make them different." % word)
                return
            seen.add(key)
            jobs.append((ratio, word))
        if not jobs:
            QMessageBox.warning(self, "Auto Dataset",
                                "Enter at least one trigger word.")
            return

        out_dir = self.dir_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(self, "Auto Dataset", "Choose a directory to save to.")
            return
        prefix = safe_name(self.prefix_edit.text()) or "image"

        prompt_text = ""
        ppath = self.prompt_edit.text().strip()
        if ppath:
            try:
                try:
                    with open(ppath, "r", encoding="utf-8-sig") as f:
                        prompt_text = f.read()
                except UnicodeDecodeError:
                    with open(ppath, "r", encoding="latin-1") as f:
                        prompt_text = f.read()
            except OSError as e:
                QMessageBox.warning(self, "Auto Dataset",
                                    "Could not read the prompt file:\n%s" % e)
                return

        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Auto Dataset",
                                "Could not use that directory:\n%s" % e)
            return

        existing = []
        for _, word in jobs:
            stem = dataset_stem(prefix, word)
            for ext in (".png", ".txt"):
                p = os.path.join(out_dir, stem + ext)
                if os.path.exists(p):
                    existing.append(os.path.basename(p))
        if existing:
            shown = ", ".join(existing[:4]) + (" ..." if len(existing) > 4 else "")
            answer = QMessageBox.question(
                self, "Auto Dataset",
                "%d file(s) already exist and will be overwritten:\n%s\n\nContinue?"
                % (len(existing), shown),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return

        # remember the choices for the next time the window is opened
        ed._dataset_settings = {
            "triggers": {"%.2f" % r: e.text()
                         for (r, _), e in zip(DATASET_TARGETS, self.trigger_edits)},
            "prompt": ppath,
            "prompt_for": self._image_stem,
            "dir": out_dir,
        }

        self._cancel = False
        self.bar.setValue(0)
        self._set_running(True)
        try:
            saved, skipped, cancelled = ed.generate_whr_dataset(
                jobs, prompt_text, out_dir, prefix, progress=self._progress)
        except Exception as e:
            self._set_running(False)
            self.status.setText("Failed: %s" % e)
            return
        self._set_running(False)

        lines = []
        if cancelled:
            lines.append("Cancelled.")
        lines.append("Saved %d image/text pair(s) to %s" % (len(saved), out_dir))
        for trigger, target, achieved, ip, tp in saved:
            lines.append("  %s: WHR %.2f (measured %.3f) -> %s"
                         % (trigger, target, achieved, os.path.basename(ip)))
        for trigger, reason in skipped:
            lines.append("Skipped %s: %s" % (trigger, reason))
        self.bar.setValue(100 if not cancelled else self.bar.value())
        self.status.setText("\n".join(lines))


class PreviewWindow(QWidget):
    def __init__(self, bgr, title="Preview"):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(900, 700)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.pix = QPixmap.fromImage(qimg)

        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        # A QLabel's minimum size follows its pixmap, which stopped this window
        # from being shrunk below the full image size. Ignore that hint.
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.label.setMinimumSize(1, 1)
        self.label.setPixmap(self.pix)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.label)

        self._pix_full = self.pix

    def resizeEvent(self, ev):
        if self._pix_full is None:
            return
        w = self.label.width()
        h = self.label.height()
        if w <= 0 or h <= 0:
            return
        scaled = self._pix_full.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label.setPixmap(scaled)
        super().resizeEvent(ev)


class WarpEditor(QMainWindow):
    def __init__(self):
        super().__init__()

        self._base_title = "Waist Pull Editor (diagonal pulls / curve pull)"
        self.setWindowTitle(self._base_title)
        
        self.img = None
        self.result = None
        self.preview_windows = []
        self._rig = None
        self._rig_key = None
        self._target_fit_raw = None       # raw pull the projected curve is fitted at
        self._target_fit_shown = None

        self.canvas = WarpCanvas(self)

        self.strength_slider = QSlider(Qt.Horizontal)
        self.strength_slider.setRange(0, 1000)   # 0.1% steps (integer steps were too coarse)
        self.strength_slider.setValue(500)

        self.strength_max = QDoubleSpinBox()
        self.strength_max.setRange(0.0, 100.0)
        self.strength_max.setSingleStep(1.0)
        self.strength_max.setValue(6.00)
        self.strength_max.setDecimals(2)
        self.strength_max.setPrefix("x ")

        self.profile_combo = QComboBox()
        for label, _ in PROFILES:
            self.profile_combo.addItem(label)
        self.profile_combo.setCurrentIndex(2)

        self.profile_exp = QDoubleSpinBox()
        self.profile_exp.setRange(0.25, 10.0)
        self.profile_exp.setSingleStep(0.25)
        self.profile_exp.setValue(2.0)
        self.profile_exp.setDecimals(2)
        self.profile_exp.setPrefix("p=")

        self.falloff_combo = QComboBox()
        self.falloff_combo.addItem("Cosine (smooth)")
        self.falloff_combo.addItem("Linear")
        self.falloff_combo.addItem("Gaussian")

        self.iter_spin = QSpinBox()
        self.iter_spin.setRange(1, 10)
        self.iter_spin.setValue(3)
        self.iter_spin.setSingleStep(1)
        self.iter_spin.setSuffix(" x")

        self.protect_slider = QSlider(Qt.Horizontal)
        self.protect_slider.setRange(0, 200)
        self.protect_slider.setValue(60)
        self.protect_slider.valueChanged.connect(self._on_protect_changed)

        self.protect_check = QCheckBox("Enable protected zone (green)")
        self.protect_check.setChecked(False)
        self.protect_check.toggled.connect(self._on_protect_toggled)

        self.protect_count_spin = QSpinBox()
        self.protect_count_spin.setRange(1, PROTECT_MAX)
        self.protect_count_spin.setValue(1)
        self.protect_count_spin.setEnabled(False)       # only while the zone is enabled
        self.protect_count_spin.valueChanged.connect(self._on_protect_count_changed)

        self.pancake_strength_slider = QSlider(Qt.Horizontal)
        self.pancake_strength_slider.setRange(0, 2000)
        self.pancake_strength_slider.setValue(50)
        self.pancake_strength_slider.valueChanged.connect(self._on_pancake_strength_changed)
        self.pancake_label = QLabel()
        self._update_pancake_label()

        self.pancake_check = QCheckBox("Enable pancake zone (yellow + brown dots)")
        self.pancake_check.setChecked(False)
        self.pancake_check.toggled.connect(self._on_pancake_toggled)

        self.pancake_outside_check = QCheckBox("Pancake zone edits outside guides")
        self.pancake_outside_check.setChecked(False)
        self.pancake_outside_check.toggled.connect(self._on_pancake_outside_toggled)

        self.pancake_visible_check = QCheckBox("Show pancake zone")
        self.pancake_visible_check.setChecked(True)
        self.pancake_visible_check.toggled.connect(self._on_pancake_visible_toggled)

        # "Override curve" text (visible in curve pull mode only): flatten
        # spans straighten the PROJECTED curve between dot pairs ("O7 O8",
        # chord projection inside CurveRig) and pull magnifiers ("B6 2")
        # multiply the pull near a dot. Comma-separated; letters:
        # O = orange curve (B), B = blue curve (A).
        self.override_box = QWidget()
        _ov = QVBoxLayout(self.override_box)
        _ov.setContentsMargins(0, 0, 0, 0)
        _ov.addWidget(QLabel("Override curve (flatten / pull x)"))
        self.override_edit = QLineEdit()
        self.override_edit.setPlaceholderText("B6 2, O7 O8, B5 B6")
        self.override_edit.setToolTip(
            "Comma-separated entries, two forms mixed freely:\n"
            "  'O7 O8'  override curve - the PROJECTED curve between the two\n"
            "           dots is straightened to the chord (amount = Pancake\n"
            "           strength: 0 = off, slider 100 = fully straight)\n"
            "  'B6 2'   pull magnifier - the pull near blue dot 6 is 2x as\n"
            "           strong towards the centre (decimals ok; <1 softens,\n"
            "           0 freezes that dot; fades out at the neighbouring dots)\n"
            "Letters: B = blue curve, O = orange curve; numbers = the numbers\n"
            "shown on the dots. Applies to Auto Dataset fits automatically.")
        self.override_edit.textChanged.connect(self._on_override_text_changed)
        _ov.addWidget(self.override_edit)
        self.override_box.setVisible(False)

        self.auto_tol_spin = QSpinBox()
        self.auto_tol_spin.setRange(1, 100)
        self.auto_tol_spin.setValue(20)
        self.auto_tol_spin.setSuffix(" ±")
        self.auto_center_btn = QPushButton("Auto center x")
        self.auto_center_btn.clicked.connect(self._on_auto_center)

        self.center_method_combo = QComboBox()
        for m in CENTER_METHODS:
            self.center_method_combo.addItem(m)
        self.center_method_combo.setCurrentIndex(2)   # any-to-any (shortest line) is the default
        self.center_method_combo.currentIndexChanged.connect(self._on_center_method_changed)

        self.center_check = QCheckBox("Show center X")
        self.center_check.setChecked(True)
        self.center_check.toggled.connect(self._on_center_toggled)

        self.guides_check = QCheckBox("Show measurement guides")
        self.guides_check.setChecked(True)
        self.guides_check.toggled.connect(self._on_guides_toggled)

        self.torso_center_check = QCheckBox("Show waist-hip diagonals")
        self.torso_center_check.setChecked(True)
        self.torso_center_check.toggled.connect(self._on_torso_center_toggled)

        self.pull_mode_combo = QComboBox()
        for m in PULL_MODES:
            self.pull_mode_combo.addItem(m)
        self.pull_mode_combo.setCurrentIndex(0)

        # Target WHR slider
        self.target_whr_slider = QSlider(Qt.Horizontal)
        self.target_whr_slider.setRange(1, 100)   # 0.01 .. 1.00
        self.target_whr_slider.setValue(70)        # 0.70 default
        self.target_whr_slider.valueChanged.connect(self._on_target_whr_changed)
        self.target_whr_label = QLabel("target = 0.70")

        self.ratio_label = QLabel("waist/hip = 0.000\n(waist: 0 px, hip: 0 px)")
        self.ratio_label.setStyleSheet(
            "QLabel { background:#111; color:#eee; padding:8px; "
            "border:1px solid #444; font-family: monospace; font-size: 13px; }"
        )
        self.ratio_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.ratio_label.setMinimumWidth(260)

        # Curve-pull controls are built after the widgets they touch at
        # startup (the default pull method is Curve pull, and switching to
        # it here already refreshes the ratio label).
        self._build_curve_controls()

        self.btn_load    = QPushButton("Load image...")
        self.btn_update  = QPushButton("Update")
        self.btn_autofit = QPushButton("Auto fit WHR")
        self.btn_preview = QPushButton("Preview")
        self.btn_debug   = QPushButton("Debug Curves")
        self.btn_debug.setToolTip("Write debug-curves.txt (next to the loaded image) with the numbered-dot "
                                  "curves and the projected curves.")
        self.btn_revert  = QPushButton("Revert")
        self.btn_save    = QPushButton("Save result...")
        self.btn_dataset = QPushButton("Auto Dataset...")
        self.btn_load.clicked.connect(self.load_image)
        self.btn_update.clicked.connect(self.update_result)
        self.btn_autofit.clicked.connect(self._on_auto_fit_whr)
        self.btn_preview.clicked.connect(self.open_preview_window)
        self.btn_debug.clicked.connect(self.debug_curves)
        self.btn_revert.clicked.connect(self.revert)
        self.btn_save.clicked.connect(self.save_result)
        self.btn_dataset.clicked.connect(self.open_auto_dataset)

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.addWidget(self.btn_load)

        rlay.addWidget(QLabel("Pull method"))
        rlay.addWidget(self.method_combo)
        rlay.addWidget(self.curve_group)

        rlay.addWidget(QLabel("Pull strength (slider)"))
        rlay.addWidget(self.strength_slider)
        row = QHBoxLayout()
        row.addWidget(QLabel("Max pull"))
        row.addWidget(self.strength_max)
        rlay.addLayout(row)

        rlay.addWidget(QLabel("Vertical falloff profile"))
        rlay.addWidget(self.profile_combo)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Exponent"))
        row2.addWidget(self.profile_exp)
        rlay.addLayout(row2)

        rlay.addWidget(QLabel("Radial falloff"))
        rlay.addWidget(self.falloff_combo)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Iterations"))
        row4.addWidget(self.iter_spin)
        rlay.addLayout(row4)

        rlay.addSpacing(12)
        rlay.addWidget(QLabel("Protected zone radius (green, all zones)"))
        rlay.addWidget(self.protect_slider)
        rlay.addWidget(self.protect_check)
        rlay.addWidget(QLabel("Number of protected zones (1-%d)" % PROTECT_MAX))
        rlay.addWidget(self.protect_count_spin)

        rlay.addSpacing(12)
        rlay.addWidget(self.override_box)
        rlay.addWidget(self.pancake_label)
        rlay.addWidget(self.pancake_strength_slider)
        rlay.addWidget(self.pancake_check)
        rlay.addWidget(self.pancake_outside_check)
        rlay.addWidget(self.pancake_visible_check)

        rlay.addSpacing(6)
        rlay.addWidget(QLabel("Center-X finder"))
        rlay.addWidget(self.center_method_combo)
        auto_row = QHBoxLayout()
        auto_row.addWidget(QLabel("Grey tol"))
        auto_row.addWidget(self.auto_tol_spin)
        rlay.addLayout(auto_row)
        rlay.addWidget(self.auto_center_btn)

        rlay.addWidget(self.center_check)
        rlay.addWidget(self.guides_check)
        rlay.addWidget(self.torso_center_check)

        rlay.addSpacing(12)
        rlay.addWidget(QLabel("Statistics"))
        rlay.addWidget(self.ratio_label)
        rlay.addWidget(self.target_whr_label)
        rlay.addWidget(self.target_whr_slider)

        rlay.addSpacing(6)
        rlay.addWidget(QLabel("Pull direction"))
        rlay.addWidget(self.pull_mode_combo)

        rlay.addStretch(1)

        # The control column is taller than many screens (notably 1366x768 /
        # 1080p with a desktop panel). Put it in a scroll area so the window's
        # minimum height no longer depends on it, and pin the action buttons
        # below the scroll area so they are always visible.
        scroll = QScrollArea()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self._wheel_guard = WheelGuard(scroll)
        for cls in (QSlider, QComboBox, QSpinBox, QDoubleSpinBox):
            for wdg in right.findChildren(cls):
                wdg.setFocusPolicy(Qt.StrongFocus)
                wdg.installEventFilter(self._wheel_guard)

        sb_w = self.style().pixelMetric(QStyle.PM_ScrollBarExtent)
        scroll.setFixedWidth(right.sizeHint().width() + sb_w + 4)

        buttons = QWidget()
        blay = QVBoxLayout(buttons)
        blay.setContentsMargins(0, 0, 0, 0)
        blay.addWidget(self.btn_autofit)
        blay.addWidget(self.btn_update)
        blay.addWidget(self.btn_revert)
        blay.addWidget(self.btn_preview)
        blay.addWidget(self.btn_debug)
        blay.addWidget(self.btn_save)
        blay.addWidget(self.btn_dataset)

        side = QWidget()
        slay = QVBoxLayout(side)
        slay.setContentsMargins(0, 0, 0, 0)
        slay.addWidget(scroll, 1)
        slay.addWidget(buttons, 0)

        central = QWidget()
        h = QHBoxLayout(central)
        h.addWidget(self.canvas, 1)
        h.addWidget(side, 0)
        self.setCentralWidget(central)

    # ---------- curve pull: controls ----------
    def _build_curve_controls(self):
        self.method_combo = QComboBox()
        for m in PULL_METHODS:
            self.method_combo.addItem(m)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)

        self.curve_draw_btn = QPushButton("1. Draw curves (side A, then side B)")
        self.curve_pair_btn = QPushButton("2. Pair dots (A dot, then B dot)")
        self.curve_autopair_btn = QPushButton("Auto-pair dots in order")
        self.curve_waist_btn = QPushButton("3. Pick narrowest line")
        self.curve_find_waist_btn = QPushButton("Find narrowest line")
        self.curve_find_waist_btn.setToolTip(
            "Re-run the automatic narrowest-line search (shortest distance "
            "between the two curves) and drop any manually picked line.")
        self.curve_finish_btn = QPushButton("Finish current step (Enter)")
        self.curve_clear_btn = QPushButton("Clear curves")
        self.curve_draw_btn.clicked.connect(lambda: self.canvas.curve_begin_draw())
        self.curve_pair_btn.clicked.connect(lambda: self.canvas.curve_begin_pair())
        self.curve_autopair_btn.clicked.connect(self._on_curve_autopair)
        self.curve_waist_btn.clicked.connect(lambda: self.canvas.curve_begin_waist())
        self.curve_find_waist_btn.clicked.connect(self._on_curve_find_waist)
        self.curve_finish_btn.clicked.connect(lambda: self.canvas.curve_finish())
        self.curve_clear_btn.clicked.connect(lambda: self.canvas.curve_clear())

        self.reach_spin = QSpinBox()
        self.reach_spin.setRange(5, 150)
        self.reach_spin.setValue(25)
        self.reach_spin.setSuffix(" %")
        self.reach_spin.valueChanged.connect(self._on_reach_changed)

        self.hold_spin = QSpinBox()
        self.hold_spin.setRange(0, 40)
        self.hold_spin.setValue(int(round(EDGE_HOLD * 100)))
        self.hold_spin.setSuffix(" %")
        self.hold_spin.setToolTip(
            "Content this far outside the curves moves together with them, so a "
            "silhouette lying a little outside your dots is pulled as far as the dots.")
        self.hold_spin.valueChanged.connect(self._on_hold_changed)

        self.curve_status = QLabel("Choose 'Draw curves' to begin.")
        self.curve_status.setWordWrap(True)
        self.curve_status.setStyleSheet(
            "QLabel { background:#111; color:#cde; padding:6px; border:1px solid #444; }")

        self.curve_group = QWidget()
        g = QVBoxLayout(self.curve_group)
        g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(self.curve_draw_btn)
        g.addWidget(self.curve_pair_btn)
        g.addWidget(self.curve_autopair_btn)
        g.addWidget(self.curve_waist_btn)
        g.addWidget(self.curve_find_waist_btn)
        g.addWidget(self.curve_finish_btn)
        g.addWidget(self.curve_clear_btn)
        row = QHBoxLayout()
        row.addWidget(QLabel("Reach beyond curves"))
        row.addWidget(self.reach_spin)
        g.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Edge hold outside curves"))
        row.addWidget(self.hold_spin)
        g.addLayout(row)
        g.addWidget(self.curve_status)
        self.curve_group.setVisible(False)
        # Curve pull is the default pull method.
        self.method_combo.setCurrentIndex(1)

    def set_curve_status(self, text):
        self.curve_status.setText(text)

    def _on_curve_autopair(self):
        if not self.canvas.curve_auto_pair():
            self.set_curve_status("Auto-pair needs both curves drawn (at least 2 dots each). "
                                  "Use 'Pair dots' for manual pairing.")

    def _on_curve_find_waist(self):
        """'Find narrowest line': drop the manual pick and re-run the
        automatic (geometric) narrowest-line search."""
        c = self.canvas
        c.c_waist = None
        c.curve_changed()
        self.set_curve_status(
            "Narrowest line found again (geometric shortest distance between "
            "the two curves). Override it with '3. Pick narrowest line'.")

    def _on_override_text_changed(self, text):
        self.canvas.set_curve_overrides_text(text)
        self.canvas.curve_changed()
        bad = list(getattr(self.canvas, "_overrides_bad", []))
        if bad:
            self.set_curve_status(
                "Override curve: ignored %s. Use 'B6 2' (magnify the pull near "
                "a dot) or 'O7 O8' (straighten the projected curve between two "
                "dots), comma-separated; letters B = blue curve, O = orange curve."
                % ", ".join("'%s'" % b for b in bad[:3]))
        else:
            mags = self.canvas.magnifier_entries()
            spans = (len(self.canvas.override_spans("A"))
                     + len(self.canvas.override_spans("B")))
            if mags or spans:
                self.set_curve_status(
                    "Override curve: %d pull magnifier(s), %d flatten span(s) "
                    "active (strength %.2f)." % (len(mags), spans,
                                                 self._override_strength()))

    def _on_reach_changed(self, value):
        self.canvas.c_reach = value / 100.0
        self.canvas.c_moved = None
        self.canvas.update()

    def _on_hold_changed(self, value):
        self.canvas.c_hold = value / 100.0
        self.canvas.c_moved = None
        self.canvas.update()

    def _on_method_changed(self, _idx=None):
        curve = (self.method_combo.currentText() == PULL_METHODS[1])
        if curve == self.canvas.curve_mode:
            return
        self.canvas.curve_mode = curve
        self.canvas.c_moved = None
        self.canvas.c_state = 0
        self.canvas.unsetCursor()
        self.curve_group.setVisible(curve)
        if getattr(self, "override_box", None) is not None:
            self.override_box.setVisible(curve)
        # Controls that only make sense for the box method. 'Auto center x'
        # stays enabled in curve mode: there it puts the circle-X back on the
        # program's narrowest-line estimate.
        for wdg in (self.center_method_combo, self.auto_tol_spin,
                    self.pull_mode_combo, self.iter_spin, self.falloff_combo):
            wdg.setEnabled(not curve)
        # Circle-X and underarm↔hip diagonals are useful in both modes.
        self.center_check.setEnabled(True)
        self.torso_center_check.setEnabled(True)
        if curve:
            self._box_strength_max = self.strength_max.value()
            self.strength_max.setValue(2.0)     # curve pull: 2 is already ~96% closed
            # Manual Center-X picking is a box-mode interaction (in curve mode
            # the clicks belong to drawing/pairing), so close any pick in
            # progress and show the button's curve-mode action.
            self.canvas.manual_mode = 0
            self.canvas.manual_cursor = None
            self.auto_center_btn.setText("Auto center x")
        else:
            self.strength_max.setValue(getattr(self, "_box_strength_max", 6.0))
            self.auto_center_btn.setText(
                "Manual center x"
                if self.center_method_combo.currentText() == CENTER_METHODS[4]
                else "Auto center x")
        self._sync_pancake_slider()
        self.refresh_ratio()
        self.canvas.update()

    # ---------- curve pull: geometry ----------
    def _n_iter(self):
        """Number of warp passes: the curve pull is exact in one pass."""
        return 1 if self.canvas.curve_mode else self.iter_spin.value()

    def _parsed_overrides(self):
        """Override flatten spans for CurveRig: [(side, i, j), ...] with
        0-based dot indices (side 'A' = blue curve, 'B' = orange curve).
        The canvas stores the spans per side as (i, j) pairs; the rig and
        the debug report need the side spelled out in each entry."""
        c = self.canvas
        out = []
        for side in ("A", "B"):
            for (i, j) in c.override_spans(side):
                out.append((side, int(i), int(j)))
        return tuple(out)

    def _override_strength(self):
        """Override-curve strength: the Pancake strength slider, limited to
        0..1 (0 = no change, 1 = the projected curve becomes straight)."""
        return float(min(max(getattr(self.canvas, "pancake_strength", 0.0), 0.0), 1.0))

    def _curve_rig(self):
        """Current CurveRig, or None if the curves / lines are not ready."""
        c = self.canvas
        if self.img is None:
            return None
        pairs = c.sorted_pairs()
        if len(pairs) < 2 or len(c.cA) < 2 or len(c.cB) < 2:
            return None
        h, w = self.img.shape[:2]
        wp = c.waist_pair()
        k = pairs.index(wp) if wp in pairs else 0
        ovr = self._parsed_overrides()
        key = (c.curve_key(w, h, k), ovr)
        if getattr(self, "_rig_key", None) != key:
            w_, h_ = max(c.img_w, 1), max(c.img_h, 1)
            top_px = np.array(c.c_top, dtype=np.float64) * [w_, h_]
            hip_px = np.array(c.c_hip, dtype=np.float64) * [w_, h_]
            self._rig = CurveRig(c.curve_pts_px('A'), c.curve_pts_px('B'),
                                 pairs, k, c.c_reach, bias=c.narrowest_bias(),
                                 top_pts=top_px, overrides=ovr, hold=c.c_hold,
                                 hip_pts=hip_px)
            self._rig_key = key
        self._rig.ov_w = self._override_strength()
        return self._rig if self._rig.ok else None

    def _protect_atten(self, px, py):
        """1 - protected-zone mask at the given pixel positions (same zones
        and falloff as the box method)."""
        zones = self.canvas.protect_active_points()
        if not zones:
            return np.ones_like(px, dtype=np.float64)
        pr_px = self.canvas.protect_radius_px()
        if pr_px <= 1e-3:
            return np.ones_like(px, dtype=np.float64)
        h, w = self.img.shape[:2]
        mask = np.zeros_like(px, dtype=np.float64)
        for zu, zv in zones:
            d = np.hypot(px - zu * w, py - zv * h)
            m = np.clip(d / pr_px, 0.0, 1.0)
            zm = np.clip((1.0 - curve_smoothstep(m)) * 10.0, 0.0, 1.0)
            mask = np.maximum(mask, zm)
        return 1.0 - mask

    def _magnifier_atten(self):
        """Spatial pull multiplier from the 'Override curve' magnifier
        entries ('B6 2' = pull twice as hard near blue dot 6). Weight 1 at
        the dot, fading smoothly to 0 at its neighbouring dots on the same
        curve (radius = mean length of the adjacent curve segments), so
        unlisted neighbours keep their normal pull; several entries multiply.
        Like the protected zones this is evaluated at the destination pixel
        position, and it multiplies the pull AFTER the envelope, so it can
        never create pull outside the T..H range."""
        if self.img is None:
            return None
        c = self.canvas
        entries = []
        h, w = self.img.shape[:2]
        for which, pts_norm in (("A", c.cA), ("B", c.cB)):
            facs = c.c_mag.get(which) or {}
            if not facs or not pts_norm:
                continue
            pts = np.asarray(pts_norm, dtype=np.float64) * [w, h]
            n = len(pts)
            for i, m in facs.items():
                i = int(i)
                if not (0 <= i < n):
                    continue
                ds = []
                if i > 0:
                    ds.append(float(np.linalg.norm(pts[i] - pts[i - 1])))
                if i < n - 1:
                    ds.append(float(np.linalg.norm(pts[i + 1] - pts[i])))
                r = float(np.mean(ds)) if ds else 0.15 * min(w, h)
                entries.append((float(pts[i, 0]), float(pts[i, 1]),
                                float(min(max(m, 0.0), 10.0)), max(r, 8.0)))
        if not entries:
            return None

        def atten(x, y):
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            out = np.ones_like(x)
            for px, py, m, r in entries:
                d = np.hypot(x - px, y - py)
                wgt = 0.5 * (1.0 + np.cos(np.pi * np.clip(d / r, 0.0, 1.0)))
                out = out * (1.0 + (m - 1.0) * wgt)
            return out

        return atten

    def _curve_attens(self):
        """Combined spatial multiplier for the curve pull: protected zones
        and 'Override curve' pull magnifiers (multiplied together)."""
        fns = []
        if self.canvas.protect_active_points():
            fns.append(self._protect_atten)
        mag = self._magnifier_atten()
        if mag is not None:
            fns.append(mag)
        if not fns:
            return None
        if len(fns) == 1:
            return fns[0]

        def combined(x, y):
            out = fns[0](x, y)
            for f in fns[1:]:
                out = out * f(x, y)
            return out

        return combined

    def _curve_maps(self, X, Y, w, h, strength, profile):
        rig = self._curve_rig()
        if rig is None:
            return None
        return rig.maps(X, Y, strength, profile, self._curve_attens())

    def _curve_track(self, P, strength, profile):
        rig = self._curve_rig()
        if rig is None:
            return np.asarray(P, dtype=np.float64).reshape(-1, 2)
        return rig.track(P, strength, profile, self._curve_attens())

    def _curve_inside_mask(self, X, Y):
        rig = self._curve_rig()
        if rig is None:
            return np.zeros(np.shape(X), dtype=bool)
        return rig.inside_mask(X, Y)

    def _curve_baseline(self):
        """Counterpart of the box method's baseline: the two ends of the
        narrowest pull line, and the hip size from the black hip dots."""
        if self.img is None or self._curve_rig() is None:
            return ("Curve pull: draw the two curves and make at least two "
                    "pull lines first (steps 1 and 2).")
        pts = self.canvas.waist_points_px()
        waist_0 = float(np.linalg.norm(pts[1] - pts[0]))
        _, hip_px, _, _, _ = self.canvas.curve_ratio_values()
        if hip_px <= 1e-6 or waist_0 <= 1e-6:
            return "could not measure the waist line or the hip dots."
        return {"waist": waist_0, "hip": hip_px, "ratio": waist_0 / hip_px, "pts": pts}

    def _update_curve_moved(self, strength):
        """Remember where the narrowest line's ends ended up (shown in green)."""
        pts = self.canvas.waist_points_px()
        if pts is None or self._curve_rig() is None:
            self.canvas.c_moved = None
            return
        h, w = self.img.shape[:2]
        moved, _ok = self._track_points(pts, strength, self._make_profile(),
                                        self._n_iter(), w, h)
        self.canvas.c_moved = np.asarray(moved, dtype=np.float64)

    def _curve_info_line(self):
        c = self.canvas
        pairs = c.sorted_pairs()
        wp = c.waist_pair()
        if not pairs:
            return "Curve pull: no pull lines yet"
        k = pairs.index(wp) + 1 if wp in pairs else 0
        n_ov = len(c.override_spans("A")) + len(c.override_spans("B"))
        extra = ", %d override span(s)" % n_ov if n_ov else ""
        fit = getattr(self, "_target_fit_raw", None)
        if fit is not None:
            smax = max(self.strength_max.value(), 1e-9)
            pct = 100.0 * min(max(fit, 0.0), smax) / smax
            extra += ", projected fit %.0f%% pull (target %.2f)" % (
                pct, self.target_whr_slider.value() / 100.0)
        return "Pull lines: %d, narrowest = line %d%s" % (len(pairs), k, extra)

    # ---------- target curve (projected outline) + Debug Curves ----------
    TARGET_PER_SEGMENT = 24         # curve samples between two neighbouring dots
    TARGET_BOX_ROWS = 48            # rows scanned for the box method

    def _raw_strength(self):
        return self.strength_slider.value() / 1000.0 * self.strength_max.value()

    def _target_key(self):
        """Everything the projected outline depends on. While this is
        unchanged the previously computed curves are reused."""
        c = self.canvas
        h, w = self.img.shape[:2]
        k = [id(self.img), w, h, self.strength_slider.value(), self.strength_max.value(),
             self.profile_combo.currentIndex(), self.profile_exp.value(), self._n_iter(),
             self.falloff_combo.currentText(), self.pull_mode_combo.currentText(),
             self.auto_tol_spin.value(), c.curve_mode, c.push_enabled, c.push2_enabled,
             (c.push_u, c.push_v, c.push2_u, c.push2_v),
             getattr(c, "pancake_strength", None),
             getattr(c, "pancake_outside_guides", None),
             tuple(tuple(q) for q in c.protect_active_points()), c.protect_radius_px(),
             self.target_whr_slider.value()]
        if c.curve_mode:
            rig = self._curve_rig()
            k += [rig is not None, getattr(self, "_rig_key", None), tuple(c.cA),
                  tuple(c.cB), tuple(c.c_pairs), tuple(c.c_hip), tuple(c.c_top),
                  tuple(c.override_spans("A")), tuple(c.override_spans("B")),
                  tuple(sorted((c.c_mag.get("A") or {}).items())),
                  tuple(sorted((c.c_mag.get("B") or {}).items()))]
        else:
            k += [c.corner_TL, c.corner_TR, c.corner_BL, c.corner_BR,
                  c.center_u, c.center_v]
        return repr(k)

    def target_curves_for_paint(self, dragging=False):
        """Called by the canvas on every repaint (also while dots are being
        dragged: recomputing takes ~2-10 ms). None = nothing to draw."""
        if self.img is None:
            return None
        if not self.canvas.curve_mode and self._raw_strength() <= 1e-9:
            return None
        key = self._target_key()
        cached = getattr(self, "_target_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            tc = self.compute_target_curves()
        except Exception:
            import traceback
            traceback.print_exc()
            tc = None
        self._target_cache = (key, tc)
        return tc

    def compute_target_curves(self):
        """Where the body outline between the T and H dots (curve pull), or
        between the box's top and bottom edge (box squeeze), ends up with the
        current pull settings. Returns {'mode', 'sides': [{'name', 'src',
        'dst', ...}, ...], ...} or None.

        'src' points lie on the outline BEFORE the pull; 'dst' is the same
        points after it, obtained with the very same tracking the Auto fit
        uses, so the dotted line matches the rendered result.

        Curve pull: the pull strength is fitted (same tracking as Auto fit
        WHR) so the projected waist line hits the target waist-to-hip ratio
        from the target slider, and the dotted preview follows that slider."""
        if self.img is None:
            return None
        h, w = self.img.shape[:2]
        profile = self._make_profile()
        n_iter = self._n_iter()
        if self.canvas.curve_mode:
            sides, why = self._target_sides_curve()
            if not sides:
                self._target_fit_raw = None
                self._target_why = why
                return None
            raw = self._fit_strength_for_target()
            if raw is None:
                self._target_fit_raw = None
                self._target_why = ("Curve pull: the projected fit needs a "
                                    "measurable waist line and hip dots.")
                return None
            self._target_fit_raw = raw
            if getattr(self, "_target_fit_shown", None) != raw:
                self._target_fit_shown = raw
                self.refresh_ratio()
        else:
            self._target_fit_raw = None
            raw = self._raw_strength()
            sides, why = self._target_sides_box(w, h)
            if not sides:
                self._target_why = why
                return None
        pts = np.concatenate([s["src"] for s in sides], axis=0)
        moved, _ok = self._track_points(pts, raw, profile, n_iter, w, h)
        k = 0
        for s in sides:
            n = len(s["src"])
            s["dst"] = np.asarray(moved[k:k + n], dtype=np.float64)
            k += n
        self._target_why = ""
        tc = {"mode": "curve" if self.canvas.curve_mode else "box", "sides": sides,
              "strength": raw, "n_iter": n_iter, "w": w, "h": h}
        if self.canvas.curve_mode:
            tc["fit_raw"] = raw
        return tc

    def _fit_strength_for_target(self):
        """Curve pull: raw pull strength for which the moved waist line is
        exactly target WHR x hip-dot width long (the same tracking the Auto
        fit uses, so the projected curve matches what Auto fit WHR would
        produce). Returns 0.0 when the target is at/above the natural ratio,
        the max pull when even that cannot reach the target, or None when the
        waist line / hip dots are not measurable."""
        c = self.canvas
        pts = c.waist_points_px()
        hip_px = c.curve_ratio_values()[1]
        if pts is None or hip_px <= 1e-6:
            return None
        waist_0 = float(np.linalg.norm(pts[1] - pts[0]))
        if waist_0 <= 1e-6:
            return None
        target = self.target_whr_slider.value() / 100.0
        if target * hip_px >= waist_0:
            return 0.0                    # already narrower than the target
        smax = max(float(self.strength_max.value()), 1e-6)
        profile = self._make_profile()
        h, w = self.img.shape[:2]

        def waist_at(raw):
            moved, _ok = self._track_points(pts, raw, profile, self._n_iter(), w, h)
            return float(np.linalg.norm(moved[1] - moved[0]))

        goal = target * hip_px
        if waist_at(smax) > goal:
            return smax                   # even the strongest pull stays wider
        lo, hi = 0.0, smax                # the waist narrows as the pull grows
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if waist_at(mid) > goal:
                lo = mid
            else:
                hi = mid
        return lo if abs(waist_at(lo) - goal) <= abs(waist_at(hi) - goal) else hi

    def _target_sides_curve(self):
        c = self.canvas
        if len(c.cA) < 2 or len(c.cB) < 2:
            return [], "Both curves need at least 2 numbered dots."
        if self._curve_rig() is None:
            return [], "No pull region yet (needs at least 2 pull lines)."
        dense = {}
        for which in ("A", "B"):
            pts = c.curve_pts_px(which)
            a = np.linspace(0.0, len(pts) - 1.0, (len(pts) - 1) * self.TARGET_PER_SEGMENT + 1)
            dense[which] = (a, hermite_curve(pts, a))
        wh = np.array([max(c.img_w, 1), max(c.img_h, 1)], dtype=np.float64)
        T = np.array(c.c_top, dtype=np.float64) * wh
        H = np.array(c.c_hip, dtype=np.float64) * wh

        def nearest(which, q):
            d = np.hypot(*(dense[which][1] - q).T)
            i = int(np.argmin(d))
            return i, float(d[i])

        def assign(D):
            """Which of the two dots belongs to curve A and which to B (the
            assignment with the smaller total distance to the curves)."""
            a0, da0 = nearest("A", D[0])
            b1, db1 = nearest("B", D[1])
            a1, da1 = nearest("A", D[1])
            b0, db0 = nearest("B", D[0])
            if da0 + db1 <= da1 + db0:
                return (a0, b1), (D[0], D[1])
            return (a1, b0), (D[1], D[0])

        (tA, tB), (T_A, T_B) = assign(T)
        (hA, hB), (H_A, H_B) = assign(H)
        sides = []
        for name, iT, iH, dT, dH in (("A", tA, hA, T_A, H_A), ("B", tB, hB, T_B, H_B)):
            if iT == iH:
                continue
            idx = np.arange(iT, iH + 1) if iT < iH else np.arange(iT, iH - 1, -1)
            sides.append({"name": name, "src": dense[name][1][idx].copy(),
                          "param": dense[name][0][idx].copy(), "T": dT, "H": dH})
        if len(sides) < 2:
            return [], "The T and H dots sit on the same spot of a curve."
        return sides, ""

    def _target_sides_box(self, w, h):
        """Box method: scan rows from the box's top edge to its bottom edge
        and take the first / last non-background pixel as the left / right
        outline (the same background test the waist finders use)."""
        c = self.canvas
        TL = np.array(c.corner_TL, dtype=np.float64) * [w, h]
        TR = np.array(c.corner_TR, dtype=np.float64) * [w, h]
        BL = np.array(c.corner_BL, dtype=np.float64) * [w, h]
        BR = np.array(c.corner_BR, dtype=np.float64) * [w, h]
        img = self.img
        patch = 8
        corners = [img[0:patch, 0:patch], img[0:patch, w - patch:w],
                   img[h - patch:h, 0:patch], img[h - patch:h, w - patch:w]]
        grey = np.median(np.array([q.reshape(-1, 3).mean(axis=0) for q in corners]), axis=0)
        tol = float(self.auto_tol_spin.value())
        left, right, vs = [], [], []
        for v in np.linspace(0.0, 1.0, self.TARGET_BOX_ROWS):
            a = TL + v * (BL - TL)
            b = TR + v * (BR - TR)
            n = max(64, int(np.hypot(*(b - a))))
            ts = np.linspace(0.0, 1.0, n)
            xs = a[0] + ts * (b[0] - a[0])
            ys = a[1] + ts * (b[1] - a[1])
            ix = np.clip(xs.astype(np.int32), 0, w - 1)
            iy = np.clip(ys.astype(np.int32), 0, h - 1)
            ng = np.abs(img[iy, ix].astype(np.float32) - grey[None, :]).max(axis=1) > tol
            # need 3 non-background samples in a row, so single noisy pixels do not count
            ok = np.convolve(ng.astype(np.int32), np.ones(3, dtype=np.int32), "same") >= 3
            hit = np.nonzero(ok)[0]
            if hit.size < 2:
                continue
            left.append([xs[hit[0]], ys[hit[0]]])
            right.append([xs[hit[-1]], ys[hit[-1]]])
            vs.append(v)
        if len(vs) < 3:
            return [], ("The body outline could not be found between the box's top and "
                        "bottom edge (background test: corners of the image).")
        vs = np.array(vs)
        return [{"name": "L", "src": np.array(left), "v": vs},
                {"name": "R", "src": np.array(right), "v": vs}], ""

    # --- Debug Curves ---
    def debug_curves(self):
        """Debug Curves button: write debug-curves.txt next to the loaded image
        (or the working directory) with the numbered-dot curves and the
        projected curves."""
        if self.img is None:
            self._fit_note = "Debug Curves: load an image first."
            self.refresh_ratio()
            return
        try:
            text = self._debug_curves_text()
        except Exception:
            import traceback
            text = "debug-curves: the report could not be built.\n\n" + traceback.format_exc()
        folder = getattr(self, "_image_dir", "") or os.getcwd()
        path = os.path.join(folder, "debug-curves.txt")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError:
            path = os.path.join(os.getcwd(), "debug-curves.txt")
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)
            except OSError as e:
                self._fit_note = "Debug Curves: could not write the file (%s)" % e
                self.refresh_ratio()
                return
        self._fit_note = "Debug curves saved to:\n" + path
        self.refresh_ratio()

    def _debug_curves_text(self):
        import datetime
        c = self.canvas
        h, w = self.img.shape[:2]
        raw = self._raw_strength()
        profile = self._make_profile()
        n_iter = self._n_iter()
        curve = c.curve_mode
        L = []
        add = L.append

        def xy(a):
            return "%9.2f %9.2f" % (a[0], a[1])

        def cum(poly):
            if len(poly) < 2:
                return np.zeros(len(poly))
            return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])

        add("waist-pull debug-curves")
        add("generated : " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        add("image     : %s  (%d x %d px)" % (getattr(self, "_image_stem", "") or "(unnamed)", w, h))
        add("method    : " + ("Curve pull (two curves)" if curve else "Box squeeze (original)"))
        add("slider    : %d / 1000" % self.strength_slider.value())
        add("max pull  : %.3f" % self.strength_max.value())
        add("raw strength = slider/1000 * max pull = %.5f" % raw)
        if curve:
            add("pull amount at the narrowest line (fraction closed) = %.4f"
                % (PULL_CAP * float(np.tanh(raw / PULL_CAP))))
        add("passes    : %d" % n_iter)
        add("profile   : %s, exponent %.2f" % (PROFILES[self.profile_combo.currentIndex()][0],
                                               self.profile_exp.value()))
        add("Coordinates are image pixels (x right, y down). Numbered dots use the")
        add("numbers shown on screen (1-based).")
        add("")

        tc = self.compute_target_curves()

        if curve:
            wh = np.array([w, h], dtype=np.float64)
            A = c.curve_pts_px("A")
            B = c.curve_pts_px("B")
            T = np.array(c.c_top, dtype=np.float64) * wh
            H = np.array(c.c_hip, dtype=np.float64) * wh
            wp = c.waist_points_px()
            wr = c.curve_ratio_values()
            add("== Settings (curve pull) ==")
            add("reach beyond curves        : %.0f %%" % (c.c_reach * 100.0))
            add("edge hold outside curves   : %.0f %%" % (c.c_hold * 100.0))
            rig = self._curve_rig()
            if rig is not None:
                den = max(rig.Lend, 1e-9)
                add("T/H body limits (A)      : T %.3f  H %.3f  (0 = top end, 1 = hip end)"
                    % (rig.LtA / den, rig.LhA / den))
                add("T/H body limits (B)      : T %.3f  H %.3f"
                    % (rig.LtB / den, rig.LhB / den))
            add("circle-X position on narrowest line : %.3f  (0 = curve A end, 1 = curve B end)"
                % c.narrowest_bias())
            ovr = self._parsed_overrides()
            if ovr:
                nm = {"A": "B", "B": "O"}
                add("override curves            : %s   strength %.2f (pancake strength, 0-1)" % (
                    ", ".join("%s%d-%s%d" % (nm[s], i + 1, nm[s], j + 1) for s, i, j in ovr),
                    self._override_strength()))
            else:
                add("override curves            : none")
            mags = c.magnifier_entries()
            if mags:
                add("pull magnifiers            : %s" % ", ".join(
                    "%s%d x%g" % ("B" if which == "A" else "O", i + 1, m)
                    for which, i, m in mags))
            add("T dots (no pull above)     : %s | %s   width %.2f" % (
                xy(T[0]).strip(), xy(T[1]).strip(), float(np.linalg.norm(T[1] - T[0]))))
            add("H dots (hip)               : %s | %s   width %.2f" % (
                xy(H[0]).strip(), xy(H[1]).strip(), float(np.linalg.norm(H[1] - H[0]))))
            if wp is not None:
                add("narrowest line             : %s | %s   length %.2f" % (
                    xy(wp[0]).strip(), xy(wp[1]).strip(), float(np.linalg.norm(wp[1] - wp[0]))))
            add("waist/hip = %.4f   waist/top = %.4f   (as displayed)" % (wr[2], wr[4]))
            add("target WHR                 : %.2f  (the projected curve is fitted to this)"
                % (self.target_whr_slider.value() / 100.0))
            fit = getattr(self, "_target_fit_raw", None)
            if fit is not None:
                smax = max(self.strength_max.value(), 1e-9)
                add("projected curve fitted at  : raw pull %.4f (%.0f%% of max pull %.3f)"
                    % (fit, 100.0 * min(max(fit, 0.0), smax) / smax, smax))
            add("")

            allp = np.vstack([A, B])
            moved, _ok = self._track_points(allp, raw, profile, n_iter, w, h)
            mA, mB = moved[:len(A)], moved[len(A):]
            pairs = c.sorted_pairs()
            partA = {i: [] for i in range(len(A))}
            partB = {j: [] for j in range(len(B))}
            for ia, ib in pairs:
                partA[ia].append(ib + 1)
                partB[ib].append(ia + 1)
            for name, P, M, part in (("A", A, mA, partA), ("B", B, mB, partB)):
                add("== Numbered dots, curve %s (%d dots) ==" % (name, len(P)))
                add("   #       x         y         u        v   paired with |   proj. x    proj. y"
                    "        dx        dy")
                for i in range(len(P)):
                    pw = ",".join(str(q) for q in part[i]) or "-"
                    add("%4d %s  %8.5f %8.5f  %-11s | %s  %9.2f %9.2f" % (
                        i + 1, xy(P[i]), P[i][0] / w, P[i][1] / h, pw, xy(M[i]),
                        M[i][0] - P[i][0], M[i][1] - P[i][1]))
                add("")
            add("== Pull lines (A# - B#): length before / after the pull ==")
            wpair = c.waist_pair()
            for k, (ia, ib) in enumerate(pairs):
                l0 = float(np.linalg.norm(A[ia] - B[ib]))
                l1 = float(np.linalg.norm(mA[ia] - mB[ib]))
                add("%3d: A%-3d - B%-3d  %9.2f -> %9.2f   x%.3f%s" % (
                    k + 1, ia + 1, ib + 1, l0, l1, l1 / l0 if l0 > 1e-9 else 0.0,
                    "   <- narrowest" if (ia, ib) == wpair else ""))
            add("")
        else:
            TL = np.array(c.corner_TL) * [w, h]
            TR = np.array(c.corner_TR) * [w, h]
            BL = np.array(c.corner_BL) * [w, h]
            BR = np.array(c.corner_BR) * [w, h]
            add("== Settings (box squeeze) ==")
            add("box corners TL/TR/BR/BL    : %s | %s | %s | %s" % (
                xy(TL).strip(), xy(TR).strip(), xy(BR).strip(), xy(BL).strip()))
            add("circle-X (centre)          : %s" % xy(np.array([c.center_u * w, c.center_v * h])).strip())
            add("pull mode / falloff        : %s / %s" % (self.pull_mode_combo.currentText(),
                                                           self.falloff_combo.currentText()))
            wr = c.ratio_values()
            add("waist/hip = %.4f   (as displayed)" % wr[2])
            add("There are no numbered dots or T dots in the box method; the 'actual'")
            add("outline is the body silhouette found on rows between the box's top and")
            add("bottom edge (first / last pixel that differs from the corner background).")
            add("")

        if tc is None:
            add("== Projected curve ==")
            add("none: " + (getattr(self, "_target_why", "") or "no outline available"))
            return "\n".join(L) + "\n"

        add("== Actual curve and projected curve ==")
        add("Both are sampled at the same points: 'actual' = before the pull, 'projected'")
        add("= where that point ends up (the dotted white line on screen).")
        if curve:
            add("(Curve pull: the projected curve is fitted to the target WHR shown above.)")
        add("")
        for s in tc["sides"]:
            src, dst = s["src"], s["dst"]
            disp = np.hypot(*(dst - src).T)
            cs, cd = cum(src), cum(dst)
            if curve:
                add("-- side %s: from T to H, %d samples --" % (s["name"], len(src)))
                add("T dot used: %s   H dot used: %s" % (xy(s["T"]).strip(), xy(s["H"]).strip()))
                add("   i  dot-pos |    actual x    actual y |  projected x  projected y |"
                    "       dx        dy  |move| | arc actual / projected")
            else:
                add("-- side %s (%s outline), %d rows --" % (
                    s["name"], "left" if s["name"] == "L" else "right", len(src)))
                add("   i     v   |    actual x    actual y |  projected x  projected y |"
                    "       dx        dy  |move| | arc actual / projected")
            for i in range(len(src)):
                lead = ("%7.3f" % (s["param"][i] + 1.0)) if curve else ("%6.3f" % s["v"][i])
                add("%4d %s | %s | %s | %9.2f %9.2f %7.2f | %9.2f %9.2f" % (
                    i, lead, xy(src[i]), xy(dst[i]), dst[i][0] - src[i][0],
                    dst[i][1] - src[i][1], disp[i], cs[i], cd[i]))
            add("length actual %.2f   length projected %.2f   mean move %.2f   max move %.2f "
                "(at sample %d)" % (cs[-1], cd[-1], float(disp.mean()), float(disp.max()),
                                    int(np.argmax(disp))))
            add("")

        if not curve:
            L_, R_ = tc["sides"]
            add("-- width of the outline per row (right - left, along the row) --")
            add("   i     v |   before     after    ratio")
            for i in range(len(L_["src"])):
                w0 = float(np.linalg.norm(R_["src"][i] - L_["src"][i]))
                w1 = float(np.linalg.norm(R_["dst"][i] - L_["dst"][i]))
                add("%4d %.3f | %9.2f %9.2f   %.3f" % (i, L_["v"][i], w0, w1,
                                                       w1 / w0 if w0 > 1e-9 else 0.0))
            add("")
        return "\n".join(L) + "\n"

    def _on_protect_changed(self, value):
        self.canvas.protect_r_norm = value / 1000.0
        self.canvas.update()

    def _on_protect_toggled(self, checked):
        self.canvas.protect_enabled = checked
        self.protect_count_spin.setEnabled(checked)
        self.canvas.update()

    def _on_protect_count_changed(self, value):
        self.canvas.protect_count = int(value)
        self.canvas.update()

    def _on_pancake_strength_changed(self, value):
        # Curve pull: the slider spans 0..1 over its full range (it drives
        # the override-curve flatten strength). Box squeeze: 0..20, as before
        # (the pancake warp needs the headroom).
        if self.canvas.curve_mode:
            self.canvas.pancake_strength = value / 2000.0
        else:
            self.canvas.pancake_strength = value / 100.0
        self._update_pancake_label()
        self.canvas.update()

    def _update_pancake_label(self):
        """'Pancake strength (yellow -> slash): #.##' — the effective
        strength, two decimals (box squeeze can reach into the tens)."""
        self.pancake_label.setText(
            "Pancake strength (yellow -> slash): %.2f"
            % float(getattr(self.canvas, "pancake_strength", 0.0)))

    def _sync_pancake_slider(self):
        """Position the Pancake strength slider for the current mode so it
        represents the stored strength (curve pull: 0..1 across the slider,
        box squeeze: 0..20). Signals are blocked: switching modes must not
        change the stored value, only the slider's meaning."""
        s = float(getattr(self.canvas, "pancake_strength", 0.0))
        sl = self.pancake_strength_slider
        sl.blockSignals(True)
        if self.canvas.curve_mode:
            sl.setValue(int(round(min(max(s, 0.0), 1.0) * 2000.0)))
        else:
            sl.setValue(int(round(min(max(s, 0.0), 20.0) * 100.0)))
        sl.blockSignals(False)
        self._update_pancake_label()

    def _on_pancake_toggled(self, checked):
        self.canvas.push_enabled = checked
        self.canvas.push2_enabled = checked
        self.canvas.update()

    def _on_pancake_outside_toggled(self, checked):
        self.canvas.pancake_outside_guides = checked
        self.canvas.update()

    def _on_pancake_visible_toggled(self, checked):
        self.canvas.pancake_visible = checked
        self.canvas.update()

    def _on_center_method_changed(self, _idx=None):
        method = self.center_method_combo.currentText()
        is_manual = (method == CENTER_METHODS[4])
        self.auto_center_btn.setText("Manual center x" if is_manual else "Auto center x")
        # Leaving manual mode cancels an in-progress pick.
        if not is_manual and self.canvas.manual_mode != 0:
            self.canvas.manual_mode = 0
            self.canvas.manual_cursor = None
            self.canvas.update()

    def _on_auto_center(self):
        if self.canvas.curve_mode:
            self._curve_auto_center()
            return
        method = self.center_method_combo.currentText()
        if method == CENTER_METHODS[4]:
            self._start_manual_center()
            return

        tol = self.auto_tol_spin.value()
        result = self.canvas.find_center_x(method, tolerance=tol)
        if result is None:
            print(f"Auto center x ({method}): no silhouette found inside the box.")
            return
        u, v = result
        self.canvas.center_u = u
        self.canvas.center_v = v
        self.canvas.update()
        self.refresh_ratio()
        print(f"Auto center x ({method}): moved circle-X to u={u:.3f}, v={v:.3f}")

        # Blink the diagnostic segment for this finder.
        seg = self.canvas.debug_segment_for_method(method, tolerance=tol)
        if seg is not None:
            pl, pr = seg
            self.canvas.show_debug_line(pl, pr)

    def _curve_auto_center(self):
        """Curve-pull 'Auto center x': move the circle-X back to the program's
        estimate on the current red narrowest line — the underarm↔hip
        diagonal crossing projected onto it — undoing a hand-dragged centre.
        A manual 'Pick narrowest line' pick is kept (it only changes which
        line the estimate sits on)."""
        c = self.canvas
        if c.waist_points_px() is None:
            self.set_curve_status("Curve pull: draw both curves first — "
                                  "no narrowest line to centre on yet.")
            return
        c._center_user_set = False
        c.snap_center_to_narrowest(prefer_intersection=True)
        c.update()
        self.refresh_ratio()
        print("Auto center x (curve pull): circle-X snapped to the program's "
              "estimate on the narrowest line.")
        self.set_curve_status(
            "Circle-X back on the program's estimate on the narrowest line "
            "(underarm↔hip diagonal crossing). Drag it along the line to "
            "override again.")

    def _start_manual_center(self):
        """Enter (or cancel) the 3-click Manual Center-X sequence."""
        if self.img is None:
            print("Manual center x: load an image first.")
            return
        # Clicking the button again while already picking cancels the sequence.
        if self.canvas.manual_mode != 0:
            self.canvas.manual_mode = 0
            self.canvas.manual_cursor = None
            self.canvas.unsetCursor()
            self.auto_center_btn.setText("Manual center x")
            print("Manual center x: cancelled.")
            self.canvas.update()
            return
        # Clear any previous manual selection and start waiting for first click.
        self.canvas.manual_mode = 1
        self.canvas.manual_p1 = None
        self.canvas.manual_p2 = None
        self.canvas.manual_center = None
        self.canvas.manual_cursor = None
        self.canvas.setCursor(Qt.CrossCursor)
        self.auto_center_btn.setText("Click side 1...")
        print("Manual center x: click one side of the waist, then the other, "
              "then the desired Centre-X position on the line. "
              "(Click the button again to cancel.)")
        self.canvas.update()

    def _on_manual_center_finished(self):
        """Called by the canvas after the third click locks the Centre-X."""
        self.canvas.unsetCursor()
        self.auto_center_btn.setText("Manual center x")
        c = self.canvas.manual_center
        if c is not None:
            print(f"Manual center x: Centre-X set to u={c[0]:.3f}, v={c[1]:.3f}")
            if self.canvas.manual_p1 is not None and self.canvas.manual_p2 is not None:
                p1 = np.array(self.canvas.manual_p1)
                p2 = np.array(self.canvas.manual_p2)
                # Convert to pixels for a useful log message.
                w, h = self.canvas.img_w, self.canvas.img_h
                length = float(np.linalg.norm((p2 - p1) * np.array([w, h])))
                print(f"Manual center x: waist line length ≈ {length:.0f} px")
        self.refresh_ratio()

    def keyPressEvent(self, ev):
        if self.canvas.curve_mode and self.canvas.c_state != 0:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.canvas.curve_finish()
                return
            if ev.key() == Qt.Key_Escape:
                self.canvas.curve_cancel()
                return
        if ev.key() == Qt.Key_Escape and self.canvas.manual_mode != 0:
            self.canvas.manual_mode = 0
            self.canvas.manual_cursor = None
            self.canvas.unsetCursor()
            self.auto_center_btn.setText("Manual center x")
            print("Manual center x: cancelled (Esc).")
            self.canvas.update()
            return
        super().keyPressEvent(ev)

    def _on_center_toggled(self, checked):
        self.canvas.center_visible = checked
        self.canvas.update()

    def _on_guides_toggled(self, checked):
        self.canvas.guides_visible = checked
        self.canvas.update()

    def _on_torso_center_toggled(self, checked):
        self.canvas.torso_center_visible = checked
        self.canvas.update()

    def _on_target_whr_changed(self, value):
        self.target_whr_label.setText(f"target = {value/100.0:.2f}")
        # Curve pull: the projected curve is fitted to this ratio; repaint so
        # the dotted preview follows the slider live.
        self.canvas.update()

    def refresh_ratio(self):
        if self.canvas.curve_mode:
            waist_px, hip_px, ratio, top_px, wtr = self.canvas.curve_ratio_values()
        else:
            waist_px, hip_px, ratio = self.canvas.ratio_values()
            top_px, wtr = 0.0, 0.0
        v_box = self.canvas.center_v_in_box(
            self.canvas.img_w, self.canvas.img_h)
        # Flip so the displayed value is 0 at the hips and 1 at the underarms.
        v_center = 1.0 - v_box
        text = (
            f"waist/hip = {ratio:.3f}\n"
            f"(waist: {waist_px:.0f} px, hip: {hip_px:.0f} px)\n"
        )
        if self.canvas.curve_mode:
            text += (
                f"waist/top = {wtr:.3f}\n"
                f"(top: {top_px:.0f} px)\n"
                + self._curve_info_line()
            )
        else:
            text += f"Center-X vertical height = {v_center:.2f}"
        note = getattr(self, "_fit_note", "")
        if note:
            text += "\n" + note
        self.ratio_label.setText(text)

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if not path:
            return
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return
        self.img = img
        self.canvas.set_image(img)
        self.result = None
        self._fit_note = ""
        self._image_stem = os.path.splitext(os.path.basename(path))[0]
        self._image_dir = os.path.dirname(path)
        self.setWindowTitle(f"{self._base_title} — {os.path.basename(path)}")
        self.refresh_ratio()
        
        self.canvas.debug_line = None
        self.canvas.debug_line_visible = False
        timer = getattr(self.canvas, "_debug_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()

        self.canvas.curve_clear()

        # Clear any previous manual Center-X selection.
        self.canvas.manual_mode = 0
        self.canvas.manual_p1 = None
        self.canvas.manual_p2 = None
        self.canvas.manual_center = None
        self.canvas.manual_cursor = None
        self.canvas.unsetCursor()
        if self.center_method_combo.currentText() == CENTER_METHODS[4]:
            self.auto_center_btn.setText("Manual center x")

    def save_result(self):
        if self.result is None:
            self.update_result()
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save result", "warped.png",
            "PNG (*.png);;JPEG (*.jpg)")
        if path:
            cv2.imwrite(path, self.result)

    def revert(self):
        if self.img is None:
            return
        self.result = None
        self._fit_note = ""
        self.canvas.c_moved = None
        self.canvas.set_image(self.img)
        self.refresh_ratio()

        self.canvas.debug_line = None
        self.canvas.debug_line_visible = False
        timer = getattr(self.canvas, "_debug_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()

    def open_preview_window(self):
        if self.result is None:
            self.update_result()
        if self.result is None:
            return
        win = PreviewWindow(self.result, "Preview")
        win.show()
        self.preview_windows.append(win)

    def _make_profile(self):
        idx = self.profile_combo.currentIndex()
        p = self.profile_exp.value()
        return PROFILES[idx][1](p)

    def _render_with_strength(self, base_strength, strength_max):
        """Full pipeline (all iterations + pancake) at a given strength_max.
        Returns the rendered BGR array without touching self.result or the
        canvas."""
        strength = base_strength * strength_max
        profile = self._make_profile()
        n_iter = self._n_iter()

        out = self.img
        for _ in range(n_iter):
            out = self._warp_once(out, strength, profile)
        out = self._pancake_pass(out)
        return out

    FIT_MAX_STEPS = 12      # upper bound on evaluations (used for progress display)

    def _whr_baseline(self, tol, method):
        """Pick the two waist pixels on the ORIGINAL image and the hip size.
        Returns a dict {waist, hip, ratio, pts} or an error message (str).

        pts are the two pixels whose motion defines the waist: for Manual
        they are exactly the two points you clicked; for the automatic
        finders, the ends of the waist line the finder found."""
        if self.canvas.curve_mode:
            return self._curve_baseline()
        h, w = self.img.shape[:2]
        if method == CENTER_METHODS[4]:
            if self.canvas.manual_p1 is None or self.canvas.manual_p2 is None:
                return ("Manual Center-X: define the waist line first "
                        "(click 'Manual center x' and pick the two sides "
                        "plus the Centre-X).")
            pts = np.array([np.array(self.canvas.manual_p1, dtype=np.float64) * [w, h],
                            np.array(self.canvas.manual_p2, dtype=np.float64) * [w, h]])
        else:
            res0 = self.canvas._waist_row_endpoints(
                self.img, tolerance=tol, method=method)
            if res0 is None:
                return (f"{method} could not find a waist row on the original "
                        f"image (is the box on grey, subject inside?).")
            pts = np.array([res0[2], res0[3]], dtype=np.float64)
        waist_0 = float(np.linalg.norm(pts[1] - pts[0]))
        # Hip size is the hip-dots span, same as the on-screen ratio.
        _, hip_guide, _ = self.canvas.ratio_values()
        if hip_guide <= 1e-6 or waist_0 <= 1e-6:
            return "could not measure hip dots."
        return {"waist": waist_0, "hip": hip_guide,
                "ratio": waist_0 / hip_guide, "pts": pts}

    def _whr_at_slider(self, k, base, tol, method, strength_max):
        """WHR the image has at strength-slider position k (0..1000), read
        from where the two waist pixels end up: distance between the moved
        pixels / hip size. No rendering and no silhouette detection.
        Returns (ratio, waist_px, moved_pts or None)."""
        h, w = self.img.shape[:2]
        moved, ok = self._track_points(
            base["pts"], (k / 1000.0) * strength_max, self._make_profile(),
            self._n_iter(), w, h)
        if ok:
            waist_px = float(np.linalg.norm(moved[1] - moved[0]))
            return waist_px / base["hip"], waist_px, moved
        # Could not follow the pixels (e.g. a hard pancake edge): render and
        # measure the silhouette instead.
        rendered = self._render_with_strength(k / 1000.0, strength_max)
        res = self.canvas._waist_row_endpoints(
            rendered, tolerance=tol, method=method)
        if res is None:
            return 0.0, 0.0, None
        return (float(res[0]) / base["hip"], float(res[0]),
                np.array([res[2], res[3]], dtype=np.float64))

    def _fit_whr_core(self, target, tol, method, base, strength_max,
                      on_begin=None, on_step=None, render=True):
        """Find the pull-strength slider position (0..1000) at which the moved
        waist pixels are `target` x hip size apart. Pure: it never touches
        the window state.

        on_begin(step, max_steps)  - called before each evaluation
        on_step(step, max_steps, k, waist_px, ratio, err)
                                   - called after each evaluation
        Either may return True to cancel the search.

        Returns a dict (slider, ratio, waist, err, rendered, moved, steps,
        cancelled). rendered is the image at that slider if render=True.
        """
        hip_ref = base["hip"]
        if strength_max <= 1e-9 or hip_ref <= 1e-9 or target <= 0:
            return None
        max_steps = self.FIT_MAX_STEPS
        cache = {}
        st = {"n": 0, "cancel": False}

        def ev(k):
            if k in cache:
                return cache[k]
            st["n"] += 1
            shown = min(st["n"], max_steps)
            if on_begin is not None and on_begin(shown, max_steps):
                st["cancel"] = True
            r = self._whr_at_slider(k, base, tol, method, strength_max)
            cache[k] = r
            if (on_step is not None and not st["cancel"]
                    and on_step(shown, max_steps, k, r[1], r[0], abs(r[0] - target))):
                st["cancel"] = True
            return r

        # The moved distance only shrinks as the pull grows, so bisect on the
        # slider. Each evaluation is just a few tiny array operations.
        lo, hi = 0, 1000
        r_hi = ev(hi)
        if st["cancel"]:
            return {"cancelled": True, "slider": None}
        if r_hi[0] > target:
            best_k = hi                     # even the strongest pull can't reach it
        else:
            while hi - lo > 1 and not st["cancel"]:
                mid = (lo + hi) // 2
                if ev(mid)[0] > target:
                    lo = mid
                else:
                    hi = mid
            if st["cancel"]:
                return {"cancelled": True, "slider": None}
            best_k = lo if abs(ev(lo)[0] - target) <= abs(ev(hi)[0] - target) else hi

        ratio, waist, moved = cache[best_k]
        rendered = (self._render_with_strength(best_k / 1000.0, strength_max)
                    if render else None)
        return {"slider": best_k, "ratio": ratio, "waist": waist,
                "err": abs(ratio - target), "rendered": rendered,
                "moved": moved, "steps": st["n"], "cancelled": False}

    def _on_auto_fit_whr(self):
        if self.img is None:
            print("Auto fit WHR: no image loaded.")
            return

        target = self.target_whr_slider.value() / 100.0
        tol = self.auto_tol_spin.value()
        strength_max = self.strength_max.value()
        method = self.center_method_combo.currentText()

        base = self._whr_baseline(tol, method)
        if isinstance(base, str):
            print(f"Auto fit WHR: {base}")
            return
        waist_0, hip_ref, ratio_0 = base["waist"], base["hip"], base["ratio"]
        print(f"Auto fit WHR: method = {method}")
        print(f"Auto fit WHR: waist pixels {waist_0:.0f}px apart, "
              f"hip dots {hip_ref:.0f}px, ratio {ratio_0:.3f}, "
              f"target {target:.3f}")

        if target >= ratio_0:
            self.strength_slider.setValue(0)
            self.update_result()
            print("Auto fit WHR: target above natural ratio, "
                  "set pull strength to 0.")
            return
        if strength_max <= 1e-9:
            print("Auto fit WHR: Max pull is 0, nothing to fit.")
            return
        if strength_max / 1000.0 > 0.02:
            print(f"Auto fit WHR: note - with Max pull {strength_max:g} one "
                  f"slider step changes the pull by ~{strength_max / 1000.0:.2f}, "
                  f"so the fit can only be this precise. A lower Max pull "
                  f"(e.g. 6) gives finer control.")

        btn = self.btn_autofit
        old_text = btn.text()
        btn.setEnabled(False)

        def on_begin(step, max_steps):
            btn.setText(f"Fitting... {step} of {max_steps}")
            QApplication.processEvents()
            return False

        try:
            res = self._fit_whr_core(target, tol, method, base, strength_max,
                                     on_begin=on_begin, render=False)
        finally:
            btn.setText(old_text)
            btn.setEnabled(True)

        if res is None or res.get("slider") is None:
            print("Auto fit WHR: search failed.")
            return

        self.strength_slider.setValue(res["slider"])
        self.update_result()

        # Snap the top black waist dots onto where the waist pixels ended up.
        # The Manual line you defined is left exactly as it was.
        moved = res.get("moved")
        if self.canvas.curve_mode:
            snapped = True          # update_result() already marked the moved line
        elif moved is not None:
            snapped = self.canvas.snap_waist_dots_to_points(moved[0], moved[1])
        else:
            snapped = self.canvas.snap_waist_dots_to_measured(
                self.result, tolerance=tol, method=method)
        if snapped:
            self.canvas.update()
        else:
            print("Auto fit WHR: could not snap the waist dots.")

        print(f"Auto fit WHR: waist pixels moved from {waist_0:.0f}px to "
              f"{res['waist']:.0f}px apart (hip dots {hip_ref:.0f}px)")
        print(f"Auto fit WHR: set pull strength to {res['slider'] / 10:.1f}% "
              f"after {res['steps']} evaluation(s), final ratio = "
              f"{res['ratio']:.3f} (target {target:.3f})")
        if res["err"] > 0.02:
            print("Auto fit WHR: target not reached - try a higher Max pull, "
                  "more iterations, or a lower profile exponent.")

        self._fit_note = (f"fit check: moved waist pixels {res['waist']:.0f}px / "
                          f"hip dots {hip_ref:.0f}px = {res['ratio']:.3f} "
                          f"(method: {method.split('(')[0].strip()})")
        self.refresh_ratio()

    # ---------- Auto Dataset ----------
    def open_auto_dataset(self):
        if self.img is None:
            QMessageBox.information(self, "Auto Dataset", "Load an image first.")
            return
        dlg = AutoDatasetDialog(self,
                                getattr(self, "_image_stem", "") or "image",
                                getattr(self, "_image_dir", "") or "")
        dlg.exec_()

    def generate_whr_dataset(self, jobs, prompt_text, out_dir, prefix, progress=None):
        """Auto-fit the loaded image to each (target_ratio, trigger_word) in
        `jobs`, using the main window's current settings, and save for each:
            <out_dir>/<prefix>-<trigger>.png   the fitted image
            <out_dir>/<prefix>-<trigger>.txt   trigger word + line feed + prompt_text
        e.g. input 0.png + 0.txt -> 0-whr20.png, 0-whr20.txt, 0-whr30.png, ...

        progress(job_index, n_jobs, message, fraction) is called as work
        proceeds; return True from it to cancel.

        Returns (saved, skipped, cancelled):
          saved   - list of (trigger, target, achieved_ratio, image_path, text_path)
          skipped - list of (trigger, reason)
        """
        tol = self.auto_tol_spin.value()
        strength_max = self.strength_max.value()
        method = self.center_method_combo.currentText()

        base = self._whr_baseline(tol, method)
        if isinstance(base, str):
            raise RuntimeError(base)
        ratio_0 = base["ratio"]

        saved, skipped = [], []
        n = len(jobs)
        cancelled = False

        def tell(i, msg, frac=0.0):
            return bool(progress(i, n, msg, frac)) if progress is not None else False

        for i, (target, trigger) in enumerate(jobs):
            label = f"WHR {target:.2f} ({trigger})"
            if tell(i, f"{label}: starting..."):
                cancelled = True
                break

            if target > ratio_0 + 0.01:
                skipped.append((trigger,
                                f"the image's own ratio is {ratio_0:.2f}, already "
                                f"below {target:.2f} (the waist can only be narrowed)"))
                continue

            if target >= ratio_0:
                rendered = self._render_with_strength(0.0, strength_max)
                achieved = ratio_0
            else:
                def on_begin(step, max_steps, i=i, label=label):
                    return tell(i, f"{label}: fitting, step {step} of {max_steps}...",
                                (step - 1) / max_steps)
                res = self._fit_whr_core(target, tol, method, base,
                                         strength_max, on_begin=on_begin)
                if res is not None and res["cancelled"]:
                    cancelled = True
                    break
                if res is None:
                    skipped.append((trigger, "the waist could not be measured"))
                    continue
                if res["err"] > 0.02:
                    skipped.append((trigger,
                                    f"target not reached (best was {res['ratio']:.2f}); "
                                    f"try a higher Max pull or more iterations"))
                    continue
                rendered = res["rendered"]
                achieved = res["ratio"]

            tell(i, f"{label}: saving...", 0.95)
            stem = dataset_stem(prefix, trigger)
            img_path = os.path.join(out_dir, stem + ".png")
            txt_path = os.path.join(out_dir, stem + ".txt")
            ok, buf = cv2.imencode(".png", rendered)
            if not ok:
                skipped.append((trigger, "could not encode the image"))
                continue
            buf.tofile(img_path)            # tofile() also handles non-ASCII paths
            with open(txt_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(trigger + "\n" + prompt_text)
            saved.append((trigger, target, achieved, img_path, txt_path))

        return saved, skipped, cancelled

    def _warp_maps(self, X, Y, w, h, strength, profile):
        """The warp as a backward map: for destination coordinates (X, Y)
        (arrays of any shape) return the source coordinates (src_x, src_y)
        that end up there, or None if the box is degenerate. _warp_once
        renders with it, and _track_points inverts it, so the two always
        agree exactly."""

        if self.canvas.curve_mode:
            return self._curve_maps(X, Y, w, h, strength, profile)

        TLx = self.canvas.corner_TL[0] * w; TLy = self.canvas.corner_TL[1] * h
        TRx = self.canvas.corner_TR[0] * w; TRy = self.canvas.corner_TR[1] * h
        BRx = self.canvas.corner_BR[0] * w; BRy = self.canvas.corner_BR[1] * h
        BLx = self.canvas.corner_BL[0] * w; BLy = self.canvas.corner_BL[1] * h

        cx = self.canvas.center_u * w
        cy = self.canvas.center_v * h


        ex = TRx - TLx; ey = TRy - TLy
        fx = BLx - TLx; fy = BLy - TLy
        gx = BRx - TRx - BLx + TLx
        gy = BRy - TRy - BLy + TLy

        dx = X - TLx
        dy = Y - TLy

        det = ex * fy - ey * fx
        if abs(det) < 1e-9:
            return None
        inv = 1.0 / det

        u = (dx * fy - dy * fx) * inv
        v = (-dx * ey + dy * ex) * inv

        for _ in range(3):
            Fx = u * (ex + v * gx) + v * fx - dx
            Fy = u * (ey + v * gy) + v * fy - dy
            J00 = ex + v * gx
            J01 = u * gx + fx
            J10 = ey + v * gy
            J11 = u * gy + fy
            Jdet = J00 * J11 - J01 * J10
            if np.abs(Jdet).max() < 1e-12:
                break
            du = ( Fx * J11 - Fy * J01) / Jdet
            dv = (-Fx * J10 + Fy * J00) / Jdet
            u = u - du
            v = v - dv

        inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)

        u_c = np.clip(u, 0.0, 1.0)
        v_c = np.clip(v, 0.0, 1.0)

        dx_cx = cx - TLx
        dy_cx = cy - TLy
        u_cx = (dx_cx * fy - dy_cx * fx) * inv
        v_cx = (-dx_cx * ey + dy_cx * ex) * inv
        for _ in range(3):
            Fx = u_cx * (ex + v_cx * gx) + v_cx * fx - dx_cx
            Fy = u_cx * (ey + v_cx * gy) + v_cx * fy - dy_cx
            J00 = ex + v_cx * gx
            J01 = u_cx * gx + fx
            J10 = ey + v_cx * gy
            J11 = u_cx * gy + fy
            Jdet = J00 * J11 - J01 * J10
            if abs(Jdet) < 1e-12:
                break
            du = ( Fx * J11 - Fy * J01) / Jdet
            dv = (-Fx * J10 + Fy * J00) / Jdet
            u_cx = u_cx - du
            v_cx = v_cx - dv

        tdx = TRx - TLx; tdy = TRy - TLy
        tl_len = max((tdx * tdx + tdy * tdy) ** 0.5, 1e-6)
        tux, tuy = tdx / tl_len, tdy / tl_len
        ldx = BLx - TLx; ldy = BLy - TLy
        ll_len = max((ldx * ldx + ldy * ldy) ** 0.5, 1e-6)
        lux, luy = ldx / ll_len, ldy / ll_len

        ntx, nty = -tuy, tux
        if ntx * (BLx - TLx) + nty * (BLy - TLy) < 0:
            ntx, nty = tuy, -tux

        nlx, nly = -luy, lux
        if nlx * (TRx - TLx) + nly * (TRy - TLy) < 0:
            nlx, nly = luy, -lux

        falloff_mode = self.falloff_combo.currentText()

        def radial_curve(rn):
            rn = np.clip(rn, 0.0, 1.0)
            if falloff_mode == "Cosine (smooth)":
                return 0.5 * (1.0 + np.cos(np.pi * rn))
            elif falloff_mode == "Linear":
                return 1.0 - rn
            else:
                sigma = 0.4
                f = np.exp(-0.5 * (rn / sigma) ** 2)
                f = (f - np.exp(-0.5 / sigma ** 2)) / (1.0 - np.exp(-0.5 / sigma ** 2))
                return np.clip(f, 0.0, 1.0)

        v_dist_top = np.maximum(v_cx, 1e-3)
        v_dist_bot = np.maximum(1.0 - v_cx, 1e-3)
        v_dist = np.where(v_c <= v_cx,
                          (v_cx - v_c) / v_dist_top,
                          (v_c - v_cx) / v_dist_bot)
        vert_env = profile(0.5 * (1.0 + np.cos(np.pi * np.clip(v_dist, 0.0, 1.0))))

        u_dist_left = np.maximum(u_cx, 1e-3)
        u_dist_right = np.maximum(1.0 - u_cx, 1e-3)
        u_dist = np.where(u_c <= u_cx,
                          (u_cx - u_c) / u_dist_left,
                          (u_c - u_cx) / u_dist_right)
        horiz_env = profile(0.5 * (1.0 + np.cos(np.pi * np.clip(u_dist, 0.0, 1.0))))

        rad_h = radial_curve(u_dist)
        rad_v = radial_curve(v_dist)

        mode = self.pull_mode_combo.currentText()

        strength = PULL_CAP * float(np.tanh(strength / PULL_CAP))

        if mode.startswith("Horizontal"):
            pull_h = strength * vert_env * rad_h
            pull_v = np.zeros_like(pull_h)
        elif mode.startswith("Vertical"):
            pull_v = strength * horiz_env * rad_v
            pull_h = np.zeros_like(pull_v)
        else:
            pull_h = strength * vert_env * rad_h
            pull_v = strength * horiz_env * rad_v

        pull_h = np.where(inside, pull_h, 0.0)
        pull_v = np.where(inside, pull_v, 0.0)
        pull_h = np.clip(pull_h, 0.0, 0.99)
        pull_v = np.clip(pull_v, 0.0, 0.99)

        zones = self.canvas.protect_active_points()
        if zones:
            pr_px = self.canvas.protect_radius_px()
            if pr_px > 1e-3:
                protect_mask = np.zeros_like(pull_h)
                for zu, zv in zones:
                    ddx = X - zu * w
                    ddy = Y - zv * h
                    d_prot = np.sqrt(ddx * ddx + ddy * ddy)
                    m = np.clip(d_prot / pr_px, 0.0, 1.0)
                    zone_mask = 1.0 - curve_smoothstep(m)
                    zone_mask = np.clip(zone_mask * 10.0, 0.0, 1.0)
                    protect_mask = np.maximum(protect_mask, zone_mask)
                atten = 1.0 - protect_mask
                pull_h = pull_h * atten
                pull_v = pull_v * atten

        dist_h = (X - cx) * nlx + (Y - cy) * nly
        dist_v = (X - cx) * ntx + (Y - cy) * nty

        disp_h = dist_h * pull_h
        disp_v = dist_v * pull_v

        src_x = X + disp_h * nlx + disp_v * ntx
        src_y = Y + disp_h * nly + disp_v * nty

        src_x = np.where(inside, src_x, X)
        src_y = np.where(inside, src_y, Y)

        return src_x, src_y

    def _edge_clean(self, img, strength):
        """Reduce smudged waist edges after a strong pull.
        Mild unsharp mask; amount scales with pull strength."""
        if img is None or strength < 0.35:
            return img
        # Cap so we do not over-sharpen mild pulls.
        amt = float(min(0.85, 0.25 + 0.55 * min(strength / 3.0, 1.0)))
        # Slightly wider blur = cleaner recovery of silhouette edges.
        blur = cv2.GaussianBlur(img, (0, 0), 1.25)
        out = cv2.addWeighted(img, 1.0 + amt, blur, -amt, 0)
        return out

    def _warp_once(self, src, strength, profile):
        h, w = src.shape[:2]
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32),
                           np.arange(h, dtype=np.float32))
        maps = self._warp_maps(X, Y, w, h, strength, profile)
        if maps is None:
            return src.copy()
        src_x, src_y = maps
        # For strong curve pulls, supersample the remap then downscale —
        # this keeps the compressed silhouette edge much cleaner.
        use_ss = self.canvas.curve_mode and strength >= 0.6
        if use_ss:
            scale = 2
            map_x = cv2.resize(src_x.astype(np.float32), (w * scale, h * scale),
                               interpolation=cv2.INTER_LINEAR)
            map_y = cv2.resize(src_y.astype(np.float32), (w * scale, h * scale),
                               interpolation=cv2.INTER_LINEAR)
            # Maps are in source-pixel coords of the original; scale them for
            # the upscaled sampling grid only affects destination density.
            hi = cv2.remap(
                src, map_x, map_y,
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )
            out = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
        else:
            out = cv2.remap(
                src,
                src_x.astype(np.float32),
                src_y.astype(np.float32),
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )
        return self._edge_clean(out, strength)

    def _pancake_maps(self, X, Y, w, h):
        """The pancake pass as a backward map (see _warp_maps). Returns None
        when the pancake is off or the box is degenerate."""
        if not (self.canvas.push_enabled and self.canvas.push2_enabled):
            return None

        TLx = self.canvas.corner_TL[0] * w; TLy = self.canvas.corner_TL[1] * h
        TRx = self.canvas.corner_TR[0] * w; TRy = self.canvas.corner_TR[1] * h
        BRx = self.canvas.corner_BR[0] * w; BRy = self.canvas.corner_BR[1] * h
        BLx = self.canvas.corner_BL[0] * w; BLy = self.canvas.corner_BL[1] * h


        ex = TRx - TLx; ey = TRy - TLy
        fx = BLx - TLx; fy = BLy - TLy
        gx = BRx - TRx - BLx + TLx
        gy = BRy - TRy - BLy + TLy

        det = ex * fy - ey * fx
        if abs(det) < 1e-9:
            return None
        inv = 1.0 / det

        dx = X - TLx
        dy = Y - TLy
        u = (dx * fy - dy * fx) * inv
        v = (-dx * ey + dy * ex) * inv
        for _ in range(3):
            Fx = u * (ex + v * gx) + v * fx - dx
            Fy = u * (ey + v * gy) + v * fy - dy
            J00 = ex + v * gx
            J01 = u * gx + fx
            J10 = ey + v * gy
            J11 = u * gy + fy
            Jdet = J00 * J11 - J01 * J10
            if np.abs(Jdet).max() < 1e-12:
                break
            du = ( Fx * J11 - Fy * J01) / Jdet
            dv = (-Fx * J10 + Fy * J00) / Jdet
            u = u - du
            v = v - dv
        inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        if self.canvas.curve_mode:
            inside = self._curve_inside_mask(X, Y)

        Yx = self.canvas.push_u  * w
        Yy = self.canvas.push_v  * h
        Bx = self.canvas.push2_u * w
        By = self.canvas.push2_v * h

        mx = 0.5 * (Yx + Bx)
        my = 0.5 * (Yy + By)

        vx = Bx - Yx
        vy = By - Yy
        L = max((vx * vx + vy * vy) ** 0.5, 1e-6)
        ux, uy = vx / L, vy / L
        nx, ny = -uy, ux

        ax = X - mx
        ay = Y - my
        along = ax * ux + ay * uy
        across = ax * nx + ay * ny

        half = L / 2.0
        in_square = (np.abs(along) + np.abs(across)) <= half
        yellow_side = in_square & (along < 0.0)

        d_from_slash = np.where(yellow_side, -along, 0.0)

        s_pan = float(self.canvas.pancake_strength)
        s_pan = min(max(s_pan, 0.0), 20.0)
        mag = s_pan * d_from_slash

        if not self.canvas.pancake_outside_guides:
            mag = np.where(inside, mag, 0.0)

        src_x = X - mag * ux
        src_y = Y - mag * uy

        return src_x, src_y

    def _pancake_pass(self, src):
        if not (self.canvas.push_enabled and self.canvas.push2_enabled):
            return src
        h, w = src.shape[:2]
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32),
                           np.arange(h, dtype=np.float32))
        maps = self._pancake_maps(X, Y, w, h)
        if maps is None:
            return src
        src_x, src_y = maps
        return cv2.remap(
            src,
            src_x.astype(np.float32),
            src_y.astype(np.float32),
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE
        )

    # ---------- following pixels through the warp ----------
    def _inverse_points(self, maps_fn, P):
        """For each point p in P ((N,2) px) find d with maps_fn(d) == p, i.e.
        where the source pixel p lands after one backward-mapped pass.
        Damped Newton with a finite-difference Jacobian. Returns (D, ok)."""
        P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
        D = P.copy()
        eps = 0.25

        def F(Dm):
            sx, sy = maps_fn(Dm[:, 0], Dm[:, 1])
            return np.stack([np.asarray(sx, np.float64) - P[:, 0],
                             np.asarray(sy, np.float64) - P[:, 1]], axis=1)

        Fd = F(D)
        for _ in range(60):
            err = float(np.abs(Fd).max())
            if err < 1e-3:
                break
            sxp, syp = maps_fn(D[:, 0] + eps, D[:, 1])
            sxm, sym = maps_fn(D[:, 0] - eps, D[:, 1])
            sxq, syq = maps_fn(D[:, 0], D[:, 1] + eps)
            sxn, syn = maps_fn(D[:, 0], D[:, 1] - eps)
            J00 = (sxp - sxm) / (2 * eps); J01 = (sxq - sxn) / (2 * eps)
            J10 = (syp - sym) / (2 * eps); J11 = (syq - syn) / (2 * eps)
            det = J00 * J11 - J01 * J10
            det = np.where(np.abs(det) < 1e-6, 1e-6, det)
            step = np.stack([(Fd[:, 0] * J11 - Fd[:, 1] * J01) / det,
                             (-Fd[:, 0] * J10 + Fd[:, 1] * J00) / det], axis=1)
            mag = np.hypot(step[:, 0], step[:, 1])
            step = step * np.minimum(1.0, 50.0 / np.maximum(mag, 1e-12))[:, None]
            t = 1.0
            improved = False
            for _bt in range(10):
                Dn = D - t * step
                Fn = F(Dn)
                if float(np.abs(Fn).max()) < err:
                    improved = True
                    break
                t *= 0.5
            if not improved:
                break
            D, Fd = Dn, Fn
        return D, float(np.abs(Fd).max()) < 0.05

    def _track_points(self, pts, strength, profile, n_iter, w, h):
        """Where do the source pixels `pts` ((N,2) px) end up after n_iter
        warp passes (and the pancake pass, if on)? Returns (moved, ok); ok is
        False if a pass could not be inverted (the caller then falls back to
        measuring a rendered image)."""
        P = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        ok_all = True

        def warp_fn(X, Y):
            m = self._warp_maps(X, Y, w, h, strength, profile)
            return (X, Y) if m is None else m

        if self.canvas.curve_mode:
            P = self._curve_track(P, strength, profile)       # exact, one pass
        else:
            for _ in range(n_iter):
                P, ok = self._inverse_points(warp_fn, P)
                ok_all = ok_all and ok

        if self.canvas.push_enabled and self.canvas.push2_enabled:
            def pan_fn(X, Y):
                m = self._pancake_maps(X, Y, w, h)
                return (X, Y) if m is None else m
            P, ok = self._inverse_points(pan_fn, P)
            ok_all = ok_all and ok
        return P, ok_all

    def update_result(self):
        if self.img is None:
            return
        self._fit_note = ""

        base_strength = self.strength_slider.value() / 1000.0
        strength = base_strength * self.strength_max.value()

        profile = self._make_profile()
        n_iter = self._n_iter()

        out = self.img
        for _ in range(n_iter):
            out = self._warp_once(out, strength, profile)

        out = self._pancake_pass(out)

        self.result = out
        if self.canvas.curve_mode:
            self._update_curve_moved(strength)
        self.canvas.set_image(out)
        self.refresh_ratio()


def main():
    print("Python:", sys.version.split()[0])
    try:
        from PyQt5.QtCore import QT_VERSION_STR, PYQT_VERSION_STR
        print("Qt:", QT_VERSION_STR, " PyQt5:", PYQT_VERSION_STR)
    except Exception as e:
        print("Qt version query failed:", e)

    app = QApplication(sys.argv)
    w = WarpEditor()
    avail = app.primaryScreen().availableGeometry()
    w.resize(min(1280, avail.width()), min(800, avail.height()))
    w.setWindowFlags(
        Qt.Window |
        Qt.WindowMaximizeButtonHint |
        Qt.WindowCloseButtonHint |
        Qt.WindowMinimizeButtonHint
    )
    w.showMaximized()   # Replace show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
