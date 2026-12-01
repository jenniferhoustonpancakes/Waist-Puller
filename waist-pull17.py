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
        if ev.button() != Qt.LeftButton or self.img is None:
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
            return
        p = self.widget_to_img_norm(ev.pos())
        if p is None:
            return
        u, v = p

        if self.drag_target == 'center':
            self.center_u = u
            self.center_v = v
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
        self.drag_target = None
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

        if self.guides_visible:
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

        if self.guides_visible:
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

        if self.center_visible:
            p.setPen(QPen(self.CENTER_COLOR, 3))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(cw, self.CENTER_R, self.CENTER_R)
            r = self.CENTER_R
            p.drawLine(cw.x() - r, cw.y() - r, cw.x() + r, cw.y() + r)
            p.drawLine(cw.x() - r, cw.y() + r, cw.x() + r, cw.y() - r)

        _, _, ratio = self.ratio_values()
        txt = f"waist/hip = {ratio:.3f}"
        p.setFont(QFont("Monospace", 12, QFont.Bold))
        metrics = p.fontMetrics()
        tw = metrics.horizontalAdvance(txt)
        th = metrics.height()
        bx = self.disp_x + self.disp_w - tw - 20
        by = self.disp_y + 12
        p.fillRect(bx - 6, by, tw + 12, th + 4, QColor(0, 0, 0, 160))
        p.setPen(QColor(255, 255, 255))
        p.drawText(bx, by + th - 2, txt)

        # Manual Center-X: a second, red estimate from the red line. It stays
        # while the Manual method is selected, and follows the dots live.
        if self.manual_method_active():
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

        self._base_title = "Waist Pull Editor (diagonal pulls)"
        self.setWindowTitle(self._base_title)
        
        self.img = None
        self.result = None
        self.preview_windows = []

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

        self.pancake_check = QCheckBox("Enable pancake zone (yellow + brown dots)")
        self.pancake_check.setChecked(False)
        self.pancake_check.toggled.connect(self._on_pancake_toggled)

        self.pancake_outside_check = QCheckBox("Pancake zone edits outside guides")
        self.pancake_outside_check.setChecked(False)
        self.pancake_outside_check.toggled.connect(self._on_pancake_outside_toggled)

        self.pancake_visible_check = QCheckBox("Show pancake zone")
        self.pancake_visible_check.setChecked(True)
        self.pancake_visible_check.toggled.connect(self._on_pancake_visible_toggled)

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

        self.btn_load    = QPushButton("Load image...")
        self.btn_update  = QPushButton("Update")
        self.btn_autofit = QPushButton("Auto fit WHR")
        self.btn_preview = QPushButton("Preview")
        self.btn_revert  = QPushButton("Revert")
        self.btn_save    = QPushButton("Save result...")
        self.btn_dataset = QPushButton("Auto Dataset...")
        self.btn_load.clicked.connect(self.load_image)
        self.btn_update.clicked.connect(self.update_result)
        self.btn_autofit.clicked.connect(self._on_auto_fit_whr)
        self.btn_preview.clicked.connect(self.open_preview_window)
        self.btn_revert.clicked.connect(self.revert)
        self.btn_save.clicked.connect(self.save_result)
        self.btn_dataset.clicked.connect(self.open_auto_dataset)

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.addWidget(self.btn_load)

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
        rlay.addWidget(QLabel("Pancake strength (yellow -> slash)"))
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
        self.canvas.pancake_strength = value / 100.0
        self.canvas.update()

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

    def refresh_ratio(self):
        waist_px, hip_px, ratio = self.canvas.ratio_values()
        v_box = self.canvas.center_v_in_box(
            self.canvas.img_w, self.canvas.img_h)
        # Flip so the displayed value is 0 at the hips and 1 at the underarms.
        v_center = 1.0 - v_box
        text = (
            f"waist/hip = {ratio:.3f}\n"
            f"(waist: {waist_px:.0f} px, hip: {hip_px:.0f} px)\n"
            f"Center-X vertical height = {v_center:.2f}"
        )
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
        n_iter = self.iter_spin.value()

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
            self.iter_spin.value(), w, h)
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
        if moved is not None:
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

    def _warp_once(self, src, strength, profile):
        h, w = src.shape[:2]
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32),
                           np.arange(h, dtype=np.float32))
        maps = self._warp_maps(X, Y, w, h, strength, profile)
        if maps is None:
            return src.copy()
        src_x, src_y = maps
        return cv2.remap(
            src,
            src_x.astype(np.float32),
            src_y.astype(np.float32),
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE
        )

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
        n_iter = self.iter_spin.value()

        out = self.img
        for _ in range(n_iter):
            out = self._warp_once(out, strength, profile)

        out = self._pancake_pass(out)

        self.result = out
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
