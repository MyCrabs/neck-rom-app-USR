"""Drawing with OpenCV + Pillow (OpenCV putText cannot draw Chinese characters).

Design rules (older adults): 1280x720 canvas, ONE main message per screen
(bottom centre, >= 52 px), angle numbers >= 64 px, secondary text >= 26 px,
the disclaimer always visible. Technical numbers (yaw / pitch / roll, shoulder
angles, fps, timings) only appear in debug mode (key D).

Layout of the live screens:
    top bar      step dots + movement name | Skip / Next / language buttons
    centre       the camera image (nothing drawn over the face)
    left/right   direction arrow on one side, round angle gauge on the other
    bottom       the main message panel, then the disclaimer bar

Speed: text is rendered ONCE per (string, size, colour) with Pillow into a
small cached sprite and then alpha-blended into the frame with numpy. This
replaces the full-frame BGR -> PIL -> BGR round trip of the old version
(3.9 ms -> about 0.5 ms per frame on an i7-14700). All colours are BGR.

Usage per frame:
    flip (mirror) -> draw_shoulders / draw_axes (mirror=True) -> fit_canvas
    -> ui.render_live(...)
Text is queued with ui.text() and drawn on top of everything by ui.flush().
"""
from __future__ import annotations

import math
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import feedback as FB
from .i18n import T
from .session import COMP_THRESHOLD_DEG, MOVEMENTS, T_HOLD

W, H = 1280, 720
TOP_H = 76            # top bar
DISC_H = 44           # disclaimer bar
MSG_BOTTOM = H - DISC_H - 14
MSG_MAX_W = 1010

# ---- colours (BGR) ---------------------------------------------------------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LIGHT = (215, 215, 215)
GREY = (150, 150, 150)
DARK = (70, 70, 70)
BG = (38, 32, 28)
CELL_BG = (58, 50, 45)
TRACK = (88, 80, 74)
GREEN = (90, 200, 80)
YELLOW = (0, 215, 255)
RED = (60, 60, 230)
ORANGE = (0, 150, 255)
BLUE = (255, 140, 30)
ARROW = (0, 230, 255)
BTN = (110, 75, 40)          # default button (blue-ish)
BTN_GO = (70, 150, 60)       # start / next (green)
BTN_DIM = (90, 90, 90)       # skip (grey)

FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/msjh.ttc",
    "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/mingliu.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
BOLD_FOR = {   # regular font -> its bold version (if installed)
    "C:/Windows/Fonts/msjh.ttc": "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc": "C:/Windows/Fonts/msyhbd.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc":
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
}
LATIN_FALLBACK = [
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

# Chinese punctuation that must not start a new line
_NO_LINE_START = set("，。！？、）」』：；…,.!?:;)")
_SPRITE_CACHE = 1200


def find_font(override: str | None = None) -> tuple[str | None, bool]:
    """Return (font_path, has_cjk)."""
    if override:
        if Path(override).exists():
            return override, True
        print(f"[ui] WARNING: font not found: {override}")
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p, True
    for p in LATIN_FALLBACK:
        if Path(p).exists():
            return p, False
    return None, False


def color_for(rom: float | None, ref: float) -> tuple[int, int, int]:
    st = FB.status(rom, ref)
    return {"ok": GREEN, "mid": YELLOW, "low": RED}.get(st, GREY)


# ---- drawing on the camera frame --------------------------------------------
def _mx(x: int, w: int, mirror: bool) -> int:
    return w - 1 - x if mirror else x


def draw_axes(frame: np.ndarray, R: np.ndarray, nose_px, mirror: bool = False) -> None:
    """Head axes at the nose (debug only): red = r (to subject's left), green =
    u (up), blue = f (out of the face). Landmark pixels are from the UN-mirrored
    camera image; pass mirror=True when drawing on the flipped image."""
    if R is None or nose_px is None:
        return
    w = frame.shape[1]
    nx, ny = _mx(nose_px[0], w, mirror), nose_px[1]
    L = 0.12 * w
    sx = -1 if mirror else 1
    for c, col in ((2, BLUE), (0, RED), (1, GREEN)):
        end = (int(nx + sx * L * R[0, c]), int(ny - L * R[1, c]))
        cv2.arrowedLine(frame, (nx, ny), end, col, 3, cv2.LINE_AA, tipLength=0.18)


def draw_shoulders(frame: np.ndarray, shoulders_px, warn: bool, mirror: bool = False) -> None:
    if not shoulders_px:
        return
    w = frame.shape[1]
    (lx, ly), (rx, ry) = shoulders_px
    a, b = (_mx(lx, w, mirror), ly), (_mx(rx, w, mirror), ry)
    col = RED if warn else GREEN
    cv2.line(frame, a, b, col, 8 if warn else 4, cv2.LINE_AA)
    for p in (a, b):
        cv2.circle(frame, p, 10 if warn else 7, col, -1, cv2.LINE_AA)


def fit_canvas(frame: np.ndarray) -> np.ndarray:
    """Resize (keeping aspect ratio) and letterbox into a W x H canvas."""
    h, w = frame.shape[:2]
    if (w, h) == (W, H):
        return frame
    s = min(W / w, H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((H, W, 3), np.uint8)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _arrow_head(img, tip, d, size, color):
    d = np.asarray(d, float)
    d /= np.linalg.norm(d) + 1e-9
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    base = tip - d * size
    pts = np.array([tip, base + n * size * 0.65, base - n * size * 0.65], np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def _scale(color, k: float):
    return tuple(int(min(255, c * k)) for c in color)


class UI:
    def __init__(self, t: T, font_path: str | None = None, mirror: bool = True):
        self.t = t
        self.mirror = mirror
        self.font_path, self.cjk = find_font(font_path)
        if not self.cjk:
            print("[ui] WARNING: no Chinese (CJK) font found, Chinese text will not render.\n"
                  "     Use --font <path-to-ttc/ttf> or run with --lang en")
        bold = BOLD_FOR.get(self.font_path or "")
        self.bold_path = bold if bold and Path(bold).exists() else self.font_path
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
        self._queue: list[tuple] = []
        self._sprites: OrderedDict = OrderedDict()
        self._wraps: dict = {}
        # clickable buttons of the last rendered screen: (id, x0, y0, x1, y1), canvas coords
        self.buttons: list[tuple[str, int, int, int, int]] = []
        # speaker button: None = no sound output (hidden), True / False = on / muted
        self.sound_on: bool | None = None

    # ---- text primitives ---------------------------------------------------
    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        f = self._fonts.get(key)
        if f is None:
            path = self.bold_path if bold else self.font_path
            if path:
                f = ImageFont.truetype(path, size)
            else:
                try:
                    f = ImageFont.load_default(size=size)
                except TypeError:  # very old Pillow
                    f = ImageFont.load_default()
            self._fonts[key] = f
        return f

    def text_w(self, s: str, size: int, bold: bool = False) -> float:
        return self.font(size, bold).getlength(s)

    def text(self, xy, s: str, size: int, color=WHITE, anchor: str = "la", stroke: int = 0,
             bold: bool = False):
        """Queue a text item (drawn on top of everything by flush)."""
        if s:
            self._queue.append((int(xy[0]), int(xy[1]), s, size, tuple(color), anchor, stroke, bold))

    def _sprite(self, s, size, color, anchor, stroke, bold):
        key = (s, size, color, anchor, stroke, bold)
        sp = self._sprites.get(key)
        if sp is not None:
            self._sprites.move_to_end(key)
            return sp
        f = self.font(size, bold)
        try:
            l, t, r, b = f.getbbox(s, anchor=anchor, stroke_width=stroke)
            use_anchor = anchor
        except (ValueError, TypeError):      # bitmap fallback font: no anchors
            l, t, r, b = f.getbbox(s)
            use_anchor = None
            wl, hl = r - l, b - t
            dx = {"l": 0, "m": -wl / 2, "r": -wl}[anchor[0]]
            dy = {"a": 0, "t": 0, "m": -hl / 2, "s": -hl, "b": -hl, "d": -hl}[anchor[1]]
            l, t, r, b = int(dx), int(dy), int(dx + wl), int(dy + hl)
        w, h = max(1, r - l), max(1, b - t)

        def mask(sw):
            im = Image.new("L", (w, h), 0)
            kw = dict(font=f, fill=255)
            if sw:
                kw.update(stroke_width=sw, stroke_fill=255)
            if use_anchor:
                ImageDraw.Draw(im).text((-l, -t), s, anchor=use_anchor, **kw)
            else:
                ImageDraw.Draw(im).text((0, 0), s, **kw)
            return np.asarray(im, np.float32) / 255.0

        a_fill = mask(0)
        a_all = mask(stroke) if stroke else a_fill     # stroke drawn in black
        pm = a_fill[..., None] * np.array(color, np.float32)
        sp = (pm, (1.0 - a_all)[..., None], l, t)
        self._sprites[key] = sp
        if len(self._sprites) > _SPRITE_CACHE:
            self._sprites.popitem(last=False)
        return sp

    def flush(self, img: np.ndarray) -> np.ndarray:
        """Blend all queued text sprites into img (in place)."""
        hh, ww = img.shape[:2]
        for x, y, s, size, color, anchor, stroke, bold in self._queue:
            pm, inv, l, t = self._sprite(s, size, color, anchor, stroke, bold)
            x0, y0 = x + l, y + t
            x1, y1 = x0 + pm.shape[1], y0 + pm.shape[0]
            cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(ww, x1), min(hh, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
            roi = img[cy0:cy1, cx0:cx1]
            roi[:] = (roi * inv[sl] + pm[sl]).astype(np.uint8)
        self._queue.clear()
        return img

    def wrap(self, s: str, size: int, max_w: float, bold: bool = False) -> list[str]:
        key = (s, size, int(max_w), bold)
        hit = self._wraps.get(key)
        if hit is not None:
            return hit
        f = self.font(size, bold)
        lines, cur = [], ""
        for ch in s:
            trial = cur + ch
            if cur and ch not in _NO_LINE_START and f.getlength(trial) > max_w:
                cut = cur.rfind(" ")
                if ch != " " and cut > 0 and ord(ch) < 0x2E80:   # latin: break at space
                    lines.append(cur[:cut])
                    cur = cur[cut + 1:] + ch
                else:
                    lines.append(cur.rstrip())
                    cur = ch.lstrip()
            else:
                cur = trial
        if cur:
            lines.append(cur)
        if len(self._wraps) > 2000:
            self._wraps.clear()
        self._wraps[key] = lines
        return lines

    def fit_size(self, s: str, size: int, max_w: float, min_size: int = 36,
                 bold: bool = False) -> int:
        """Largest font size <= size so that s fits in max_w (for long English titles)."""
        while size > min_size and self.text_w(s, size, bold) > max_w:
            size -= 2
        return size

    # ---- shapes --------------------------------------------------------------
    @staticmethod
    def _rounded_fill(img, x0, y0, x1, y1, r, color):
        """Filled rounded rectangle (inclusive pixel corners), anti-aliased corners."""
        r = max(1, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)

    def panel(self, img, x0, y0, x1, y1, color=BLACK, alpha=0.55, radius: int = 0):
        """Tinted rectangle (optionally with rounded corners). Only uint8 OpenCV
        operations: a 1000 x 160 rounded panel costs about 0.3 ms."""
        hh, ww = img.shape[:2]
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        if radius and (x0 < 0 or y0 < 0 or x1 > ww or y1 > hh):
            radius = 0
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(ww, x1), min(hh, y1)
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        if not radius:
            if alpha >= 1.0:
                roi[:] = color
                return
            overlay = np.empty_like(roi)
            overlay[:] = color
            cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)
            return
        if alpha >= 1.0:
            self._rounded_fill(roi, 0, 0, x1 - x0 - 1, y1 - y0 - 1, radius, color)
            return
        overlay = roi.copy()          # outside the shape overlay == roi -> unchanged
        self._rounded_fill(overlay, 0, 0, x1 - x0 - 1, y1 - y0 - 1, radius, color)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)

    @staticmethod
    def outline(img, x0, y0, x1, y1, color, thick: int = 2, radius: int = 0):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        r = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
        if not r:
            cv2.rectangle(img, (x0, y0), (x1, y1), color, thick, cv2.LINE_AA)
            return
        for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                     ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            cv2.line(img, a, b, color, thick, cv2.LINE_AA)
        for c, ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270),
                       ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
            cv2.ellipse(img, c, (r, r), ang, 0, 90, color, thick, cv2.LINE_AA)

    @staticmethod
    def disc(img, cx, cy, r, color=BLACK, alpha=0.6):
        x0, y0 = max(0, cx - r - 1), max(0, cy - r - 1)
        x1, y1 = min(img.shape[1], cx + r + 2), min(img.shape[0], cy + r + 2)
        roi = img[y0:y1, x0:x1]
        overlay = roi.copy()
        cv2.circle(overlay, (cx - x0, cy - y0), r, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)

    # ---- buttons -------------------------------------------------------------
    def button(self, img, bid: str, x0, y0, x1, y1, label: str, size: int = 30, color=BTN,
               bold: bool = False):
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        self.panel(img, x0, y0, x1, y1, color, 0.92, radius=12)
        self.outline(img, x0, y0, x1, y1, _scale(color, 1.7), 2, radius=12)
        self.text(((x0 + x1) // 2, (y0 + y1) // 2), label, size, WHITE, "mm", bold=bold)
        self.buttons.append((bid, x0, y0, x1, y1))

    @staticmethod
    def _speaker_icon(img, cx: int, cy: int, on: bool):
        """Loudspeaker drawn with OpenCV (no font glyph needed): waves = sound on,
        a cross = muted."""
        cv2.rectangle(img, (cx - 16, cy - 7), (cx - 8, cy + 7), WHITE, -1, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([(cx - 9, cy - 7), (cx + 2, cy - 16), (cx + 2, cy + 16),
                                     (cx - 9, cy + 7)], np.int32)], WHITE, cv2.LINE_AA)
        if on:
            for r in (9, 16):
                cv2.ellipse(img, (cx + 3, cy), (r, r), 0, -48, 48, WHITE, 3, cv2.LINE_AA)
        else:
            cv2.line(img, (cx + 8, cy - 7), (cx + 20, cy + 7), WHITE, 3, cv2.LINE_AA)
            cv2.line(img, (cx + 8, cy + 7), (cx + 20, cy - 7), WHITE, 3, cv2.LINE_AA)

    def sound_spec(self):
        """Top-bar button spec for the speaker (None when there is no sound)."""
        if self.sound_on is None:
            return None
        return ("sound", "", BTN if self.sound_on else BTN_DIM, "on" if self.sound_on else "off")

    def buttons_right(self, img, specs, y0: int = 12, h: int = 52, right: int = W - 14,
                      gap: int = 10, size: int = 28, min_w: int = 96) -> int:
        """Lay out buttons right-to-left. specs = [(id, label, color[, icon]), ...] in
        visual left-to-right order (None entries are skipped). Returns the x of the
        leftmost button."""
        x1 = right
        for spec in reversed([s for s in specs if s is not None]):
            bid, label, color = spec[:3]
            icon = spec[3] if len(spec) > 3 else None
            if icon is not None:
                w = 64
                self.button(img, bid, x1 - w, y0, x1, y0 + h, "", size, color)
                self._speaker_icon(img, x1 - w // 2 - 2, y0 + h // 2, icon == "on")
            else:
                w = max(min_w, int(self.text_w(label, size)) + 40)
                self.button(img, bid, x1 - w, y0, x1, y0 + h, label, size, color)
            x1 -= w + gap
        return x1 + gap

    def hit(self, x: int, y: int) -> str | None:
        """Id of the button under canvas point (x, y), or None."""
        for bid, x0, y0, x1, y1 in reversed(self.buttons):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return bid
        return None

    # ---- shared widgets ------------------------------------------------------
    def _disclaimer(self, img):
        self.panel(img, 0, H - DISC_H, W, H, BLACK, 0.78)
        s = self.t("disclaimer")
        self.text((W // 2, H - DISC_H // 2), s, self.fit_size(s, 26, W - 40, 20), YELLOW, "mm")

    def _message(self, img, main: str, sub: str | None = None, color=WHITE, bg=BLACK,
                 alpha: float = 0.78, sub_color=LIGHT, border=None, progress: float | None = None,
                 size: int = 56) -> int:
        """THE main message of the screen: one rounded panel, bottom centre.
        Returns the top y of the panel."""
        pad, gap = 22, 6
        inner = MSG_MAX_W - 2 * pad
        size = self.fit_size(main, size, inner, min_size=52, bold=True)
        lines = self.wrap(main, size, inner, bold=True)
        sub_size = 32
        sub_lines = self.wrap(sub, sub_size, inner) if sub else []
        lh, slh = int(size * 1.22), int(sub_size * 1.3)
        h = 2 * pad + len(lines) * lh + (gap + len(sub_lines) * slh if sub_lines else 0)
        wmax = max([self.text_w(ln, size, True) for ln in lines] +
                   [self.text_w(ln, sub_size) for ln in sub_lines])
        bw = int(max(560, wmax + 2 * pad + 20))
        x0, y1 = (W - bw) // 2, MSG_BOTTOM
        y0 = y1 - h
        self.panel(img, x0, y0, x0 + bw, y1, bg, alpha, radius=18)
        if border is not None:
            self.outline(img, x0, y0, x0 + bw, y1, border, 3, radius=18)
        if progress is not None:
            p = min(1.0, max(0.0, progress))
            cv2.rectangle(img, (x0 + 18, y1 - 9), (x0 + bw - 18, y1 - 5), DARK, -1)
            cv2.rectangle(img, (x0 + 18, y1 - 9), (x0 + 18 + int((bw - 36) * p), y1 - 5), YELLOW, -1)
        y = y0 + pad
        for ln in lines:
            self.text((W // 2, y + lh // 2), ln, size, color, "mm", bold=True)
            y += lh
        if sub_lines:
            y += gap
            for ln in sub_lines:
                self.text((W // 2, y + slh // 2), ln, sub_size, sub_color, "mm")
                y += slh
        return y0

    def _gauge(self, img, side: str, text: str, color=WHITE, ring: float | None = None,
               ring_color=GREEN, caption: str | None = None, size: int = 80):
        """Round gauge at mid height: big number + optional progress ring."""
        cx = 160 if side == "left" else W - 160
        cy, r = 340, 108
        self.disc(img, cx, cy, r, BLACK, 0.62)
        if ring is not None:
            cv2.circle(img, (cx, cy), r - 12, TRACK, 9, cv2.LINE_AA)
            p = min(1.0, max(0.0, ring))
            if p > 0:
                cv2.ellipse(img, (cx, cy), (r - 12, r - 12), -90, 0, 360 * p, ring_color, 9,
                            cv2.LINE_AA)
        self.text((cx, cy - (8 if caption else 0)), text, size, color, "mm", bold=True)
        if caption:
            self.text((cx, cy + 50), caption, 28, LIGHT, "mm")

    def _step_dots(self, img, flow, x: int, y: int) -> int:
        """6 dots: measured = green, not measured = grey, current = white,
        to do = grey ring. Returns end x."""
        done = {r.key: FB.rom_of(r) is not None for r in flow.results}
        for i, mv in enumerate(MOVEMENTS):
            cx = x + i * 30
            if i < flow.idx:
                cv2.circle(img, (cx, y), 9, GREEN if done.get(mv.key) else GREY, -1, cv2.LINE_AA)
            elif i == flow.idx:
                cv2.circle(img, (cx, y), 11, WHITE, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, y), 9, GREY, 2, cv2.LINE_AA)
        return x + (len(MOVEMENTS) - 1) * 30 + 12

    def _chips(self, img, items, x: int = 24, y: int = TOP_H + 16):
        """Small status chips: [(label, ok), ...] -> green dot = detected."""
        for label, ok in items:
            w = int(self.text_w(label, 28)) + 64
            self.panel(img, x, y, x + w, y + 46, BLACK, 0.6, radius=23)
            cv2.circle(img, (x + 25, y + 23), 9, GREEN if ok else GREY, -1, cv2.LINE_AA)
            self.text((x + 44, y + 23), label, 28, WHITE if ok else GREY, "lm")
            x += w + 10

    def _direction(self, key: str) -> str:
        """Direction to show on the (possibly mirrored) screen."""
        user = {"flexion": "down", "extension": "up", "rot_left": "left", "rot_right": "right",
                "tilt_left": "ccw", "tilt_right": "cw"}[key]
        if not self.mirror:   # un-mirrored view: subject's left is on screen right
            user = {"left": "right", "right": "left", "ccw": "cw", "cw": "ccw"}.get(user, user)
        return user

    def _arrow_side(self, key: str) -> str:
        return "left" if self._direction(key) == "left" else "right"

    def _arrow(self, img, key: str, pulse: float = 1.0):
        d = self._direction(key)
        # horizontal arrows sit on the side they point to; others on the right
        x0, x1 = (52, 268) if d == "left" else (W - 268, W - 52)
        y0, y1 = 232, 448
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        self.panel(img, x0, y0, x1, y1, BLACK, 0.55, radius=22)
        col = _scale(ARROW, pulse)
        th = 16
        if d in ("left", "right"):
            s = -1 if d == "left" else 1
            a, b = (cx - s * 65, cy), (cx + s * 45, cy)
            cv2.line(img, a, b, col, th, cv2.LINE_AA)
            _arrow_head(img, (cx + s * 80, cy), (s, 0), 48, col)
        elif d in ("up", "down"):
            s = -1 if d == "up" else 1
            a, b = (cx, cy - s * 65), (cx, cy + s * 45)
            cv2.line(img, a, b, col, th, cv2.LINE_AA)
            _arrow_head(img, (cx, cy + s * 80), (0, s), 48, col)
        else:
            hc = (cx, cy + 15)
            cv2.circle(img, hc, 30, LIGHT, -1, cv2.LINE_AA)       # schematic head
            r = 66
            if d == "ccw":   # head top moves to screen-left
                cv2.ellipse(img, hc, (r, r), 0, 205, 295, col, 12, cv2.LINE_AA)
                th_ = math.radians(205)
                tang = (math.sin(th_), -math.cos(th_))
            else:
                cv2.ellipse(img, hc, (r, r), 0, 245, 335, col, 12, cv2.LINE_AA)
                th_ = math.radians(335)
                tang = (-math.sin(th_), math.cos(th_))
            tip = (hc[0] + r * math.cos(th_) + 22 * tang[0], hc[1] + r * math.sin(th_) + 22 * tang[1])
            _arrow_head(img, tip, tang, 42, col)

    def _debug(self, img, flow, sample, t, info: dict):
        """Small technical overlay (key D): fps, timings, raw angles."""
        tr = self.t
        f = lambda v, fmt: "-" if v is None else format(v, fmt)  # noqa: E731
        rows = [f"FPS {f(info.get('fps'), '.1f')}   cam {f(info.get('cam'), '.1f')}   "
                f"pose {f(info.get('pose_hz'), '.0f')} Hz",
                f"face {f(info.get('face_ms'), '.1f')}  pose {f(info.get('pose_ms'), '.1f')}  "
                f"ui {f(info.get('ui_ms'), '.1f')}  show {f(info.get('show_ms'), '.1f')} ms"]
        if sample is not None and sample.valid:
            hd = sample.head
            rows.append(f"yaw {hd['yaw']:+6.1f}  pitch {hd['pitch']:+6.1f}  roll {hd['roll']:+6.1f}")
        if sample is not None and sample.trunk:
            tk = sample.trunk
            rows.append(f"{tr('trunk')} yaw {tk['yaw']:+5.1f}  roll {tk['roll']:+5.1f}")
        ph = flow.phase
        row = f"{ph}  {flow.elapsed(t):4.1f} s"
        rec = flow.recorder
        if ph == "measure" and rec is not None:
            row += f"   {tr('dbg_peak')} {f(rec.peak, '.1f')}  {tr('dbg_hold')} {rec.hold_time(t):.1f} s"
        rows.append(row)
        x0, y0, lh = W - 560, TOP_H + 8, 27
        self.panel(img, x0, y0, W - 14, y0 + 12 + lh * len(rows), BLACK, 0.7, radius=10)
        for i, r_ in enumerate(rows):
            self.text((x0 + 14, y0 + 8 + i * lh), r_, 21, LIGHT)

    # ---- screens -------------------------------------------------------------
    def render_live(self, img: np.ndarray, flow, sample, t: float, measurement=None,
                    use_pose: bool = True, debug: dict | None = None) -> np.ndarray:
        """Home / calibration / prep / measure / return screens (on the camera image)."""
        tr = self.t
        ph, mv, rec = flow.phase, flow.movement, flow.recorder
        moving = ph in ("prep", "measure", "return") and mv is not None
        self.buttons = []

        # ---- top bar: where am I + controls
        self.panel(img, 0, 0, W, TOP_H, BLACK, 0.55)
        specs = []
        if moving:
            specs = [("skip", tr("btn_skip"), BTN_DIM), ("next", tr("btn_next"), BTN_GO)]
        elif ph == "calib_prep":
            specs = [("next", tr("btn_next"), BTN_GO)]
        specs += [self.sound_spec(), ("lang", tr("btn_lang"), BTN)]
        x_btn = self.buttons_right(img, specs)
        if moving:
            x = self._step_dots(img, flow, 34, TOP_H // 2)
            name = tr(mv.key + "_s")
            self.text((x + 22, TOP_H // 2), name, self.fit_size(name, 44, x_btn - x - 50, bold=True),
                      WHITE, "lm", bold=True)
        else:
            title = tr("app_title")
            self.text((30, TOP_H // 2), title, self.fit_size(title, 46, x_btn - 60, bold=True),
                      WHITE, "lm", bold=True)

        bad = sample is not None and not sample.valid and sample.reason
        # valid frame but worth a word (e.g. "move closer"); never blocks measuring
        hint = sample.hint if sample is not None and sample.valid else None
        if ph == "home":
            has_face = measurement is not None and measurement.face_found
            chips = [(tr("chip_face"), has_face)]
            if use_pose:
                chips.append((tr("chip_shoulders"), measurement is not None and measurement.trunk is not None))
            self._chips(img, chips)
            self.button(img, "start", W - 300, 238, W - 40, 342, tr("btn_start"), 56, BTN_GO, bold=True)
            self.button(img, "history", W - 300, 358, W - 40, 418, tr("btn_history"), 30)
            self._message(img, tr("home_hint"), tr("home_sub"))
        elif ph == "calib_prep":
            dur = flow.duration()
            rem = max(0.0, dur - flow.elapsed(t))
            self._gauge(img, "right", str(max(1, math.ceil(rem - 1e-6))), WHITE,
                        ring=rem / dur, ring_color=WHITE, size=96)
            sub = tr(flow.message) if flow.message else None
            self._message(img, tr("calib_prep"), sub, sub_color=YELLOW)
        elif ph == "calib":
            frac = min(1.0, flow.elapsed(t) / flow.duration())
            self._gauge(img, "right", "", ring=frac, ring_color=YELLOW)
            self._message(img, tr("calib"), progress=frac)
        elif ph == "prep" and mv:
            pulse = 0.65 + 0.35 * (0.5 + 0.5 * math.sin(2 * math.pi * 1.2 * t))
            self._arrow(img, mv.key, pulse)
            instr = tr("do_" + mv.key)
            if bad:
                self._message(img, tr(sample.reason), instr, color=YELLOW, sub_color=WHITE)
            elif flow.wrong_dir:
                self._message(img, tr("wrong_dir"), instr, bg=ORANGE, alpha=0.85, sub_color=WHITE)
            elif flow.message == "msg_again":
                self._message(img, instr, tr("msg_again"), sub_color=YELLOW, border=YELLOW)
            elif flow.reminder:
                self._message(img, instr, tr("remind"), sub_color=YELLOW, border=YELLOW)
            elif hint:
                self._message(img, instr, tr(hint), sub_color=YELLOW)
            else:
                self._message(img, instr, tr("prep_sub"))
        elif ph == "measure" and mv:
            self._arrow(img, mv.key)
            gauge_side = "right" if self._arrow_side(mv.key) == "left" else "left"
            v = rec.live_max if rec else None
            hold = rec.hold_time(t) if rec else 0.0
            # white while moving: a red number here would push people to force it
            self._gauge(img, gauge_side, "--" if v is None else f"{max(0.0, v):.0f}°", WHITE,
                        ring=hold / T_HOLD, ring_color=GREEN, caption=tr("max"))
            comp = rec is not None and rec.trunk_now is not None and rec.trunk_now > COMP_THRESHOLD_DEG
            if comp:
                self._message(img, tr("keep_shoulders"), bg=RED, alpha=0.88, size=64)
            elif rec is not None and rec.wrong_dir:
                self._message(img, tr("wrong_dir"), tr("do_" + mv.key), bg=ORANGE, alpha=0.85,
                              sub_color=WHITE)
            elif bad:
                self._message(img, tr(sample.reason), color=YELLOW)
            elif hold >= 0.35:
                self._message(img, tr("hold"), color=GREEN)
            elif hint:
                self._message(img, tr("measuring"), tr(hint), sub_color=YELLOW)
            else:
                self._message(img, tr("measuring"))
        elif ph == "return" and mv:
            last = flow.results[-1] if flow.results else None
            if last is not None and last.key == mv.key and last.no_motion:
                self._message(img, tr("no_motion"), tr("no_motion_sub"), color=YELLOW)
            else:
                v = last.rom if (last is not None and last.key == mv.key) else None
                gauge_side = "right" if self._arrow_side(mv.key) == "left" else "left"
                self._gauge(img, gauge_side, "--" if v is None else f"{v:.0f}°",
                            color_for(v, mv.ref), ring=1.0 if v is not None else None,
                            ring_color=color_for(v, mv.ref), caption=tr("max"))
                self._message(img, tr("return"), None if v is not None else tr("no_data"))

        if debug is not None:
            self._debug(img, flow, sample, t, debug)
        self._disclaimer(img)
        return self.flush(img)

    # ---- result screen -------------------------------------------------------
    def _tile(self, img, x0, y0, w, h, mv, r):
        tr = self.t
        self.panel(img, x0, y0, x0 + w, y0 + h, CELL_BG, 1.0, radius=14)
        self.text((x0 + 22, y0 + 32), tr(mv.key + "_s"), 34, WHITE, "lm", bold=True)
        self.text((x0 + w - 20, y0 + 32), tr("ref_short", v=f"{mv.ref:.0f}"), 26, GREY, "rm")
        rom = FB.rom_of(r)
        if rom is None:
            if r is not None and _get(r, "skipped"):
                msg = tr("skipped")
            elif r is not None and _get(r, "no_motion"):
                msg = tr("no_motion_s")
            else:
                msg = tr("no_data")
            self.text((x0 + 22, y0 + 96), msg, 36, GREY, "lm")
            return
        col = color_for(rom, mv.ref)
        rom_head = _get(r, "rom_head")
        comp = bool(_get(r, "compensation") and rom_head is not None
                    and _get(r, "rom_neck") is not None)
        dy = -8 if comp else 0          # make room for the compensation line
        self.text((x0 + 20, y0 + 94 + dy), f"{rom:.0f}°", 72, col, "lm", bold=True)
        # bar: track up to 130 % of the reference, light mark = reference
        bx0, bx1, by0, by1 = x0 + 172, x0 + w - 22, y0 + 74 + dy, y0 + 92 + dy
        vmax = mv.ref * 1.3
        px = lambda v: int(bx0 + (bx1 - bx0) * min(1.0, max(0.0, v / vmax)))  # noqa: E731
        self.panel(img, bx0, by0, bx1, by1, TRACK, 1.0, radius=9)
        if px(rom) - bx0 >= 6:
            self.panel(img, bx0, by0, px(rom), by1, col, 1.0, radius=9)
        xr = px(mv.ref)
        cv2.line(img, (xr, by0 - 7), (xr, by1 + 7), LIGHT, 3, cv2.LINE_AA)
        pct = 100.0 * rom / mv.ref
        st = FB.status(rom, mv.ref)
        stxt = f"{tr('status_' + st)}  {pct:.0f}%"
        self.text((bx0, by1 + 22), stxt, self.fit_size(stxt, 26, x0 + w - 12 - bx0, 20), col, "lm")
        if comp:
            xh = px(rom_head)           # orange mark = value before the trunk correction
            cv2.line(img, (xh, by0 - 5), (xh, by1 + 5), ORANGE, 4, cv2.LINE_AA)
            mt = _get(r, "max_trunk") or 0.0
            note = tr("comp_note", raw=f"{rom_head:.0f}", v=f"{mt:.0f}")
            self.text((x0 + 22, y0 + h - 18), note, self.fit_size(note, 26, w - 44, 18), ORANGE, "lm")

    def _notes_panel(self, img, x0, y0, x1, y1, notes):
        tr = self.t
        self.panel(img, x0, y0, x1, y1, CELL_BG, 1.0, radius=14)
        self.text((x0 + 24, y0 + 32), tr("fb_title"), 34, WHITE, "lm", bold=True)
        tw = x1 - x0 - 24 - 36 - 18
        top, avail = y0 + 66, y1 - (y0 + 66) - 14
        while True:      # largest font that fits; if even 24 px does not, drop a note
            texts = [(FB.render(n, tr), n.level) for n in notes]
            for size in (28, 27, 26, 25, 24):
                lh, pgap = int(size * 1.32), 10
                blocks = [self.wrap(s, size, tw) for s, _ in texts]
                fits = sum(len(b) * lh + pgap for b in blocks) - pgap <= avail
                if fits:
                    break
            if fits or len(notes) <= 1:
                break
            notes = FB.drop_least_important(notes)
        dot = {"good": GREEN, "warn": YELLOW, "info": BLUE}
        y = top
        for (s, level), lines in zip(texts, blocks):
            if y + lh > y1 - 8:
                break
            cv2.circle(img, (x0 + 34, y + lh // 2), 7, dot.get(level, LIGHT), -1, cv2.LINE_AA)
            for ln in lines:
                if y + lh > y1 - 8:
                    break
                self.text((x0 + 56, y + lh // 2), ln, size, LIGHT, "lm")
                y += lh
            y += pgap

    def render_result(self, results, saved: str | None = None, started_at=None,
                      debug: bool = False) -> np.ndarray:
        """3 x 2 tiles (left / right side by side) + a short comment panel.
        The screen is static: it is drawn once and reused until something changes."""
        tr = self.t
        key = (tuple((_get(r, "key"), FB.rom_of(r), _get(r, "compensation"), _get(r, "skipped"),
                      _get(r, "no_motion")) for r in results),
               tr.lang, saved, str(started_at), debug, self.sound_on)
        if getattr(self, "_result_key", None) == key:
            self.buttons = list(self._result_buttons)
            return self._result_img
        img = np.full((H, W, 3), BG, np.uint8)
        self.buttons = []
        title = tr("result_title")
        self.text((34, 44), title, 48, WHITE, "lm", bold=True)
        if started_at is not None:
            try:
                ds = datetime.fromisoformat(str(started_at)).strftime("%Y/%m/%d %H:%M")
            except ValueError:
                ds = str(started_at)
            self.text((34 + int(self.text_w(title, 48, True)) + 24, 48), ds, 26, GREY, "lm")
        self.buttons_right(img, [("history", tr("btn_history"), BTN),
                                 ("home", tr("btn_home"), BTN),
                                 ("again", tr("btn_again"), BTN_GO),
                                 self.sound_spec(),
                                 ("lang", tr("btn_lang"), BTN)], y0=16, h=56)

        by_key = {_get(r, "key"): r for r in results}
        gx0, gy0, tw, th, gap = 24, 96, 372, 160, 14
        for i, mv in enumerate(MOVEMENTS):        # rows: flex|ext, tilt L|R, rot L|R
            x0 = gx0 + (i % 2) * (tw + gap)
            y0 = gy0 + (i // 2) * (th + gap)
            self._tile(img, x0, y0, tw, th, mv, by_key.get(mv.key))
        px0 = gx0 + 2 * tw + gap + 16
        self._notes_panel(img, px0, gy0, W - 24, gy0 + 3 * th + 2 * gap, FB.notes(results))

        # legend
        ly = gy0 + 3 * th + 2 * gap + 34
        items = [(GREEN, tr("legend_ok")), (YELLOW, tr("legend_mid")), (RED, tr("legend_low")),
                 (None, tr("legend_ref"))]
        for fs in (26, 25, 24, 23, 22, 21, 20):
            total = sum(40 * (c is not None) + self.text_w(s, fs) + 30 for c, s in items) - 30
            if total <= W - 48:
                break
        x = 24
        for col, s in items:
            if col is not None:
                self.panel(img, x, ly - 11, x + 28, ly + 11, col, 1.0, radius=6)
                x += 40
            self.text((x, ly), s, fs, LIGHT, "lm")
            x += int(self.text_w(s, fs)) + 30
        if debug and saved:
            self.text((W - 24, ly), tr("saved", p=saved), 20, GREY, "rm")
        self._disclaimer(img)
        self.flush(img)
        self._result_key, self._result_img, self._result_buttons = key, img, list(self.buttons)
        return img

    # ---- history screen ------------------------------------------------------
    def render_history(self, sessions: list[dict]) -> np.ndarray:
        """2 x 3 grid of small line charts, one per movement."""
        tr = self.t
        img = np.full((H, W, 3), BG, np.uint8)
        self.buttons = []      # the whole history screen acts as a "back" button
        self.text((34, 44), tr("history_title"), 44, WHITE, "lm", bold=True)
        self.text((W - 30, 44), tr("history_keys"), 26, LIGHT, "rm")
        if not sessions:
            self.text((W // 2, H // 2), tr("history_empty"), 56, GREY, "mm")
            self._disclaimer(img)
            return self.flush(img)

        dates = []
        for s in sessions:
            try:
                dates.append(datetime.fromisoformat(s.get("started_at", "")).strftime("%m/%d"))
            except ValueError:
                dates.append("?")
        n = len(sessions)
        gx0, gy0, gx1, gy1 = 24, 88, W - 24, H - 56
        cw, ch = (gx1 - gx0) / 3, (gy1 - gy0) / 2
        for i, mv in enumerate(MOVEMENTS):
            cx0 = int(gx0 + (i % 3) * cw) + 6
            cy0 = int(gy0 + (i // 3) * ch) + 6
            cx1, cy1 = int(cx0 + cw) - 12, int(cy0 + ch) - 12
            self.panel(img, cx0, cy0, cx1, cy1, CELL_BG, 1.0, radius=12)
            self.text((cx0 + 14, cy0 + 24), tr(mv.key + "_s"), 30, WHITE, "lm", bold=True)
            vals = [FB.rom_of(next((r for r in s.get("results", []) if r.get("key") == mv.key), None))
                    for s in sessions]
            px0, px1 = cx0 + 52, cx1 - 18
            py0, py1 = cy0 + 60, cy1 - 34
            good = [v for v in vals if v is not None]
            vmax = max([100.0, mv.ref + 10] + [v + 10 for v in good])
            vmax = math.ceil(vmax / 20) * 20
            ypix = lambda v: int(py1 - (py1 - py0) * v / vmax)  # noqa: E731
            for tick in range(0, int(vmax) + 1, 20 if vmax <= 120 else 40):
                yy = ypix(tick)
                cv2.line(img, (px0, yy), (px1, yy), (75, 68, 62), 1)
                self.text((px0 - 8, yy), str(tick), 20, GREY, "rm")
            # reference: dashed line
            yr = ypix(mv.ref)
            for xx in range(px0, px1, 16):
                cv2.line(img, (xx, yr), (min(xx + 8, px1), yr), LIGHT, 2)
            xpix = lambda k: int(px0 + (k + 0.5) * (px1 - px0) / n)  # noqa: E731
            pts = [(xpix(k), ypix(v)) for k, v in enumerate(vals) if v is not None]
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts, np.int32)], False, WHITE, 3, cv2.LINE_AA)
            for k, v in enumerate(vals):
                if v is not None:
                    cv2.circle(img, (xpix(k), ypix(v)), 7, color_for(v, mv.ref), -1, cv2.LINE_AA)
            if good:
                last = next(v for v in reversed(vals) if v is not None)
                self.text((cx1 - 14, cy0 + 24), f"{last:.0f}°", 30, color_for(last, mv.ref), "rm",
                          bold=True)
            step = max(1, math.ceil(n / 6))
            for k in range(0, n, step):
                self.text((xpix(k), py1 + 16), dates[k], 20, GREY, "mm")
        self._disclaimer(img)
        return self.flush(img)


def _get(r, k):
    """Field access for both MovementResult objects and dicts loaded from JSON."""
    if r is None:
        return None
    if isinstance(r, dict):
        return r.get(k)
    return getattr(r, k, None)
