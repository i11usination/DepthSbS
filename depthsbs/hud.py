"""Depth HUD: a panel drawn with GDI into an RGBA image, shown in both eyes
just in front of the nearest layer. Shows the mode, the numbers, and a
top-down ladder of every depth layer."""
import ctypes
from ctypes import wintypes
from functools import lru_cache

import numpy as np

from .winapi import Dib, gdi32

gdi32.CreateFontW.restype = wintypes.HFONT
gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
gdi32.TextOutW.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int]
gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
gdi32.CreatePen.restype = wintypes.HPEN
gdi32.Rectangle.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
gdi32.MoveToEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
gdi32.LineTo.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]

W, H = 560, 330


def _rgb(r, g, b):
    return r | (g << 8) | (b << 16)


def render_flash(title, detail=""):
    """Big one-line flash for the setting that just changed, with an optional small second line."""
    fw, fh = 620, 120 if detail else 84
    dib = Dib(fw, fh)
    dib.fill(0)
    dc = dib.dc
    big = gdi32.CreateFontW(-52, 0, 0, 0, 700, 0, 0, 0, 0, 0, 0, 5, 0, "Segoe UI")
    small = gdi32.CreateFontW(-22, 0, 0, 0, 400, 0, 0, 0, 0, 0, 0, 5, 0, "Segoe UI")
    gdi32.SetBkMode(dc, 1)
    old = gdi32.SelectObject(dc, big)
    gdi32.SetTextColor(dc, _rgb(255, 255, 255))
    gdi32.TextOutW(dc, 18, 10, title, len(title))
    if detail:
        gdi32.SelectObject(dc, small)
        gdi32.SetTextColor(dc, _rgb(200, 200, 200))
        gdi32.TextOutW(dc, 20, 80, detail, len(detail))
    gdi32.SelectObject(dc, old)
    gdi32.DeleteObject(big)
    gdi32.DeleteObject(small)
    img = dib.array()
    dib.close()
    rgb = img[..., 2::-1]
    text = rgb.max(axis=2) > 0
    out = np.zeros((fh, fw, 4), np.uint8)
    out[..., :3] = 15
    out[..., 3] = 215
    out[text, :3] = rgb[text]
    out[text, 3] = 255
    return out


@lru_cache(maxsize=2)            # ~0.5 s on a busy processor: both are made at the start (main.setup)
def render_eyes(parallel):
    """A pair of eyes as a reminder of the view: turned in = cross, turned out = parallel."""
    ew, eh, gap, pad = 280, 170, 50, 8                 # one eye, the nose between, room for the outline
    fw, fh = 2 * ew + gap + 2 * pad, eh + 2 * pad
    out = np.zeros((fh, fw, 4), np.float32)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32) + 0.5

    def lay(color, cover):
        a = np.clip(cover, 0.0, 1.0)[..., None]
        out[..., :3] = out[..., :3] * (1.0 - a) + np.array(color, np.float32) * a
        out[..., 3:] = out[..., 3:] * (1.0 - a) + 255.0 * a

    rad = ((ew / 2.0) ** 2 + (eh / 2.0) ** 2) / eh      # an almond = where two circles overlap
    for side in (-1, 1):                                # left eye, right eye
        cx, cy = fw / 2.0 + side * (gap + ew) / 2.0, fh / 2.0
        edge = rad - np.maximum(np.hypot(xx - cx, yy - cy - (rad - eh / 2.0)),
                                np.hypot(xx - cx, yy - cy + (rad - eh / 2.0)))   # > 0 inside, in px
        inside = np.clip(edge + 0.5, 0.0, 1.0)
        ix = cx + side * (62.0 if parallel else -62.0)
        d = np.hypot(xx - ix, yy - cy)
        lay((15, 15, 15), edge + 7.0)                   # dark outline: seen on white pages too
        lay((245, 245, 245), inside)
        lay((35, 95, 190), np.minimum(inside, 56.5 - d))
        lay((10, 10, 10), np.minimum(inside, 27.5 - d))
        lay((255, 255, 255), np.minimum(inside, 10.5 - np.hypot(xx - ix + 18.0, yy - cy + 20.0)))
    return (out + 0.5).astype(np.uint8)


def render(lines, ladder, message=None):
    """lines: list of str. ladder: list of (name, disparity_px, (r,g,b)).
    Returns RGBA uint8 (H, W, 4)."""
    dib = Dib(W, H)
    dib.fill(0)
    dc = dib.dc
    font = gdi32.CreateFontW(-18, 0, 0, 0, 600, 0, 0, 0, 0, 0, 0, 5, 0, "Segoe UI")
    small = gdi32.CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 0, 0, 0, 5, 0, "Segoe UI")
    old = gdi32.SelectObject(dc, font)
    gdi32.SetBkMode(dc, 1)
    y = 10
    if message:
        gdi32.SetTextColor(dc, _rgb(255, 200, 80))
        gdi32.TextOutW(dc, 14, y, message, len(message))
        y += 28
    gdi32.SetTextColor(dc, _rgb(235, 235, 235))
    for ln in lines:
        gdi32.TextOutW(dc, 14, y, ln, len(ln))
        y += 24
    # ladder: horizontal axis = depth (far left, near right)
    gdi32.SelectObject(dc, small)
    if ladder:
        vals = [v for _, v, _ in ladder]
        lo, hi = min(vals + [0.0]), max(vals + [0.0])
        span = max(hi - lo, 1.0)
        x0, x1 = 30, W - 30
        ytop = y + 14
        pen = gdi32.CreatePen(0, 1, _rgb(120, 120, 120))
        op = gdi32.SelectObject(dc, pen)
        gdi32.MoveToEx(dc, x0, ytop + 6, None)
        gdi32.LineTo(dc, x1, ytop + 6)
        gdi32.SelectObject(dc, op)
        gdi32.DeleteObject(pen)
        gdi32.SetTextColor(dc, _rgb(150, 150, 150))
        gdi32.TextOutW(dc, x0, ytop - 14, "far", 3)
        gdi32.TextOutW(dc, x1 - 28, ytop - 14, "near", 4)
        row = 0
        for name, v, col in sorted(ladder, key=lambda e: e[1]):
            x = int(x0 + (v - lo) / span * (x1 - x0))
            br = gdi32.CreateSolidBrush(_rgb(*col))
            ob = gdi32.SelectObject(dc, br)
            gdi32.Rectangle(dc, x - 3, ytop, x + 4, ytop + 13)
            gdi32.SelectObject(dc, ob)
            gdi32.DeleteObject(br)
            gdi32.SetTextColor(dc, _rgb(*col))
            label = "%s %.1f" % (name, v)
            gdi32.TextOutW(dc, max(2, min(W - 110, x - 20)), ytop + 18 + 16 * (row % 4), label, len(label))
            row += 1
    gdi32.SelectObject(dc, old)
    gdi32.DeleteObject(font)
    gdi32.DeleteObject(small)
    img = dib.array()
    dib.close()
    rgb = img[..., 2::-1]                      # BGRA -> RGB
    text = rgb.max(axis=2) > 0
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = 18
    out[..., 3] = 200
    out[text, :3] = rgb[text]
    out[text, 3] = 255
    return out
