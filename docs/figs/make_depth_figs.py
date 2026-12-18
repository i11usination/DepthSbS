"""Figures for the DepthSbS guide (SVG). The side-by-side pairs are real stereo pairs, drawn with the same rule
as the app (a part nearer than the screen moves right in the left half and left in the right half), and can be
free-viewed parallel on screen or on paper. Depth numbers follow the app: one window layer 1 px, one element level
0.5 px, mouse lift 0.75 px, pointer 0.6 px, photo depth range 6 px, all times the mode's depth (x3 HEAVY, x0.4 FINE),
on a 960 px wide half drawn here 300 units wide.
Usage: python docs/figs/make_depth_figs.py"""
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
HW, HH, GAP = 300, 169, 12            # one half, as a 16:9 screen
PX = HW / 960.0                        # one screen pixel in figure units
EXAG = 2.0                             # paper is viewed smaller than a laptop screen: depth drawn twice as big


def scene(gain, sparse=False, clay=False):
    """List of (x, y, w, h, fill, depth_px, kind). depth_px is before the mode's gain."""
    L = []
    L.append((0, 0, HW, HH, "#5b7a99", 0, "rect"))                          # desktop
    L.append((0, HH - 10, HW, 10, "#222831", 0.5, "rect"))                  # taskbar
    L.append((150, 18, 135, 95, "#e9edf2", 1, "win"))                       # back window
    L.append((22, 28, 190, 125, "#ffffff", 2, "win"))                       # front window
    L.append((22, 28, 190, 12, "#d0d7df", 2.5, "rect"))                     # its title bar
    L.append((32, 48, 80, 36, "#eef3f8", 3.0, "box"))                       # paragraph box
    L.append((32, 90, 80, 30, "#eef3f8", 3.5, "box"))                       # second box, one level more
    L.append((40, 126, 40, 14, "#3b6fd8", 3.0 + 0.75, "button"))           # button under the mouse: lifted
    L.append((120, 48, 82, 72, None, 2.5, "photo"))                         # a photo with AI depth
    return L


def shift(depth_px, gain, eye):
    d = depth_px * gain * PX * EXAG
    return d / 2 if eye == "L" else -d / 2


def photo(x, y, w, h, base, gain, eye, sparse, clay):
    """A small landscape with AI depth over 6 px: sky farthest, then far hill, near hill, a tree nearest.
    SPARSE: the filled areas stay flat; only the outlines carry their depth."""
    out = []
    shapes = [("sky", 0.0), ("far", 0.35), ("near", 0.75), ("tree", 1.0)]
    cols = {"sky": "#bcd7ee", "far": "#7d9a6a", "near": "#4f7a3d", "tree": "#2f4a25"}

    def draw(kind, s, fill, stroke):
        st = ' fill="%s"' % fill + ('' if stroke is None else ' stroke="%s" stroke-width="1.4"' % stroke)
        if kind == "sky":
            return '<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f"%s/>' % (x - 5 + s, y, w + 10, h, st)
        if kind == "far":
            return '<path d="M%.2f %.2f Q %.2f %.2f %.2f %.2f L %.2f %.2f L %.2f %.2f Z"%s/>' % (
                x - 5 + s, y + h * 0.65, x + w * 0.45 + s, y + h * 0.2, x + w + 5 + s, y + h * 0.6,
                x + w + 5 + s, y + h + 5, x - 5 + s, y + h + 5, st)
        if kind == "near":
            return '<path d="M%.2f %.2f Q %.2f %.2f %.2f %.2f L %.2f %.2f L %.2f %.2f Z"%s/>' % (
                x - 5 + s, y + h * 0.88, x + w * 0.6 + s, y + h * 0.5, x + w + 5 + s, y + h * 0.9,
                x + w + 5 + s, y + h + 5, x - 5 + s, y + h + 5, st)
        cx = x + w * 0.28 + s
        return ('<rect x="%.2f" y="%.2f" width="3" height="16"%s/>' % (cx - 1.5, y + h * 0.6, st.replace(fill, "#5a3b22"))
                + '<circle cx="%.2f" cy="%.2f" r="9"%s/>' % (cx, y + h * 0.52, st))
    for kind, z in shapes:
        dz = base - 3.0 + z * 6.0
        if sparse:
            out.append(draw(kind, shift(base, gain, eye), cols[kind], None))
        else:
            out.append(draw(kind, shift(dz, gain, eye), cols[kind], None))
    if sparse:
        for kind, z in shapes[1:]:
            out.append(draw(kind, shift(base - 3.0 + z * 6.0, gain, eye), "none", "#111"))
    return out


def half(gain, eye, sparse=False, clay=False, cursor=True):
    out = []
    for (x, y, w, h, fill, dz, kind) in scene(gain):
        s = shift(dz, gain, eye)
        if kind == "photo":
            cid = "c%s%d" % (eye, len(out))
            out.append('<clipPath id="%s"><rect x="%.2f" y="%.2f" width="%.2f" height="%.2f"/></clipPath><g clip-path="url(#%s)">'
                       % (cid, x + shift(dz, gain, eye), y, w, h, cid))
            out += photo(x, y, w, h, dz, gain, eye, sparse, clay)
            out.append("</g>")
            continue
        if kind == "win" and clay:
            # AI everywhere: the window gets a soft bulge (centre nearer than its edges)
            for k in range(6):
                f = k / 6.0
                ss = shift(dz + 1.5 * math.sin(math.pi * (0.5 + f / 2)) * (1 - f), gain, eye)
                out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" fill-opacity="%.2f"/>' % (
                    x + w * f / 2 + ss, y + h * f / 2, w * (1 - f), h * (1 - f), fill, 1.0 if k == 0 else 0.25))
            continue
        out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"%s/>' % (
            x + s, y, w, h, fill, ' stroke="#9aa7b4" stroke-width="0.6"' if kind in ("win", "box") else ""))
        if kind == "box":                                            # text lines on the box
            for r in range(int((h - 6) // 5)):
                lw = w - 12 - (17 if r % 3 == 2 else 0)
                out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="1.6" fill="#55606b"/>' % (x + 5 + s, y + 5 + r * 5, lw))
    if cursor:                                                        # pointer just above the button
        s = shift(3.0 + 0.75 + 0.6, gain, eye)
        cx, cy = 66 + s, 131
        out.append('<path d="M%.2f %.2f l 0 11 l 3 -3 l 2.5 5 l 2 -1 l -2.5 -5 l 4 0 Z" fill="#fff" stroke="#000" stroke-width="0.7"/>' % (cx, cy))
    return out


def pair(name, gain, title, **kw):
    W = 2 * HW + GAP
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" font-family="Segoe UI, Arial">' % (W, HH + 18, W, HH + 18)]
    for i, eye in enumerate("LR"):
        x0 = i * (HW + GAP)
        svg.append('<svg x="%d" y="0" width="%d" height="%d" viewBox="0 0 %d %d" overflow="hidden">' % (x0, HW, HH, HW, HH))
        svg += half(gain, eye, **kw)
        svg.append("</svg>")
    svg.append('<text x="%d" y="%d" font-size="11" text-anchor="middle" fill="#444">%s</text>' % (W // 2, HH + 14, title))
    svg.append("</svg>")
    open(os.path.join(HERE, name), "w", encoding="utf-8").write("".join(svg))


def rds(name, n=60, cell=2.0, k=3):
    """Random-dot pair: each half alone is only dots; merged, a square floats in front."""
    rnd = random.Random(7)
    left = [[rnd.random() < 0.5 for _ in range(n)] for _ in range(n)]
    right = [row[:] for row in left]
    a, b = n // 4, 3 * n // 4
    for r in range(a, b):
        for c in range(a, b):
            right[r][c - k] = left[r][c]          # the square moved left in the right half: nearer
        for c in range(b - k, b):
            right[r][c] = rnd.random() < 0.5      # the strip it uncovered gets fresh dots
    S = n * cell
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (2 * S + 16, S, 2 * S + 16, S)]
    for i, g in enumerate((left, right)):
        x0 = i * (S + 16)
        svg.append('<rect x="%d" y="0" width="%d" height="%d" fill="#fff" stroke="#bbb"/>' % (x0, S, S))
        for r in range(n):
            for c in range(n):
                if g[r][c]:
                    svg.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#222"/>' % (x0 + c * cell, r * cell, cell, cell))
    svg.append("</svg>")
    open(os.path.join(HERE, name), "w", encoding="utf-8").write("".join(svg))


if __name__ == "__main__":
    pair("sbs_heavy.svg", 3.0, "HEAVY: depth x3")
    pair("sbs_fine.svg", 0.4, "FINE: depth x0.4")
    pair("sbs_sparse.svg", 1.5, "SPARSE: the photo keeps depth only at its edges", sparse=True)
    pair("sbs_clay.svg", 1.5, "AI EVERYWHERE: windows and text get rounded depth", clay=True)
    rds("rds.svg")
    print("ok")
