"""Page reader: depth for windows that report nothing inside a big area (PDF readers).
No window, no screen: a drawn page and a stand-in window list.
1. page_read.read finds the heading, paragraphs, grey box (text inside one step higher) and picture;
2. a photo-like area, a blank area and a smooth gradient give nothing;
3. LayoutBuilder: a big empty element gets those parts as layers above it; nothing when the setting
   is off, when the element already has parts inside it, or when it is small."""
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import layout, page_read  # noqa: E402
from depthsbs.config import Settings  # noqa: E402

FAILS = []
W, H = 1920, 1080


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


rng = np.random.default_rng(3)


def words(img, x, y, width, h, ink=(30, 30, 30)):
    """One line of letter-like strokes (half px): letters 4 px apart, words split by 5 px."""
    cx = x
    while cx < x + width - 30:
        n = int(rng.integers(3, 9))
        for _ in range(n):
            img[y:y + h, cx:cx + 2] = ink
            img[y + h // 2:y + h // 2 + 1, cx:cx + 3] = ink
            cx += 4
        cx += 5


def page():
    img = np.full((H // 2, W // 2, 3), 255, np.uint8)
    for k in range(3):                                   # heading: taller, heavier letters
        pass
    cx = 60
    for _ in range(14):
        img[30:48, cx:cx + 4] = 20
        img[38:41, cx:cx + 8] = 20
        cx += 11
    img[52:54, 60:620] = 20                              # its underline (a thin rule)
    for i in range(3):                                   # paragraph 1
        words(img, 60, 70 + i * 18, 560, 9)
    img[140:200, 230:620] = (240, 243, 246)              # grey box with a side bar
    img[140:200, 230:232] = (50, 60, 80)
    for i in range(3):
        words(img, 245, 148 + i * 17, 360, 9)
    img[140:200, 60:200] = (200, 80, 60)                 # a picture to the left of the box
    img[160:180, 90:170] = (60, 120, 200)
    for i in range(4):                                   # paragraph 2
        words(img, 60, 225 + i * 18, 560, 9)
    return img


# 1. the reader itself
pg = page()
page_read._KINDS = True
parts = page_read.read(pg, (0, 0, W, H))
kinds = sorted(k for _, _, k in parts)
check("read: 1 heading", kinds.count("heading") == 1, kinds)
check("read: 3 text parts (2 paragraphs + the box's text)", kinds.count("text") == 3, kinds)
check("read: 1 grey box", kinds.count("box") == 1, kinds)
check("read: 1 picture", kinds.count("picture") == 1, kinds)
by = {k: [(r, lv) for r, lv, kk in parts if kk == k] for k in set(kinds)}
box_text = [lv for r, lv in by.get("text", []) if 460 <= r[0] <= 520]
check("read: the box's text sits one step above the box", box_text == [2], by.get("text"))
check("read: heading above paragraphs", all(lv == 2 for _, lv in by.get("heading", [])))
hd = by.get("heading", [((0, 0, 0, 0), 0)])[0][0]
check("read: heading not merged with its paragraph", hd[3] <= 140, hd)
page_read._KINDS = False

photo = (rng.random((H // 2, W // 2, 3)) * 255).astype(np.uint8)
check("read: noise photo gives nothing", page_read.read(photo, (0, 0, W, H)) == [])
check("read: blank area gives nothing", page_read.read(np.full((H // 2, W // 2, 3), 255, np.uint8), (0, 0, W, H)) == [])
grad = np.dstack([np.tile(np.linspace(0, 255, W // 2), (H // 2, 1))] * 3).astype(np.uint8)
check("read: smooth gradient gives nothing", page_read.read(grad, (0, 0, W, H)) == [])
check("read: dark mode page reads too", len(page_read.read(255 - pg, (0, 0, W, H))) == len(parts))

# 3. in the layer builder
layout.winapi = types.SimpleNamespace(visible_windows=lambda exclude=(): [(7, (0, 0, W, H), "SUMATRA_PDF_FRAME")],
                                      idle_seconds=lambda: 0.0)
sc = types.SimpleNamespace(tree=[], tree_hwnd=7, hover=[], focus=None, error=None, leaf_big=([], set()))


def build(tree, on=True, leaves=None, lift=False):
    s = Settings()
    s.page_read = on
    s.page_lift = lift
    s.scroll_follow = False
    s.deep_local = False
    s.media_guard = False
    sc.tree = tree
    sc.leaf_big = (tree, set(i for i, (r, _) in enumerate(tree) if r[2] - r[0] >= 400 and r[3] - r[1] >= 300)
                   if leaves is None else leaves)
    lb = layout.LayoutBuilder(s, (W, H), set(), sc, get_frame=lambda: pg)
    lb.build()
    lb.ink_at = 0.0
    lb.build()                      # second pass: the frame is in hand now
    return lb, s


canvas = [((0, 0, W, 40), 1), ((0, 40, W, H), 1)]          # toolbar + one big empty page area
lb, s = build(canvas)
base = s.window_step_px + 1 * s.element_step_px
check("builder: page parts read", lb.n_page == len(parts), lb.n_page)
inside = lb.map[75, 200]                                    # paragraph 1 (half px)
check("builder: a paragraph is one step above the page", abs(inside - (base + s.element_step_px)) < 1e-4, inside)
check("builder: the page between parts stays at its own level", abs(lb.map[215, 700] - base) < 1e-4, lb.map[215, 700])
# page_lift: the page sits where a web page sits (the top page-scan level), parts above
lb_lift, sl = build(canvas, lift=True)
top = sl.window_step_px + sl.max_element_levels * sl.element_step_px
check("page_lift: the page sits at the top level", abs(lb_lift.map[215, 700] - top) < 1e-4, (lb_lift.map[215, 700], top))
check("page_lift: a paragraph one step above that", abs(lb_lift.map[75, 200] - (top + sl.element_step_px)) < 1e-4,
      lb_lift.map[75, 200])
check("page_lift: the toolbar stays where it was", abs(lb_lift.map[10, 200] - base) < 1e-4, lb_lift.map[10, 200])
check("page_lift: the same parts", lb_lift.n_page == lb.n_page + 1, (lb_lift.n_page, lb.n_page))
lb_off, _ = build(canvas, on=False)
check("builder: setting off: nothing read, map as before", lb_off.n_page == 0 and abs(lb_off.map[75, 200] - base) < 1e-4)
busy = canvas + [((100 + i * 120, 100, 200 + i * 120, 500), 2) for i in range(14)]
lb_busy, _ = build(busy)
check("builder: an area that already has parts inside: nothing read", lb_busy.n_page == 0, lb_busy.n_page)
small = [((0, 0, W, 40), 1), ((0, 40, 380, 300), 1)]
lb_small, _ = build(small)
check("builder: a small empty element: nothing read", lb_small.n_page == 0, lb_small.n_page)

# Chrome: the web page sat below the scan's 6-level limit and looked empty; only parts
# the UI tree confirms have no child at all may be read
lb_deep, _ = build(canvas, leaves=(canvas, set()))
check("builder: a big part that has children below the scan limit: nothing read", lb_deep.n_page == 0, lb_deep.n_page)
# page parts keep their own edges (no snapping onto 'little ink' lines, which run through line diagrams)
src = open(os.path.join(ROOT, "depthsbs", "layout.py"), encoding="utf-8").read()
check("builder: page parts are not snapped", "if erect not in page_set:" in src)
# Chrome keeps empty backdrop panes the size of the page; a leaf must be on top
check("scanner: a leaf must be what is on top at its centre", "self._on_top(auto, c, r)" in src)
sc.leaf_big = ([], {1})                    # indexes of an older tree: must not be used
lb_old = layout.LayoutBuilder(Settings(), (W, H), set(), sc, get_frame=lambda: pg)
lb_old.s.page_read = True
lb_old.build(); lb_old.ink_at = 0.0; lb_old.build()
check("builder: leaf indexes from another tree are ignored", lb_old.n_page == 0, lb_old.n_page)

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
