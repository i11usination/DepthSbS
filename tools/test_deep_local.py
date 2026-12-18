"""Checks the deep scan around the mouse (layout.LocalScanner, setting deep_local):
1. a real read-only scan at a screen point of the foreground window (box count, levels, time);
2. how its levels go into the depth map (on top of the page scan, capped 6 levels higher).
Run with a Chrome window in front. Usage: test_deep_local.py [x y]"""
import sys, time
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs import winapi
from depthsbs.config import Settings
from depthsbs.layout import SCALE, LOCAL_EXTRA_LEVELS, LayoutBuilder, LocalScanner

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


winapi.set_dpi_aware()
W, H = winapi.screen_size()
x, y = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (W // 2 - 60, H // 2)
s = Settings()
s.deep_local = True

# 1. real scan
import uiautomation as auto
loc = LocalScanner(s, lambda: (x, y), (W, H))
with auto.UIAutomationInitializerInThread():
    t0 = time.perf_counter()
    res = loc.scan(auto, x, y)
    took = time.perf_counter() - t0
fg = winapi.foreground_root()
check("scan found the window in front", res is not None and res[0] == fg, res[:2] if res else None)
if res:
    levels = sorted(set(l for _, l in res[2]))
    check("many boxes around the point", len(res[2]) >= 10, len(res[2]))
    check("several levels (a page is no longer one sheet)", len(levels) >= 3, levels)
    check("fast enough (< 0.6 s incl. finding the container)", took < 0.6, "%.0f ms" % (took * 1000))
    band = loc.LOCAL_BAND
    check("all boxes near the point", all(r[3] >= y - band and r[1] <= y + band for r, _ in res[2]))


# 2. into the depth map
class FakeScanner:
    tree, hover, focus, error = [], [], None, None


class FakeLocal:
    result = None


sc, fl = FakeScanner(), FakeLocal()
sc.tree_hwnd = fg
lb = LayoutBuilder(s, (W, H), set(), sc, None, fl)
box_deep = (x - 200, y - 40, x + 200, y + 40)
fl.result = (fg, (x - 400, y - 300, x + 400, y + 300), [(box_deep, 9)])
lb.build()
inside = float(lb.map[y // SCALE, x // SCALE])
outside = float(lb.map[(y - 100) // SCALE, x // SCALE])
check("deep box lifted 9 levels x 0.5 px", abs((inside - outside) - 9 * s.element_step_px) < 1e-4,
      "%.2f px" % (inside - outside))
fl.result = (fg, (x - 400, y - 300, x + 400, y + 300), [(box_deep, 20)])
lb.build()
inside = float(lb.map[y // SCALE, x // SCALE])
check("capped at %d levels" % (s.max_element_levels + LOCAL_EXTRA_LEVELS),
      abs((inside - outside) - (s.max_element_levels + LOCAL_EXTRA_LEVELS) * s.element_step_px) < 1e-4,
      "%.2f px" % (inside - outside))
check("deep boxes become drift parts", any(p[0] <= x < p[2] and p[1] <= y < p[3] for p in lb.parts))
s.deep_local = False
lb.build()
inside = float(lb.map[y // SCALE, x // SCALE])
check("setting off: page as before (no deep boxes)", abs(inside - outside) < 1e-4, "%.2f px" % (inside - outside))
fl.result = (12345, (0, 0, 10, 10), [(box_deep, 3)])
s.deep_local = True
lb.build()
inside = float(lb.map[y // SCALE, x // SCALE])
check("another window's scan is ignored", abs(inside - outside) < 1e-4)

# 3. layer_fade_s: a deep layer appearing eases in (the easing runs in the renderer since
# tools/test_smooth.py part 5); the layout process only says where a map lands at once
lb2 = LayoutBuilder(s, (W, H), set(), sc, None, fl)
geo = (("w", (0, 0, 800, 600)),)
check("first map lands at once", lb2._landing(geo, None) is None)
check("a deep layer appearing: nothing lands at once (it eases)", lb2._landing(geo, None) == [])
check("window that moved: lands at once there", len(lb2._landing((("w", (10, 0, 810, 600)),), None)) == 2)
print("ALL PASS" if not bad else "%d FAILED" % bad)
