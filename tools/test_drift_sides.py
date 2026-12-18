"""drift_sides, no window is shown:
1. the side drift picks only parts lying wholly beyond NEAR_PX from where you work, with the same
   sizes, fades, holds and pauses as the middle drift;
2. the middle drift picks and times exactly as before (same random numbers -> same drifts as the
   saved pre-change drift.py, tools/ref/drift_before_sides.py);
3. the shaders: both drifts add their px inside their own part only; with the second off the depth
   is bit for bit what one drift gave; the depth program used while new AI depth glides in gets
   the drifts too;
4. (with --live) the side scan on the window you have in front: walk time, boxes, the longest
   single step (must not hold up the mouse lift). Reads only element positions, prints numbers.
"""
import importlib.util
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import drift  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


apx = 62.0 / 60.0
focus = (300, 130)
parts = [(100, 100, 600, 160), (100, 200, 600, 260), (1200, 700, 1700, 800), (0, 0, 1920, 1040),
         (900, 900, 905, 905), (700, 100, 1000, 300), (1300, 50, 1800, 200), (100, 600, 500, 1000)]


def far(q):
    return math.hypot(max(q[0] - focus[0], 0, focus[0] - q[2]), max(q[1] - focus[1], 0, focus[1] - q[3])) > drift.NEAR_PX


def run(dr, block, n=80):
    t, out = 0.0, []
    while dr.shown < n and t < 6000:
        rect, px = dr.update(t, block, parts, focus)
        if rect and dr.cur["born"] == t:
            out.append((rect, round(dr.cur["arcsec"], 6), round(dr.cur["hold"], 6), round(t, 6)))
        t += 1.0 / 30
    return out


# 1. sides
for block, (lo, hi) in drift.SIZES.items():
    s = run(drift.PageDrift(apx, (1920, 1080), random.Random(5), sides=True), block)
    m = run(drift.PageDrift(apx, (1920, 1080), random.Random(5)), block)
    check("%s side drift: only parts wholly away from you" % block, s and all(far(r) for r, *_ in s),
          {r for r, *_ in s if not far(r)})
    clear = drift.CLEAR.get(block)
    check("%s side drift: same sizes" % block,
          all(lo - 1e-6 <= abs(a) <= hi + 1e-6 or (clear and clear[0] - 1e-6 <= abs(a) <= clear[1] + 1e-6)
              for _, a, _, _ in s))
    gaps_s = [b[3] - a[3] for a, b in zip(s, s[1:])]
    gaps_m = [b[3] - a[3] for a, b in zip(m, m[1:])]
    check("%s side drift: as constant as the middle (mean %.1f s vs %.1f s apart)" % (
        block, sum(gaps_s) / len(gaps_s), sum(gaps_m) / len(gaps_m)),
        abs(sum(gaps_s) / len(gaps_s) - sum(gaps_m) / len(gaps_m)) < 2.0)
check("side drift with no far part: nothing", drift.PageDrift(apx, (1920, 1080), sides=True).update(
    100.0, "fine", [(100, 100, 600, 160)], focus) == (None, 0.0))

# 2. middle drift unchanged
ref = os.path.join(ROOT, "tools", "ref", "drift_before_sides.py")
spec = importlib.util.spec_from_file_location("drift_before", ref)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
for block in drift.SIZES:
    a = run(drift.PageDrift(apx, (1920, 1080), random.Random(7)), block)
    b = run(old.PageDrift(apx, (1920, 1080), random.Random(7)), block)
    check("%s middle drift exactly as before (%d drifts)" % (block, len(a)), a == b)

# 3. shaders
try:
    import moderngl
    import numpy as np
    from depthsbs.renderer import Renderer
    ctx = moderngl.create_standalone_context()
    W, H = 640, 360
    r = Renderer(ctx, (W, H))
    ctx.simple_framebuffer((W, H)).use()
    r.upload_layout(np.full((H // 2, W // 2), 1.0, np.float32))

    def depth(*drifts):
        r.set_dots(False, 0.0, (1.0, 1.0), None)
        r.set_drift(*drifts)
        r.layout_tex.use(1)
        r.plain_tex.use(4)
        r.depth_dirty = True
        r._update_depth(2.0, 6.0, (0, 0, 1, 1), False, (1.0, 1.0))
        return np.frombuffer(r.depth_tex.read(), np.float16).reshape(H // 2, W // 2).astype(np.float32).copy()

    one = depth((100, 100, 300, 200), 0.5)
    both_off = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), 0.0)
    check("second drift off: depth bit for bit as one drift", np.array_equal(one, both_off))
    both = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), -0.75)
    check("both drifts add inside their own parts", abs(both[75, 100] - 2.5) < 0.01 and abs(both[135, 250] - 1.25) < 0.01,
          (both[75, 100], both[135, 250]))
    diff = np.argwhere(both != one)
    check("second drift changes depth only inside its part",
          diff.size and diff[:, 0].min() >= 100 and diff[:, 0].max() < 170 and diff[:, 1].min() >= 200 and diff[:, 1].max() < 300,
          (diff.min(axis=0), diff.max(axis=0)) if diff.size else "nothing changed")
    off = depth(None, 0.0)
    check("drifts off: as with no drift", abs(off[75, 100] - 2.0) < 0.01 and abs(off[135, 250] - 2.0) < 0.01)
    r.set_drift((10, 20, 30, 40), 0.25, False, (50, 60, 70, 80), 0.5)
    ep = r.depth_ease_prog
    check("depth program used while AI depth glides in gets both drifts",
          ("drift_px" not in ep or abs(ep["drift_px"].value - 0.25) < 1e-6)
          and ("drift_px2" not in ep or abs(ep["drift_px2"].value - 0.5) < 1e-6)
          and "drift_px" in ep, [n for n in ep if n.startswith("drift")])
except Exception:
    import traceback
    traceback.print_exc()
    FAILS.append("shader checks crashed")

# 4. live side scan
if "--live" in sys.argv:
    import uiautomation as auto
    from depthsbs import winapi
    from depthsbs.config import Settings
    from depthsbs.layout import SideScanner
    winapi.set_dpi_aware()
    s = Settings()
    s.drift = s.drift_sides = True
    sc = SideScanner(s, winapi.screen_size())
    steps, t_end = [], time.perf_counter() + 12.0
    with auto.UIAutomationInitializerInThread():
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            sc.step(auto)
            steps.append(time.perf_counter() - t0)
            time.sleep(0.12)
    res = sc.result
    print("live: window walked %s, %d boxes, walk needed %.0f ms of UIA work; longest step %.0f ms, "
          "median %.0f ms" % ("yes" if res else "NO", len(res[1]) if res else 0, sc.took * 1000,
                              max(steps) * 1000, sorted(steps)[len(steps) // 2] * 1000))
    check("live: the walk finishes", res is not None)
    check("live: no step holds up the scanner long (< 150 ms)", max(steps) < 0.15, max(steps))

print("ALL PASSED" if not FAILS else "%d FAIL: %s" % (len(FAILS), FAILS))
sys.exit(1 if FAILS else 0)
