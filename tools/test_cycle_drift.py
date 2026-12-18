"""Checks the fixed cycle, the Ctrl+Alt+D dots takeover (resume / skip) and the drifting page
parts (drift.py), plus the drift in the real shaders on an off-screen GL context.
Uses a temporary state file: the real auto_state.json is never touched."""
import json, math, os, random, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depthsbs.auto as auto
import depthsbs.drift as drift

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


def run(a, seconds, media=0.0):
    out = None
    for _ in range(int(seconds)):
        out, _ = a.update(1.0, True, media, 20.0)
    return out


d = tempfile.mkdtemp()
auto.STATE_PATH = os.path.join(d, "auto_state.json")

# 1. fixed order, whatever is on screen
a = auto.AutoTrainer(load=False, cycle="fixed")
a.start(1.0, 20.0)
seen = [a.block]
for media in (1.0, 0.0, 1.0, 0.0):
    run(a, 1200, media)
    seen.append(a.block)
check("fixed order HEAVY SPARSE AI_ALL FINE HEAVY", seen == ["heavy", "sparse", "ai_all", "fine", "heavy"], seen)

# 1b. switching from the screen cycle while in HEAVY: the next block is not HEAVY again
a = auto.AutoTrainer(load=False, cycle="fixed")
a.block, a.elapsed = "heavy", 0.0
a.start(1.0, 20.0)
run(a, 1200)
check("no HEAVY twice after switching cycles", a.block == "sparse", a.block)

# 2. dots mid-block: SPARSE at 10 min -> dots -> SPARSE resumes with 10 min left
a = auto.AutoTrainer(load=False, cycle="fixed")
a.start(1.0, 20.0)
run(a, 1200)                       # now sparse
run(a, 600)
fl = a.dots_key(1.5, 20.0)
vals, _ = a.update(0.0, False, 0.0, 20.0)
check("Ctrl+Alt+D: dots now", a.block == "dots" and vals["stereo_dots"] and a.paused_block == ["sparse", 600.0],
      (a.block, a.paused_block, fl))
vals = run(a, 61)
check("dots depth slides to x1.0", abs(vals["depth_gain"] - 1.0) < 1e-6, vals["depth_gain"])
run(a, 1200 - 61)
check("after 20 min dots: SPARSE resumes, 10 min left", a.block == "sparse" and abs(a.elapsed - 600) < 1e-6,
      (a.block, a.elapsed))
run(a, 600)
check("then the cycle goes on (AI EVERYWHERE)", a.block == "ai_all", a.block)

# 3. dots with under 5 min left: skipped, next block
a = auto.AutoTrainer(load=False, cycle="fixed")
a.start(1.0, 20.0)
run(a, 1200 + 17 * 60)             # sparse, 3 min left
a.dots_key(1.5, 20.0)
run(a, 1200)
check("3 min left before dots: counted done, AI EVERYWHERE next", a.block == "ai_all" and a.elapsed < 2,
      (a.block, a.elapsed))

# 4. pressed again: dots end early, the block resumes
a = auto.AutoTrainer(load=False, cycle="fixed")
a.start(1.0, 20.0)
run(a, 300)                        # heavy, 5 min in
a.dots_key(3.0, 20.0)
run(a, 120)
fl = a.dots_key(1.0, 20.0)
check("pressed again: HEAVY resumes", a.block == "heavy" and abs(a.elapsed - 300) < 1e-6 and "resumed" in fl[1],
      (a.block, a.elapsed, fl))

# 5. a paused block survives a restart
a = auto.AutoTrainer(load=False, cycle="fixed")
a.persist = True
a.start(1.0, 20.0)
run(a, 400)
a.dots_key(3.0, 20.0)
b = auto.AutoTrainer(load=True, cycle="fixed")
check("restart during dots keeps the waiting block", b.block == "dots" and b.paused_block == ["heavy", 400.0],
      (b.block, b.paused_block))
check("no .tmp left", not os.path.exists(auto.STATE_PATH + ".tmp"))

# 6. the screen cycle is unchanged
a = auto.AutoTrainer(load=False, cycle="screen")
a.start(1.0, 20.0)
first = a.block
check("screen cycle: Ctrl+Alt+D not taken over", a.dots_key(1.0, 20.0) is None and a.block == first)
run(a, 1200, 0.0)
run(a, 1200, 0.0)
check("screen cycle still picks by screen (text -> FINE/DOTS)", a.block in ("fine", "dots"), a.block)

# 7. drift: sizes, places, timing
apx = 62.0 / 60.0                 # this screen: 62" = 1 px
parts = [(100, 100, 600, 160), (100, 200, 600, 260), (1200, 700, 1700, 800), (0, 0, 1920, 1040),
         (900, 900, 905, 905)]   # a whole-screen window and a speck: never used
focus = (300, 130)
for block, (lo, hi) in drift.SIZES.items():
    dr = drift.PageDrift(apx, (1920, 1080), random.Random(1))
    t, sizes, rects, peak = 0.0, [], set(), 0.0
    while dr.shown < 80 and t < 4000:
        rect, px = dr.update(t, block, parts, focus)
        if rect and dr.cur["born"] == t:
            sizes.append(abs(dr.cur["arcsec"]))
            rects.add(rect)
        if rect:
            peak = max(peak, abs(px) / abs(dr.cur["px"]))
        t += 1.0 / 30
    clear = drift.CLEAR.get(block)
    ok = all(lo - 1e-6 <= s <= hi + 1e-6 or (clear and clear[0] - 1e-6 <= s <= clear[1] + 1e-6) for s in sizes)
    check("%s drift sizes in %g-%g\"" % (block, lo, hi), ok and len(sizes) >= 80,
          "n %d, min %.1f max %.1f" % (len(sizes), min(sizes), max(sizes)))
    check("%s never the whole screen or a speck" % block,
          (0, 0, 1920, 1040) not in rects and (900, 900, 905, 905) not in rects, rects)
    check("%s reaches full size in its hold" % block, peak > 0.999, peak)
    if block == "heavy":
        check("HEAVY never drifts the part you're on", (100, 100, 600, 160) not in rects, rects)
    if clear:
        n_clear = sum(1 for s in sizes if s > hi + 1e-6)
        check("%s: every 4th is a clear one" % block, 15 <= n_clear <= 25, n_clear)

dr = drift.PageDrift(apx, (1920, 1080), random.Random(2))
dr.next_at = 0.0
r0 = dr.update(0.0, "fine", parts, focus)
r1 = dr.update(0.5, "fine", parts, focus)
check("fades in from 0 (no jump)", r0[1] == 0.0 and 0 < abs(r1[1]) < abs(dr.cur["px"]), (r0, r1))
check("no parts: nothing drifts", drift.PageDrift(apx, (1920, 1080)).update(100.0, "fine", [], focus) == (None, 0.0))
check("unknown block: nothing drifts", dr.update(1.0, "nothing", parts, focus) == (None, 0.0))

# 8. the shaders: drift adds its px inside the rect, only there; during dots only outside plain areas
try:
    import moderngl
    import numpy as np
    from depthsbs.renderer import Renderer
    ctx = moderngl.create_standalone_context()
    W, H = 640, 360
    r = Renderer(ctx, (W, H))
    ctx.simple_framebuffer((W, H)).use()           # a standalone context has no window to draw to
    r.upload_layout(np.full((H // 2, W // 2), 1.0, np.float32))

    def depth_after(rect, px, text=False, plain=None):
        if plain is not None:
            r.upload_plain(plain)
            r.set_dots(True, 0.3, (1.0, 1.0), None)
        else:
            r.set_dots(False, 0.0, (1.0, 1.0), None)
        r.set_drift(rect, px, text)
        r.layout_tex.use(1)                        # bound as draw_scene does
        r.plain_tex.use(4)
        r.depth_dirty = True
        r._update_depth(2.0, 6.0, (0, 0, 1, 1), False, (1.0, 1.0))
        return np.frombuffer(r.depth_tex.read(), np.float16).reshape(H // 2, W // 2).astype(np.float32)

    m = depth_after((100, 100, 300, 200), 0.5)
    inside, outside = float(m[75, 100]), float(m[20, 20])
    check("shader: drift adds its px inside the part", abs(inside - (2.0 + 0.5)) < 0.01, inside)
    check("shader: outside the part unchanged", abs(outside - 2.0) < 0.01, outside)
    m = depth_after(None, 0.0)
    check("shader: no drift, no change", abs(float(m[75, 100]) - 2.0) < 0.01, float(m[75, 100]))
    plain = np.zeros((H // 4, W // 4), np.float32)
    plain[:, : W // 8] = 1.0                       # left half of the screen plain (carries dots)
    m = depth_after((100, 100, 500, 200), 0.5, text=True, plain=plain)
    check("dots block: plain area under the part does not drift", abs(float(m[75, 60]) - 2.0) < 0.02, float(m[75, 60]))
    check("dots block: text area of the part drifts", abs(float(m[75, 220]) - 2.5) < 0.02, float(m[75, 220]))
except Exception as e:
    import traceback
    traceback.print_exc()
    check("shader test ran", False, repr(e))

print("ALL PASS" if not bad else "%d FAILED" % bad)
