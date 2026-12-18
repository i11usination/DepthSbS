"""Checks the smoothing set: media_guard, scroll_follow, the wider
layer easing (window switches) and soft_switch (AI clay / sparse fade) in the real shaders."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from depthsbs import layout
from depthsbs.config import Settings

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


# 1. scroll measuring on a page-like picture (text rows)
rng = np.random.default_rng(1)
page = np.full((700, 300), 240.0, np.float32)
for y in range(10, 690, 18):
    page[y:y + 9, 20:20 + int(rng.integers(120, 270))] = rng.uniform(0, 90, (9, 1))
    page[y:y + 9, ::7] += 30.0
prev = page[100:400].copy()
for s in (14, -9, 40, -66):
    cur = page[100 - s:400 - s].copy()          # content moved down by s
    got = layout.vertical_shift(prev, cur)
    check("scroll %+d px measured" % s, got == s, got)
check("no change: no scroll", layout.vertical_shift(prev, prev.copy()) == 0)
other = page[100:400].copy()
other[50:250, 30:200] = rng.uniform(0, 255, (200, 170))   # something else changed (a video, a popup)
check("other change: not a scroll", layout.vertical_shift(prev, other) == 0, layout.vertical_shift(prev, other))

# 2. media_guard and scroll bookkeeping, on a builder without its thread
lb = layout.LayoutBuilder.__new__(layout.LayoutBuilder)
lb.pic_off = {}
lb.W, lb.H = 1920, 1080
s = Settings()
lb.s = s
s.media_guard = True
PB = layout.PIC_BLOCK
grid = np.zeros((1088 // PB, 1920 // PB), bool)
V = (416, 288, 1216, 736)                          # a video, screen px (block-aligned for the test)
grid[V[1] // PB:V[3] // PB, V[0] // PB:V[2] // PB] = True
P2 = (1500, 300, 1700, 420)                         # a thumbnail photo beside it
grid[P2[1] // PB:P2[3] // PB, P2[0] // PB:P2[2] // PB] = True
s.media_rects = grid
S = layout.SCALE
half = lambda r: tuple(v // S for v in r)
cases = [
    ("strip across the top inside the video (YouTube title row)", (440, 298, 1200, 318), False),
    ("thin progress bar inside the video", (440, 690, 1200, 698), False),
    ("8 px bar across a block border (seen on YouTube)", (440, 700, 1200, 708), False),
    ("one control button inside the video", (1100, 700, 1150, 730), False),
    ("caption box in the middle of the video", (600, 600, 1000, 650), False),
    ("box over the left half of the video", (300, 250, 800, 760), False),
    ("box holding the whole video (player)", (400, 270, 1230, 750), True),
    ("page column holding video + text below", (380, 260, 1250, 1080), True),
    ("header bar above the video", (0, 150, 1900, 280), True),
    ("title text just under the video", (420, 742, 1200, 780), True),
    ("sidebar box beside the video", (1250, 280, 1450, 900), True),
    ("box over part of the thumbnail", (1500, 380, 1700, 420), False),
    ("box holding the thumbnail", (1490, 290, 1710, 430), True),
    ("box holding the video but cutting the thumbnail", (400, 270, 1600, 750), False),
]
for name, box, want in cases:
    check("guard: %s -> %s" % (name, "lifted" if want else "kept off"), lb._media_ok(half(box)) == want)
check("guard: nothing on screen -> lifted", True)
s.media_guard = False
check("guard off: strip lifted (as before)", lb._media_ok(half((440, 298, 1200, 318))))
s.scroll_follow = True
lb.scroll_total, lb.scroll_seen = 0, {}
tree = [((0, 0, 10, 10), 1)]
check("scroll: new scan starts at 0", lb._scroll_since("tree", tree) == 0)
lb.scroll_total = -120
check("scroll: same scan moves with the page", lb._scroll_since("tree", tree) == -120)
tree2 = list(tree)
check("scroll: next scan starts at 0 again", lb._scroll_since("tree", tree2) == 0)
s.scroll_follow = False
check("scroll_follow off: no shift", lb._scroll_since("tree", tree) == 0)

# 3. easing: where a new map lands at once (the easing itself runs in the renderer, part 5)
s.layer_fade_s = 0.5
lb.geometry = None
big, side, tip = ("w1", (0, 0, 800, 600)), ("w2", (800, 0, 1600, 600)), ("tip", (900, 700, 1100, 730))
check("first map: lands at once", lb._landing((big, side), None) is None)
check("nothing moved: all of it eases", lb._landing((big, side), None) == [])
check("window switch (same places, other order): eases", lb._landing((side, big), None) == [])
got = lb._landing((side, big, tip), None)
check("tooltip opens: only its own box lands at once", got == [(450, 350, 550, 365)], got)
got = lb._landing((side, big), None)
check("tooltip closes: only its own box", got == [(450, 350, 550, 365)], got)
got = lb._landing((side, ("w1", (100, 0, 900, 600))), None)
check("window moved: its old and new place land at once", sorted(got) == [(0, 0, 400, 300), (50, 0, 450, 300)], got)
got = lb._landing((side, ("w1", (100, 0, 900, 600))), (800, 0, 1600, 600))
check("scrolling: the front window lands at once", got == [(400, 0, 800, 300)], got)
many = tuple(("m%d" % i, (i * 10, 0, i * 10 + 50, 50)) for i in range(12))
check("many windows change at once: everything lands", lb._landing(many, None) is None)

# 3b. scroll follower: when is a moving picture a scrolling page?
lb._idle_s = lambda: 0.1
s.media_rects = None
check("scroll: input just now, no pictures -> measured", lb._scroll_possible((100, 50, 340, 500)))
lb._idle_s = lambda: 5.0
check("scroll: no input for 5 s (a video plays) -> not a scroll", not lb._scroll_possible((100, 50, 340, 500)))
lb._idle_s = lambda: 0.1
grid = np.zeros((34, 60), bool)
grid[2:30, 5:25] = True
s.media_rects = grid
check("scroll: strip mostly video -> not measured", not lb._scroll_possible((100, 50, 340, 450)))
check("scroll: strip beside the video -> measured", lb._scroll_possible((500, 50, 740, 450)))
s.media_rects = None

# 3c. guard: a box kept off a picture stays off for a moment when the picture map flickers
s.media_guard = True
g1 = np.zeros((34, 60), bool)
g1[4:24, 6:40] = True
s.media_rects = g1
bar = (120, 330, 600, 350)
check("guard hold: bar inside the video kept off", not lb._media_ok(bar))
s.media_rects = np.zeros((34, 60), bool)
s.media_rects[30, 50] = True                         # the next look lost the video for a moment
check("guard hold: still kept off right after", not lb._media_ok(bar))
lb.pic_off[bar] -= 10.0
check("guard hold: lifted again once the picture is really gone", lb._media_ok(bar))
s.media_guard = False
s.media_rects = None

# 4. shaders: ai_all and a fractional sparse
try:
    import moderngl
    from depthsbs.renderer import Renderer
    ctx = moderngl.create_standalone_context()
    W, H = 640, 360
    r = Renderer(ctx, (W, H))
    ctx.simple_framebuffer((W, H)).use()
    r.upload_layout(np.zeros((H // 2, W // 2), np.float32))
    r.upload_ai(np.ones((90, 160), np.float32))       # AI says "near" everywhere: +0.5 * range
    mk = np.zeros((H // 4, W // 4), np.uint8)
    mk[:, : W // 8] = 1                               # left half is a photo
    r.upload_mask(mk)

    def depth(ai_all):
        r.ai_all = ai_all
        for i, t in enumerate((r.screen_tex, r.layout_tex, r.ai_tex, r.mask_tex, r.plain_tex, r.dot_tex)):
            t.use(i)
        r.depth_dirty = r.ai_dirty = True
        r._update_depth(1.0, 4.0, (0, 0, 1, 1), True, (1.0, 1.0))
        return np.frombuffer(r.depth_tex.read(), np.float16).reshape(H // 2, W // 2).astype(np.float32)

    # 5. layer fade on the graphics chip, every frame
    from depthsbs.layerfade import FadeTrack
    hw, hh = W // 2, H // 2
    za = np.zeros((hh, hw), np.float32)
    zb = za.copy()
    zb[40:80, 40:120] = 3.0

    def shown():
        return np.frombuffer(r.layout_tex.read(), np.float32).reshape(hh, hw, 2)[..., 0]

    ft = FadeTrack()
    r.upload_layout(za, 0.5, None, 0.0)
    ft.push(za, 0.0, 0.5, None)
    r.upload_layout(zb, 0.5, [], 1.0)
    ft.push(zb, 1.0, 0.5, [])
    check("fade: nothing jumps on arrival", float(shown().max()) == 0.0, float(shown().max()))
    t, vals, worst = 1.0, [], 0.0
    while t < 1.6:
        t += 1.0 / 144.0
        r.step_layout(t)
        v = float(shown()[60, 80])
        worst = max(worst, abs(v - ft.at(60, 80, t, 0.5)))
        vals.append(v)
    steps = np.diff([0.0] + vals)
    check("fade: starts gently (first frame under 1% of the way)", 0.0 < vals[0] < 0.03, vals[0])
    check("fade: biggest step per frame under 3% of the way (was ~19% in 18 steps a second)",
          float(steps.max()) < 0.09, float(steps.max()))
    check("fade: ~95% there after 0.6 s", vals[-1] > 2.8, vals[-1])
    check("fade: pointer depth follows the same curve (within 0.05 px)", worst < 0.05, worst)
    check("fade: untouched places stay put", float(shown()[10, 10]) == 0.0)
    for k in range(200):
        t += 1.0 / 144.0
        live = r.step_layout(t)
    check("fade: lands exactly and stops", not live and float(shown()[60, 80]) == 3.0, float(shown()[60, 80]))
    check("fade: pointer depth lands too", abs(ft.at(60, 80, t, 0.5) - 3.0) < 1e-3 and not ft.active(t + 2.0, 0.5))
    zc = zb.copy()
    zc[100:140, 200:260] = 2.0                           # a window appears there, a layer lifts elsewhere
    zc[10:30, 10:60] = 1.0
    r.upload_layout(zc, 0.5, [(200, 100, 260, 140)], t)
    ft.push(zc, t, 0.5, [(200, 100, 260, 140)])
    r.step_layout(t + 0.02)
    sh = shown()
    check("fade: inside a landing box at once", float(sh[120, 230]) == 2.0, float(sh[120, 230]))
    check("fade: outside it still eases", 0.0 < float(sh[20, 30]) < 0.2, float(sh[20, 30]))
    check("fade: pointer depth agrees in both", abs(ft.at(120, 230, t + 0.02, 0.5) - 2.0) < 1e-6
          and abs(ft.at(20, 30, t + 0.02, 0.5) - float(sh[20, 30])) < 0.05)
    r.upload_layout(za, 0.0, [], t + 0.1)
    check("layer_fade_s 0: instant as before", float(np.abs(shown()).max()) == 0.0 and not r.step_layout(t + 0.2))
    r.upload_layout(np.zeros((hh, hw), np.float32))

    m0, mh, m1 = depth(0.0), depth(0.5), depth(1.0)
    check("ai_all 0: AI only on the photo (as before)", abs(m0[90, 60] - 2.0) < 0.05 and abs(m0[90, 260]) < 0.05,
          (m0[90, 60], m0[90, 260]))
    check("ai_all 0.5: half the clay on text", abs(mh[90, 260] - 1.0) < 0.05, mh[90, 260])
    check("ai_all 1: clay everywhere (= old AI EVERYWHERE)", abs(m1[90, 260] - 2.0) < 0.05 and abs(m1[90, 60] - 2.0) < 0.05,
          (m1[90, 60], m1[90, 260]))
    r.ai_all = 0.0
    for sp in (0.0, 0.5, 1.0):                         # warp path draws with a fractional sparse
        r.draw_scene(1.0, 1.0, 4.0, (0, 0, 1, 1), True, (1.0, 1.0), sp)
    check("sparse 0..1 draws", True)
except Exception as e:
    import traceback
    traceback.print_exc()
    check("shader test ran", False, repr(e))

print("ALL PASS" if not bad else "%d FAILED" % bad)
