"""Off-screen check of the stereo-dot levels (no overlay, safe while DepthSbS runs):
shape choice per level, where shapes are placed, the level keys, and the drawn result
(shift between the eyes inside the shape, at each level's shallowest and deepest).
Usage: python tools/test_dots_levels.py"""
import os
import sys

import glfw
import moderngl
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs import dots, hotkeys  # noqa: E402
from depthsbs.config import Settings  # noqa: E402
from depthsbs.main import App  # noqa: E402
from depthsbs.renderer import Renderer  # noqa: E402

W, H = 1920, 1080
fails = []


def check(name, ok, detail=""):
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        fails.append(name)


am = Settings().px_to_arcmin(1.0, W, H)
N = len(dots.LEVELS)


def play(plain, level, count):
    """Run the shape clock until `count` shapes were shown; returns their dicts."""
    hs, got, t = dots.HiddenShapes(am), [], 0.0
    while len(got) < count and t < count * 40:
        hs.update(t, plain, 16.0, level)
        if hs.shape is not None and (not got or got[-1] is not hs.shape):
            got.append(hs.shape)
        t += 0.25
    return got


blank = np.ones((68, 120), np.float32)
for lv in range(1, N + 1):
    lo, hi, op = dots.level_values(lv)
    sh = play(blank, lv, 60)
    clear = [s["arcsec"] for s in sh[::dots.CLEAR_EVERY]]
    rest = [s["arcsec"] for i, s in enumerate(sh) if i % dots.CLEAR_EVERY]
    ok = len(sh) == 60 and min(clear) >= dots.CLEAR[0] - 1 and min(rest) >= lo - 1 and max(rest) <= hi + 1
    check("level %d depths" % lv, ok, "shapes %.0f-%.0f\" (%.1f-%.1f px), every 3rd %.0f-%.0f\"" % (
        min(rest), max(rest), min(rest) / 60 / am, max(rest) / 60 / am, min(clear), max(clear)))

page = np.zeros((68, 120), np.float32)     # text page: only the right margin is empty (26 blocks wide)
page[:, 90:116] = 1
sh = play(page, 1, 30)
inside = all(90 * 16 <= s["x"] - s["r"] and s["x"] + s["r"] <= 116 * 16 and s["y"] - s["r"] >= 0
             and s["y"] + s["r"] <= H for s in sh)
check("shapes stay inside the empty margin, largest size that fits", inside and {s["r"] for s in sh} == {170})
check("no empty area: no shape", play(np.zeros((68, 120), np.float32), 1, 1) == [])

# the "new shape" flash: exactly one per shape, right at its start
hs, t, flashes_seen, on = dots.HiddenShapes(am), 0.0, 0, False
late = 0.0
while hs.shown < 11:
    hs.update(t, blank, 16.0, 3)
    c = hs.cue(t) > 0
    if c and not on:
        flashes_seen += 1
        late = max(late, t - hs.shape["t0"])
    on = c
    t += 1 / 72
check("one flash per shape, at its start", flashes_seen == 10 and late < 0.05, "%d flashes for 10 shapes" % flashes_seen)
hs = dots.HiddenShapes(am)
hs.update(0.0, blank, 16.0, 3)
hs.update(3.0, blank * 0, 16.0, 3)
check("shape ends when its empty area is covered", hs.shape is None)

# the two keys, on an App without window or workers
app = App.__new__(App)
app.s, app.paused, app.shapes, app.hud_dirty = Settings(), False, dots.HiddenShapes(am), False
app.s.auto_mode = True
app.s.stereo_dots = True
saved, flashes = [], []
app.save_settings = lambda: saved.append(app.s.dots_level)
app.flash = lambda title, detail="", seconds=0: flashes.append((title, detail))
for cmd in ["dots_easier"] + ["dots_harder"] * (N + 1) + ["dots_easier"]:
    app.command(cmd)
check("keys step 1..%d, stop at both ends, work during auto, are saved" % N,
      saved == [1] + list(range(2, N + 1)) + [N, N] + [N - 1], str(saved))
print("      flash text:", flashes[0])
app.W, app.H = W, H
app.command("dots_answer")
check("answer key before any shape", flashes[-1][0] == "No shape yet")
hs = app.shapes
hs.next_at = 0.0
hs.update(10.0, page, 16.0, 1)
kind = dots.KINDS[hs.shape["kind"]].upper()
a = hs.answer(11.0, W, H)
check("answer names the shape on screen and its place", a[0] == kind and "showing now" in a[1] and "right" in a[1], str(a))
hs.update(10.0 + 2 * dots.FADE + dots.HOLD[1] + 0.1, page, 16.0, 1)
a = hs.answer(30.0, W, H)
check("answer still names it after it ended", hs.shape is None and a[0] == kind and "ago" in a[1], str(a))
check("all three keys are bound", {"dots_easier", "dots_harder", "dots_answer"} <= {b[2] for b in hotkeys.BINDINGS})

glfw.init()
glfw.window_hint(glfw.VISIBLE, False)
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
win = glfw.create_window(W, H + 1, "t", None, None)
glfw.make_context_current(win)
ctx = moderngl.create_context()
r = Renderer(ctx, (W, H))
r.set_keep_ratio(True)
r.upload_plain(blank)
fbo = ctx.simple_framebuffer((W, H))
fbo.use()


def match(L, R, x, y=540, h=24):
    """(how well the eyes' dots match 0..1, shift in output px) around (x, y)."""
    A, best = L[y - h:y + h, x - h:x + h], (-1.0, 0.0)
    for k in range(-100, 101):
        xs = np.arange(x - h, x + h) + k / 10
        x0 = np.floor(xs).astype(int)
        f = xs - x0
        B = R[y - h:y + h, x0] * (1 - f) + R[y - h:y + h, x0 + 1] * f
        best = max(best, (float(np.corrcoef(A.ravel(), B.ravel())[0, 1]), k / 10))
    return best


for bg, name in ((255, "white"), (30, "dark")):
    r.upload_screen(np.full((H, W, 4), bg, np.uint8).tobytes())
    for lv in range(1, N + 1):
        lo, hi, op = dots.level_values(lv)
        res, ok = [], True
        for arcsec in (lo, hi):
            px = arcsec / 60 / am
            r.set_dots(True, op, (1.0, 1.0), (960, 540, 170, px), 1)
            r.draw_scene(1.0, 1.0, 6.0, (0, 0, 1, 1), False, (1.0, 1.0), False)
            g = np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1].astype(np.float32).mean(2)
            m, s = match(g[:, :960], g[:, 960:], 480)
            m2, s2 = match(g[:, :960], g[:, 960:], 200)
            ok &= abs(-s - px) < 0.16 and m > 0.9 and s2 == 0.0
            res.append("%.2f px drawn %.1f (match %.2f)" % (px, -s, m))
        check("drawn, %s page, level %d" % (name, lv), ok, "; ".join(res))
r.set_dots(False, 0.0, (1.0, 1.0), None)
for bg, name in ((255, "white"), (30, "dark")):
    r.upload_screen(np.full((H, W, 4), bg, np.uint8).tobytes())
    r.draw_scene(1.0, 1.0, 6.0, (0, 0, 1, 1), False, (1.0, 1.0), False)
    a = np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1].astype(int)
    r.draw_frame(Settings().dots_cue, dots.CUE_RGB, dots.CUE_THICK)
    b = np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1].astype(int)
    diff = np.abs(b - a).max(axis=2)
    k = int(dots.CUE_THICK)
    want = np.zeros((H, 960), bool)          # exactly the k px border of the picture (rows 270..809)
    want[270:810] = True
    want[270 + k:810 - k, k:960 - k] = False
    ok = ((diff[:, :960] > 20) == want).all() and (diff[:, :960] == diff[:, 960:]).all() and diff[:, :960][~want].max() == 0
    check("flash on a %s page: %d px line at the edges only, same in both eyes" % (name, k), ok,
          "change %d of 255" % diff.max())
print("ALL PASS" if not fails else "FAILED: %s" % fails, flush=True)
os._exit(1 if fails else 0)
