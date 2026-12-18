"""Tilt training and view switching (tilt.py). Hidden window only: safe while the app runs;
never touches settings.json, auto_state.json or tilt_state.json.
1. schedule  2. calibration with a pretend person  3. drawing: level = as before, tilted = the same
picture with each half moved up/down, pointer and messages too  4. the app's own steps, no window.
Usage: python tools/test_tilt.py [out.png]"""
import os
import random
import sys
import tempfile

import glfw
import moderngl
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs import hud, tilt  # noqa: E402
from depthsbs import main as m  # noqa: E402
from depthsbs.renderer import Renderer  # noqa: E402

W, H = 1920, 1080
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", name, info)


# ---- 1. schedule: one whole 20 min block, all modes
tmp = os.path.join(tempfile.mkdtemp(), "tilt.json")
MAX = {"parallel_cw": 5.0, "parallel_ccw": 4.0, "cross_cw": 8.0, "cross_ccw": 10.0}


def run_block(tt, block, minutes=20.0, dt=0.05):
    rows, msgs, t = [], [], 0.0
    while t < minutes * 60:
        par, msg = tt.update(dt, block, t, minutes * 60)
        rows.append((t, par, tt.angle))
        if msg:
            msgs.append((round(t), msg))
        t += dt
    return rows, msgs


tt = tilt.TiltTrainer(persist=False)
tt.max = dict(MAX)
rows, msgs = run_block(tt, "heavy")
at = lambda s: min(rows, key=lambda r: abs(r[0] - s))
check("parallel first half, cross second", at(599)[1] and not at(601)[1])
got = [round(at(s)[2], 2) for s in (200, 500, 800, 1100)]
check("each quarter runs at 90% of its own max", got == [4.5, -3.6, 7.2, -9.0], got)
sw = [abs(a[2]) for a, b in zip(rows, rows[1:]) if a[1] != b[1]] + [abs(rows[-1][2])]
check("level when the view changes and at the end", max(sw) == 0.0, sw)
check("never jumps", max(abs(b[2] - a[2]) for a, b in zip(rows, rows[1:])) <= 0.6 * 0.05 + 1e-9)
hold = [sum(1 for r in rows if a <= r[0] < a + 300 and abs(abs(r[2]) - g) < 0.01) * 0.05 / 60
        for a, g in ((0, 4.5), (300, 3.6), (600, 7.2), (900, 9.0))]
check("minutes held at the training angle per quarter", min(hold) > 3.0, [round(h, 1) for h in hold])
print("     messages:", msgs)
for b in ("dots",):
    r2, _ = run_block(tt, b)
    check(b + " stays level", max(abs(r[2]) for r in r2) == 0.0)
txt = tilt.TiltTrainer(persist=False).update(0.01, "dots", 4.8 * 60, 1200.0)[1]
check("dots say when the tilt is back", txt[1] == "DOTS stays level, tilt is back in 16 min", txt)
check("FINE tilts exactly like HEAVY", run_block(tt, "fine")[0] == run_block(tt, "heavy")[0]
      and max(abs(r[2]) for r in run_block(tt, "fine")[0]) > 0.0)
check("fine still does both views", {r[1] for r in run_block(tt, "fine")[0]} == {True, False})
tt.on = False
check("switched off: level", max(abs(r[2]) for r in run_block(tt, "heavy")[0]) == 0.0)
t0 = tilt.TiltTrainer(persist=False)
check("never measured: level, not a guess", max(abs(r[2]) for r in run_block(t0, "heavy")[0]) == 0.0)


# ---- 2. calibration: a pretend person who splits near a true angle, and presses far too early twice
def user(tt, true, rng, early=(), dt=1 / 60):
    """Runs a calibration; returns (results, seconds)."""
    cal, out, t, n, limit = tt.cal, [], 0.0, 0, None
    while tt.cal and t < 3600:
        cal.update(dt)
        t += dt
        if cal.phase in ("rest", "ready"):
            limit = None
            a = len(cal.got[1]) + len(cal.got[-1])
            if cal.phase == "ready" and cal.angle != 0.0:
                return "asked while not level", t
            if cal.press() is not None or len(cal.got[1]) + len(cal.got[-1]) != a:
                return "counted a press while level", t
            continue
        if limit is None:
            n += 1
            limit = 0.5 if n in early else true[tilt.key_of(cal.parallel, cal.way)] + rng.gauss(0, 0.15)
        if abs(cal.angle) >= limit:
            done = cal.press()
            if done:
                out.append(tt.finish_view(done))
                if done["last"]:
                    tt.stop_cal()
    return out, t


for seed in range(5):
    tc = tilt.TiltTrainer(persist=True, path=tmp)
    tc.start_cal(seed % 2 == 0, random.Random(seed))
    out, secs = user(tc, MAX, random.Random(100 + seed), early=(4, 9, 15))
    err = {k: round(tc.max[k] - v, 2) for k, v in MAX.items()}
    check("calibration %d: max found although 3 presses were far too early" % seed,
          max(abs(v) for v in err.values()) < 0.25, "%s  %.1f min" % (err, secs / 60))
check("saved and read back", tilt.TiltTrainer(path=tmp).max == {k: round(v, 2) for k, v in tc.max.items()})
check("every press kept in the history", all(len(h["presses"]) == tilt.PRESSES for h in tc.history) and len(tc.history) == 20)
tc.start_cal(True)
end = None
for _ in range(60 * 600):
    end = tc.cal.update(1 / 60)
    if end == "stop":
        break
check("nobody says it is one picture: stops by itself", end == "stop" and tc.cal.phase == "ready")
tc.start_cal(True)
for _ in range(60 * 600):
    end = tc.cal.update(1 / 60)
    if tc.cal.phase == "ready":
        tc.cal.press()
    if end == "stop":
        break
check("nobody says it splits: stops by itself", end == "stop" and tc.cal.missed == 2)
firsts = {tilt.Calibration(True, random.Random(i)).way for i in range(10)}
check("neither direction always goes first", firsts == {1, -1})
check("one early press in ten doesn't move the max", abs(tilt.robust_max([4.6, 4.5, 4.7, 1.0, 4.4, 4.6, 4.5, 4.8, 4.5, 4.6])[0] - 4.58) < 0.01)

# ---- 3. drawing
rng = np.random.default_rng(3)
img = np.repeat(np.repeat(rng.integers(0, 255, (H // 4, W // 4, 3), np.uint8), 4, 0), 4, 1)
bgra = np.dstack([img, np.full((H, W), 255, np.uint8)])
glfw.init()
for k, v in ((glfw.VISIBLE, False), (glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3),
             (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)):
    glfw.window_hint(k, v)
win = glfw.create_window(W, H + 1, "t", None, None)
glfw.make_context_current(win)
ctx = moderngl.create_context()
r = Renderer(ctx, (W, H))
r.upload_screen(bgra.tobytes())
lay = np.zeros((H // 2, W // 2), np.float32)
lay[100:400, 200:700] = 2.0
r.upload_layout(lay)
r.upload_flash(hud.render_flash("CROSS  3 of 10", "anticlockwise: press SPACE when it splits   (Esc stops)"))
cur = np.zeros((32, 32, 4), np.uint8)
cur[4:28, 4:20] = (255, 0, 0, 255)
r.upload_cursor(cur)
fbo = ctx.simple_framebuffer((W, H + 1), 3)
fbo.use()


def frame(deg, vs, clean, times=1):
    r.set_tilt(tilt.tilt_px(deg, W // 2))
    r.clean = clean
    ctx.viewport = (0, 1, W, H)
    for _ in range(times):                  # 4+ whole pictures in a row: drawn straight when level
        r.screen_same = False
        r.prepare_scene(vs, 3.0, 0.0, (0, 0, 1, 1), False, (1.0, 1.0), 0.0)
        r.present_scene()
    r.draw_sprite(r.cursor_tex, 700, 500, 32, 32, 2.0, vs)
    fw, fh = r.flash_size
    r.draw_sprite(r.flash_tex, (W - fw * 2) // 2, H // 2 - fh, fw * 2, fh / r.yscale, 1.0, vs, 0.95)
    r.draw_lens((600, 700, 600, 30), (800, 730, 801, 750), 1.0, 1.0, vs, 1.0)
    r.draw_frame(0.5, (1.0, 1.0, 1.0), 3.0)
    return np.frombuffer(fbo.read(viewport=(0, 1, W, H), components=3), np.uint8).reshape(H, W, 3)[::-1]


def moved(a, dy):
    out = np.zeros_like(a)
    if dy >= 0:
        out[dy:] = a[:H - dy] if dy else a
    else:
        out[:dy] = a[-dy:]
    return out


for clean in (True, False):
    for vs in (1.0, -1.0):
        for times in (1, 6):
            base = frame(0.0, vs, clean, times).copy()
            for deg in (4.5, -3.6, 20.0, 0.06):
                f = frame(deg, vs, clean, times)
                a, b = r.tilt_y
                want = np.hstack([moved(base[:, :W // 2], a), moved(base[:, W // 2:], b)])
                d = int(np.abs(f.astype(int) - want).max())
                if d:
                    check("tilt %.2f only moves the halves (clean %s, view %+d)" % (deg, clean, vs), False, d)
            again = frame(0.0, vs, clean, times)
            check("level again = exactly as before (clean %s, view %+d, x%d)" % (clean, vs, times),
                  np.array_equal(again, base))
check("clockwise: left half up, right half down", (r.set_tilt(10), r.tilt_y)[1] == (-5, 5))
if len(sys.argv) > 1:
    m.save_png(sys.argv[1], frame(12.0, 1.0, True).copy())

# the eye drawing: in the middle of each half, pupils turned in for cross and out for parallel
pics = {}
for par in (True, False):
    e = hud.render_eyes(par)
    half = e.shape[1] // 2
    blue = (e[..., 2].astype(int) - e[..., 0]) > 100
    lx, rx = np.nonzero(blue[:, :half])[1].mean(), np.nonzero(blue[:, half:])[1].mean() + half
    pics[par] = (lx, rx)
    check("eyes mirrored (parallel %s)" % par, abs(lx + rx - e.shape[1]) < 2.0, (round(lx), round(rx)))
    check("eyes clear outside, solid inside", e[0, 0, 3] == 0 and e[e.shape[0] // 2, int(lx), 3] == 255)
check("cross = in, parallel = out", pics[False][0] > pics[True][0] + 100 and pics[False][1] < pics[True][1] - 100)
for par in (True, False):
    r.upload_eyes(hud.render_eyes(par))
    plain = frame(0.0, 1.0, True).copy()
    ew, eh = r.eyes_size
    r.draw_sprite(r.eyes_tex, (W - ew * 2) // 2, (H - eh / r.yscale) / 2, ew * 2, eh / r.yscale, 0.0, 1.0, 0.85)
    f = np.frombuffer(fbo.read(viewport=(0, 1, W, H), components=3), np.uint8).reshape(H, W, 3)[::-1]
    yy, xx = np.nonzero(np.abs(f.astype(int) - plain).max(axis=2) > 30)
    for x0 in (0, W // 2):
        s = (xx >= x0) & (xx < x0 + W // 2)
        mid = ((xx[s].min() + xx[s].max()) / 2 - x0, (yy[s].min() + yy[s].max()) / 2)
        check("eyes in the middle of the half", abs(mid[0] - W / 4) < 8 and abs(mid[1] - H / 2) < 8, mid)
    if len(sys.argv) > 1:
        m.save_png(sys.argv[1].replace(".png", "_eyes_%s.png" % ("parallel" if par else "cross")), f.copy())

# ---- 4. the app's own steps (no window of its own, no files)
for over in ({"auto_views": True, "tilt_train": True, "view_eyes": True, "view_messages": True}, {}):
    app = m.App(test_seconds=1, overrides=dict(over, auto_mode=True, auto_cycle="fixed", drift=True))
    app.r, said = r, []
    app.flash = lambda title, detail="", seconds=1.5: said.append((title, detail))
    app.send_settings = lambda: None
    keys = []

    class K:
        set_cal = staticmethod(keys.append)
        set_active = staticmethod(lambda on: None)
    app.hotkeys = K
    if not over:
        app.tick_auto(0.0, 0.01)
        check("default settings: no eye drawing", app.view_eyes(1.0) == 0.0)
        check("default settings: no tilt, view stays your own", app.tt is None and app.s.parallel == app.own_parallel)
        was = app.s.parallel
        app.command("view")
        check("default settings: Ctrl+Alt+P still switches the view by hand", app.s.parallel is not was)
        continue
    app.tt.max = dict(MAX)
    own = app.own_parallel
    app.auto.elapsed, block = 700.0, app.auto.block
    app.tick_auto(0.0, 0.01)
    check("auto shows cross in the second half", app.s.parallel is False, said[-1])
    vis = [app.view_eyes(100.0 + i / 10) for i in range(80)]
    check("eyes for 5 s, then gone", min(vis[:46]) == 0.85 and max(vis[51:]) == 0.0 and app.eyes_view is False)
    app.s.parallel = True
    app.auto.elapsed = 480.0
    check("after a pause: says auto waited", app.resume_text().endswith("12 min left"), app.resume_text())
    app.auto.elapsed = 700.0
    check("eyes again at the next change", app.view_eyes(200.0) > 0.8 and app.eyes_view is True)
    app.s.parallel = False
    app.command("view")
    check("Ctrl+Alt+P is locked while auto switches", app.s.parallel is False, said[-1][0])
    app.command("tilt")
    app.tick_auto(0.0, 0.01)
    check("Ctrl+Alt+R switches tilt off", not app.tt.on and app.tt.angle == 0.0, said[-1])
    app.command("tilt")
    gain, hours = app.s.depth_gain, dict(app.auto.days)
    e0 = app.auto.elapsed
    app.command("cal")
    for _ in range(60 * 5):
        app.tick_auto(0.0, 1 / 60)
    check("waits, level, until you say it is one picture", app.tt.angle == 0.0 and app.tt.cal.phase == "ready", said[-1])
    app.command("cal_press")
    for _ in range(60 * 5):
        app.tick_auto(0.0, 1 / 60)
    check("measuring: SPACE taken, plain depth, starts in the view showing",
          keys == [True] and app.s.depth_gain == 1.0 and app.s.parallel is False and abs(app.tt.angle) > 0.3, said[-1])
    check("measuring: the block and hours wait", app.auto.elapsed == e0)
    app.command("cal_press")
    check("one press recorded", sum(len(v) for v in app.tt.cal.got.values()) == 1)
    app.command("cal_stop")
    app.tick_auto(0.0, 0.01)
    check("Esc: SPACE given back, old max kept, message not covered",
          keys[-1] is False and app.tt.cal is None and app.tt.max == MAX, said[-1])
    check("the unfinished presses are kept, no max made from them",
          [h.get("unfinished") for h in app.tt.history] == [True] and len(app.tt.history[0]["presses"]) == 1)
    app.command("cal")
    rng2 = random.Random(1)
    for _ in range(60 * 3600):
        app.tick_auto(0.0, 1 / 60)
        c = app.tt.cal
        if c is None:
            break
        if c.phase == "ready":
            app.command("cal_press")
        if c.phase == "rise" and abs(c.angle) >= 6.0 + rng2.gauss(0, 0.1):
            app.command("cal_press")
    check("a whole measurement through the app", all(abs(v - 6.0) < 0.2 for v in app.tt.max.values()), said[-1])
    app.tick_auto(0.0, 0.01)
    check("back in the same block", app.auto.block == block)
    app.command("auto")
    check("auto off: your own view is back", app.s.parallel == own)

# ---- 5. SPACE / Esc are taken only while measuring (checked with F23 / F24: your keys stay free)
import ctypes  # noqa: E402
import time  # noqa: E402
from depthsbs import hotkeys as hk  # noqa: E402
hk.BINDINGS[:] = []
hk.CAL_KEYS = {201: (0x86, "cal_press"), 202: (0x87, "cal_stop")}
u = ctypes.windll.user32


def free():
    """Can another program have the key now?"""
    got = u.RegisterHotKey(None, 1, hk.MOD_NOREPEAT, 0x86)
    if got:
        u.UnregisterHotKey(None, 1)
    return bool(got)


th = hk.Hotkeys()
th.start()
time.sleep(0.3)
a = free()
th.set_cal(True)
time.sleep(0.2)
b = free()
u.PostThreadMessageW(th.tid, hk.WM_HOTKEY, 201, 0)
time.sleep(0.2)
q = [] if th.q.empty() else [th.q.get()]
th.set_cal(False)
time.sleep(0.2)
check("the calibration keys are taken, heard and given back", (a, b, q, free()) == (True, False, ["cal_press"], True),
      (a, b, q))
th.stop()
print("ALL PASS" if ok else "FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)
