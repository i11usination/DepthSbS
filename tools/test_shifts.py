"""Quick, picture and word shifts, no window is shown:
1. quick-shift timing: FINE sizes, fade 0.4 s, hold 1-2 s, next one within 0.3 s;
2. words found in a picture of text; picture shifts take one AI depth band of a photo;
3. the shader slots; App.update_drift on a stand-in app (every mode, photo, dots block, settings off).
"""
import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import drift  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


parts = [(100, 100, 600, 160), (100, 200, 600, 260), (1200, 700, 1700, 800), (700, 100, 1000, 300)]


def run(dr, block, secs):
    t, born = 0.0, []
    while t < secs:
        dr.update(t, block, parts, (300, 130))
        if dr.cur and dr.cur["born"] == t:
            born.append((round(t, 4), round(dr.cur["arcsec"], 6), round(dr.cur["hold"], 6), dr.cur["rect"]))
        t += 1.0 / 30
    return born


h = drift.PageDrift(62.0 / 60.0, (1920, 1080), random.Random(3), hunt=True)
b = run(h, "fine", 120)
gaps = [b[i + 1][0] - (b[i][0] + 2 * 0.4 + b[i][2]) for i in range(len(b) - 1)]
check("quick shifts: a new change every 2-3 s", 35 <= len(b) <= 75, len(b))
check("quick shifts: next change within 0.3 s", all(-0.05 < g <= 0.35 for g in gaps), (min(gaps), max(gaps)))
check("quick shifts: holds 1-2 s", all(1.0 <= x[2] <= 2.0 for x in b))
check("quick shifts: FINE sizes", all(8 - 1e-6 <= abs(x[1]) <= 40 + 1e-6 or 60 - 1e-6 <= abs(x[1]) <= 120 + 1e-6 for x in b))
rect, px = h.update(1000.0, "fine", parts, (300, 130))

# 5. words: found in a picture of text
import numpy as np  # noqa: E402
from depthsbs import hunt_extra  # noqa: E402
# text drawn as letter strokes: letters 12 px wide with 3 px gaps, 10 px between words, lines 22 px high
full = np.full((200, 800, 3), 255, np.uint8)
for y, line in ((20, "the quick brown fox"), (90, "jumps over it")):
    x = 20
    for ch in line:
        if ch == " ":
            x += 10
            continue
        full[y:y + 22, x:x + 3] = 20          # a stem
        full[y + 8:y + 11, x:x + 12] = 20     # a bar
        x += 15
small = full[::2, ::2].copy()
words = hunt_extra.find_words(small, (0, 0, 800, 200))
check("words: 7 found in two lines", len(words) == 7, words)
check("words: each one a word wide, not a letter", all(30 <= w[2] - w[0] <= 160 for w in words),
      [w[2] - w[0] for w in words])
wd = hunt_extra.WordDrift(62.0 / 60.0, (800, 200), lambda: small, random.Random(2))
picked, t = [], 0.0
while t < 30:
    wd.update(t, "fine", [(0, 0, 800, 200), (100, 0, 200, 200)], (300, 50))
    if wd.cur and wd.cur["born"] == t:
        picked.append((t, wd.cur["arcsec"], wd.cur["hold"], wd.cur["rect"]))
    t += 1.0 / 30
cut = hunt_extra.find_words(small, (100, 0, 200, 200))
check("words: none cut by the part's edge", all(w in words for w in cut), cut)
check("word shifts: picks words, FINE sizes", picked and all(p[3] in words for p in picked)
      and all(8 - 1e-6 <= abs(p[1]) <= 40 + 1e-6 or 60 - 1e-6 <= abs(p[1]) <= 120 + 1e-6 for p in picked),
      picked[:3])

# 6. pictures: a band of the AI depth inside the photo
ai = np.zeros((90, 160), np.float32)
ai[:, :80], ai[:, 80:] = 0.2, 0.8
mask = np.zeros((54, 96), np.uint8)
mask[10:40, 20:80] = 1
box = hunt_extra.media_box(mask, (1920, 1080))
check("media box from the mask", box == (400.0, 200.0, 1600.0, 800.0), box)
pd = hunt_extra.PictureDrift(62.0 / 60.0, (1920, 1080), lambda: (ai, (0.0, 0.0, 1.0, 1.0), mask), random.Random(4))
bands = set()
t = 0.0
while t < 60:
    pd.update(t, "fine", [box], (0, 0))
    if pd.cur:
        bands.add(tuple(round(v, 2) for v in pd.band))
    t += 1.0 / 30
check("picture shifts: bands at the depths in the photo", bands <= {(0.13, 0.27), (0.73, 0.87)} and len(bands) == 2, bands)

# 7. shader: third drift
try:
    import moderngl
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

    base = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), -0.75)
    same = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), -0.75, None, 0.0, None)
    check("third drift off: depth bit for bit as before", np.array_equal(base, same))
    w3 = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), -0.75, (20, 20, 60, 40), 0.3, None)
    diff = np.argwhere(w3 != base)
    check("word drift adds only inside its word", diff.size and diff[:, 0].min() >= 10 and diff[:, 0].max() < 20
          and diff[:, 1].min() >= 10 and diff[:, 1].max() < 30 and abs(w3[15, 20] - base[15, 20] - 0.3) < 0.01,
          (diff.min(axis=0), diff.max(axis=0)) if diff.size else "nothing changed")
    b3 = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), -0.75, (20, 20, 60, 40), 0.3, (0.4, 0.6))
    check("picture drift with AI off: no change", np.array_equal(b3, base))
    ep = r.depth_ease_prog
    check("all depth programs get the third drift",
          all("drift_px3" in p for p in (r.warp, r.depth_prog, ep)), [n for n in ep if n.startswith("drift")])
    q45 = depth((100, 100, 300, 200), 0.5, False, (400, 200, 600, 340), -0.75, None, 0.0, None,
                (20, 20, 60, 40), 0.3, (500, 20, 560, 40), -0.2)
    diff = np.argwhere(q45 != base)
    check("quick shifts (slots 4, 5) add only inside their parts",
          diff.size and abs(q45[15, 20] - base[15, 20] - 0.3) < 0.01 and abs(q45[15, 260] - base[15, 260] + 0.2) < 0.01
          and all((10 <= y < 20 and (10 <= x < 30 or 250 <= x < 280)) for y, x in diff),
          (diff.min(axis=0), diff.max(axis=0)) if diff.size else "nothing changed")
    check("all depth programs get the quick shifts",
          all("drift_px4" in p and "drift_px5" in p for p in (r.warp, r.depth_prog, ep)))
except Exception:
    import traceback
    traceback.print_exc()
    FAILS.append("shader checks crashed")

# 8. update_drift logic (App.update_drift on a stand-in app, no window)
import types  # noqa: E402
from depthsbs import main as M  # noqa: E402
from depthsbs.drift import PageDrift  # noqa: E402


def fake_app(block, quick=True, extra="auto", media=False, cycle="fixed"):
    f = types.SimpleNamespace()
    f.W, f.H = 1920, 1080
    f.s = types.SimpleNamespace(drift=True, auto_mode=True, drift_sides=True, auto_cycle=cycle,
                                ai_scope="media")
    f.auto = types.SimpleNamespace(block=block)
    f.tt = None
    f.typing = types.SimpleNamespace(caret=None)
    f.cursor_xy = (300, 130)
    f.layout = types.SimpleNamespace(parts=[(100, 100 + 60 * i, 600, 150 + 60 * i) for i in range(8)],
                                     side_parts=[(1300, 100 + 60 * i, 1800, 150 + 60 * i) for i in range(8)])
    apx = 62.0 / 60.0
    f.drift = PageDrift(apx, (1920, 1080), random.Random(1))
    f.drift_side = PageDrift(apx, (1920, 1080), random.Random(2), sides=True)
    f.quick_on = quick
    f.quick = PageDrift(apx, (1920, 1080), random.Random(3), hunt=True) if quick else None
    f.quick_side = PageDrift(apx, (1920, 1080), random.Random(4), sides=True, hunt=True) if quick else None
    f.quick_now = (None, 0.0, None, 0.0)
    f.drift_now = (None, 0.0, False, None, 0.0)
    f.drift3_now = (None, 0.0, None)
    mk = np.zeros((54, 96), np.uint8)
    if media:
        mk[10:40, 20:80] = 1
    f._hunt_ai = lambda: (ai, (0.0, 0.0, 1.0, 1.0), mk)
    f.small = np.full((540, 960, 3), 255, np.uint8)
    for i in range(8):        # a word or two in each part (letter strokes as above)
        for wx in (60, 130, 200):
            for k in range(4):
                f.small[55 + 30 * i:66 + 30 * i, wx + 4 * k:wx + 4 * k + 2] = 20
    f.pic_drift = hunt_extra.PictureDrift(apx, (1920, 1080), f._hunt_ai, random.Random(5)) if extra in ("pictures", "auto") else None
    f.word_drift = hunt_extra.WordDrift(apx, (1920, 1080), lambda: f.small, random.Random(6)) if extra in ("words", "auto") else None
    f.drift3 = f.pic_drift or f.word_drift
    sent = []
    f.r = types.SimpleNamespace(set_drift=lambda *a: sent.append(a))
    f._reset_shifts = types.MethodType(M.App._reset_shifts, f)
    return f, sent


def play(f, sent, secs=90):
    t = 0.0
    while t < secs:
        M.App.update_drift(f, t)
        t += 1.0 / 30
    return sent


for block in ("heavy", "sparse", "ai_all", "fine"):
    f, sent = fake_app(block)
    play(f, sent)
    slow = sum(1 for a in sent if a[1] or a[4])
    q = [a for a in sent if a[9] or a[11]]
    words = [a for a in sent if a[6]]
    qmax = max(abs(a[9]) for a in q) if q else 0
    if block == "fine":
        check("FINE: slow drifts replaced by quick shifts", slow == 0 and q, slow)
    else:
        check("%s: slow drifts still run" % block, slow > 0)
    check("%s: quick shifts run, FINE-sized" % block, q and qmax <= 120 / 60.0 / (62 / 60.0) + 1e-6, qmax)
    check("%s: word shifts run (no picture on screen)" % block, words and all(a[7] is None for a in words))
    def meet(r1, r2):
        return r1 and r2 and not (r1[2] <= r2[0] or r1[0] >= r2[2] or r1[3] <= r2[1] or r1[1] >= r2[3])
    over = [a for a in sent if meet(a[8], a[10]) or (a[7] is None and (meet(a[5], a[8]) or meet(a[5], a[10])))]
    check("%s: no two shifts in the same place" % block, not over, over[:1])
f, sent = fake_app("fine", media=True)
play(f, sent)
check("photo on screen: picture shifts (with a depth band)", any(a[6] and a[7] for a in sent))
f, sent = fake_app("dots")
play(f, sent)
check("dots block: no quick, picture or word shifts", not any(a[6] or a[9] or a[11] for a in sent))
f, sent = fake_app("fine", quick=False, extra="")
f.drift3 = None
play(f, sent)
check("settings off: no shifts, slow drifts in FINE",
      not any(a[6] or a[9] or a[11] for a in sent) and any(a[1] for a in sent))

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
