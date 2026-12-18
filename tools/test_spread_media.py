"""test_spread_media: test_together with a photo on screen (a stand-in AI map and media mask)
and the full-size word copy. Spread picture patches must not land on parts other shifts hold
(a zip test had 105 of 117 spread shifts cut short the next frame)."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PKG", ROOT))
import numpy as np  # noqa: E402

from depthsbs import main as M  # noqa: E402
from depthsbs.auto import BLOCKS  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


MAIN = dict(max_fps=0, ai_fade_video=False, ai_keep_sizes=8, auto_cycle="fixed", drift=True, deep_local=True,
            layer_fade_s=0.5, even_text=True, media_guard=True, scroll_follow=True, soft_switch=True,
            ai_pipeline=True, drift_sides=True, quick_shifts=True, hunt_extra="auto", auto_views=True,
            tilt_train=True, page_read=True, page_lift=True, shift_spread=6, picture_bigger=True, auto_mode=True)
from depthsbs.config import Settings  # noqa: E402
DEF = Settings()
for k in ("quick_shifts", "hunt_extra", "page_read", "page_lift", "shift_spread", "picture_bigger"):
    check("default %s=%s" % (k, MAIN[k]), getattr(DEF, k) == MAIN[k], getattr(DEF, k))
check("default word_clear=False", DEF.word_clear is False)

app = M.App(test_seconds=1, overrides=dict(MAIN))
drifts, tilts, said, spreads = [], [], [], []
app.r = types.SimpleNamespace(set_drift=lambda *a: drifts.append(a), set_tilt=lambda px: tilts.append(px),
                              set_spread=lambda sp: spreads.append(list(sp)),
                              **{k: (lambda *a, **kw: None) for k in ("set_depth", "upload_mask", "set_ai", "set_view")})
app.flash = lambda title, detail="", seconds=1.5: said.append(title)
app.send_settings = lambda: None
app.layout = types.SimpleNamespace(parts=[(100, 100 + 60 * i, 900, 150 + 60 * i) for i in range(10)] + [(90, 90, 910, 360), (90, 390, 910, 700)])
app.layout.side_parts = [(1200, 100 + 60 * i, 1800, 150 + 60 * i) for i in range(10)]
small = np.full((540, 960, 3), 255, np.uint8)
for i in range(10):
    for wx in (60, 140, 220, 300):
        for k in range(4):
            small[55 + 30 * i:66 + 30 * i, wx + 4 * k:wx + 4 * k + 2] = 20
    for wx in (620, 700, 780, 860):          # words in the side parts too
        for k in range(4):
            small[55 + 30 * i:66 + 30 * i, wx + 4 * k:wx + 4 * k + 2] = 20
app.small = small
full = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
req = {}
def _rq(rect, n):
    if req:
        return False
    l, t, r, b = (int(v) for v in rect)
    req["x"] = ((l, t, r, b), full[max(0, t):b, max(0, l):r].copy())
    return True
def _fr(n):
    return req.pop("x", None)
app.r.request_region = _rq
app.r.fetch_region = _fr
app.r.region_req = None
app.prof = {"n": 0}
app.typing = types.SimpleNamespace(caret=None, enabled=True)
app.cursor_xy = (300, 130)
app.analyzer = M.AnalysisState()
app.media_frac = 0.0
_mask = np.zeros((270, 480), np.float32); _mask[25:175, 250:450] = 1.0
_ai = np.random.default_rng(1).random((270, 480)).astype(np.float32)
app._hunt_ai = lambda: (_ai, (0.0, 0.0, 1.0, 1.0), _mask)
app.pic_drift.get_ai = app._hunt_ai
for _d in app.spread: _d.get_ai = app._hunt_ai
app.layout.parts = app.layout.parts + [(1000, 100, 1800, 700)]
app.layout.side_parts = []
app.last_new_frame = 0.0
check("word shifts at FINE sizes (word_clear off)", not any(d.clear for d in [app.word_drift, *app.spread]) and len(app.spread) == 6)
check("picture shifts bigger", app.pic_drift.pic_big and all(d.pic_big for d in app.spread))
gw0 = 0
check("tilt trainer built", app.tt is not None and app.tt.tilt)
if app.tt is not None:
    app.tt.max = {"parallel_cw": 6.0, "parallel_ccw": 6.0, "cross_cw": 6.0, "cross_ccw": 6.0}


def overlaps(a, b):
    return a and b and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


errors = []
for block in [b for b in BLOCKS if b != "dots"] + ["dots"]:
    if block == "dots":
        app.command("dots")
    else:
        app.auto.block, app.auto.elapsed = block, 0.0
    drifts.clear()
    spreads.clear()
    t = 300.0 * (list(BLOCKS).index(block) + 1)   # (time runs on across blocks)
    crash, clash, quick_seen, slow_seen = None, 0, 0, 0
    sp_most, sp_seen, sp_near, sp_close = 0, 0, 0, 0
    sp_rects = set()
    try:
        for step in range(int(120 * 20)):          # 2 minutes at 20 steps a second
            app.tick_auto(t, 0.05)
            app.prof['n'] += 1
            app._word_pixels_poll(app.prof['n'])
            app.update_drift(t)
            if app.tt is not None:
                tilts.append(app.tt.angle)
            t += 0.05
            if drifts:
                d = drifts[-1]
                slow = [d[0], d[3]] if len(d) > 3 else [d[0]]
                quick = [d[8], d[10]] if len(d) > 10 else []
                third = [d[5]] if len(d) > 5 else []
                quick_seen += any(q is not None for q in quick)
                slow_seen += any(q is not None for q in slow)
                sp = [x[0] for x in (spreads[-1] if spreads else [])]
                sp_most = max(sp_most, len(sp))
                sp_seen += bool(sp)
                for x in sp:
                    if x not in sp_rects:
                        sp_rects.add(x)
                        cx, cy = (x[0] + x[2]) / 2, (x[1] + x[3]) / 2
                        sp_near += abs(cx - app.cursor_xy[0]) + abs(cy - app.cursor_xy[1]) < 350
                cs = [((x[0] + x[2]) / 2, (x[1] + x[3]) / 2) for x in sp]
                sp_close += any(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 300 for i, a in enumerate(cs) for b in cs[i + 1:])
                live = [x for x in slow + quick + third + sp if x]
                clash += any(overlaps(a, b) for i, a in enumerate(live) for b in live[i + 1:])
    except Exception as e:      # noqa: BLE001
        crash = repr(e)
    name = BLOCKS.get(app.auto.block, {}).get("label", app.auto.block)
    check("%s: runs 2 minutes with everything on" % block, crash is None, crash)
    check("%s: no two changes on the same part" % block, clash == 0, clash)
    if block == "dots":
        check("dots: no shifts at all", quick_seen == 0 and sp_seen == 0, (quick_seen, sp_seen))
    else:
        check("%s: spread shifts run, several at once" % block, sp_most >= 4, sp_most)
        check("%s: spread shifts not tied to the mouse" % block,
              sp_rects and sp_near / len(sp_rects) < 0.5, (sp_near, len(sp_rects)))   # (the photo leaves fewer places)
        check("%s: spread shifts keep apart" % block, sp_close == 0, sp_close)
        gw = sum(getattr(d, "gave_way", 0) for d in app.spread); st_ = sum(getattr(d, "started", 0) for d in app.spread)
        print("   %s: spread started %d, cut short %d" % (block, st_, gw))
        check("%s: spread shifts on a photo are rarely cut short" % block, gw < 0.3 * max(1, st_), (gw, st_))
    if block == "dots":
        pass
    else:
        check("%s: quick shifts run" % block, quick_seen > 0, quick_seen)
        if block == "fine":
            check("fine: slow drifts replaced by quick shifts", slow_seen == 0, slow_seen)
    if block == "dots":       # by design (tilt.LEVEL_BLOCKS): the dots stay level
        check("dots: stays level", not any(abs(a) > 0.5 for a in tilts), tilts[-3:])
    else:
        check("%s: tilt is applied" % block, any(abs(a) > 0.5 for a in tilts), tilts[-3:])
    tilts.clear()

# measuring the tilt: every shift stops
if app.tt is not None:
    app.command("dots")       # leave dots
    app.auto.block = "fine"
    app.tt.cal = True
    drifts.clear()
    app.update_drift(500.0)
    d = drifts[-1] if drifts else (None,)
    check("measuring tilt: all shifts stop", all(x is None for x in d[0::2][:1]) and app.quick_now[0] is None
          and spreads and spreads[-1] == [], (d[:1], app.quick_now[:1], spreads[-1:]))
    app.tt.cal = False

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
