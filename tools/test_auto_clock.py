"""Auto mode's clock: does watching a film count, and does a still screen not count?

Off-screen: synthetic half-size frames on a fake clock. With --live SECONDS it also reads the
real screen passively (dxcam; nothing is drawn, nothing moves) and reports how much of that time
counts as "playing". Usage: python tools/test_auto_clock.py [--live 60]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs.auto import AutoTrainer, MotionWatch, is_active  # noqa: E402

H, W = 540, 960
rng = np.random.default_rng(1)
fails = []


def check(name, ok, detail=""):
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        fails.append(name)


def run(make_frame, seconds, fps=14.0):
    """Feed frames for `seconds` of fake time; return the share of time 'playing'."""
    mw = MotionWatch()
    t, on, n = 1000.0, 0, 0
    while t < 1000.0 + seconds:
        mw.feed(make_frame(t), t)
        if t > 1000.0 + MotionWatch.HOLD_S:          # judge after the first hold window
            on += mw.playing(t)
            n += 1
        t += 1.0 / fps
    return on / max(1, n)


desk = (rng.random((H, W, 3)) * 255).astype(np.uint8)
desk[:] = 235                                            # plain light desktop
desk[100:110, 100:600] = 40                              # some text-ish lines
check("still screen doesn't count", run(lambda t: desk, 120) == 0.0)


def clock(t):                                            # a ticking clock: small area changes
    f = desk.copy()
    f[520:535, 880:950] = int(t) % 10 * 20
    return f


check("ticking clock doesn't count", run(clock, 120) == 0.0)


def caret(t):
    f = desk.copy()
    if int(t * 2) % 2:
        f[300:312, 400:401] = 0
    return f


check("blinking caret doesn't count", run(caret, 120) == 0.0)


_film_cache = {}


def dark_film(t):                                        # fullscreen, very dark, slow, letterboxed
    k = int(t * 4)                                       # re-grained every 1/4 s
    if k not in _film_cache:
        if len(_film_cache) > 8:
            _film_cache.clear()
        f = np.zeros((H, W, 3), np.uint8)
        scene = 8 + (np.random.default_rng(k).random((H - 140, W)) * 6).astype(np.uint8)
        f[70:H - 70] = scene[..., None]                  # values 8..14
        _film_cache[k] = f
    return _film_cache[k]


check("dark letterboxed film counts", run(dark_film, 120) == 1.0)


def windowed_talk(t):                # film in a ~900x500 px window, only a face moves a little,
    f = desk.copy()                  # with the faint grain every real video has (+-2 levels)
    grain = np.random.default_rng(int(t * 24)).integers(0, 5, (250, 450), dtype=np.uint8)
    f[150:400, 250:700] = (88 + grain)[..., None]
    x = 400 + int(10 * np.sin(t))
    f[200:330, x:x + 90] = 160
    return f


def clean_cartoon(t):                # worst case: a flat cartoon in a small window, no grain,
    f = desk.copy()                  # only a 260x180 px character sliding a little
    f[150:400, 250:700] = 90
    x = 400 + int(10 * np.sin(t))
    f[200:330, x:x + 90] = 160
    return f


share = run(windowed_talk, 120)
check("film in a window, little motion, counts", share == 1.0, "%.0f%%" % (share * 100))
share = run(clean_cartoon, 120)
print("INFO  flat cartoon in a small window, tiny motion: counted %.0f%% (input within 2 min counts anyway)"
      % (share * 100))


def still_shot(t):                                       # 20 s motionless shot between moving ones
    if 1060 <= t < 1080:
        return dark_film(1060.0)
    return dark_film(t)


check("20 s still shot inside a film still counts", run(still_shot, 120) == 1.0)

# rules on input and the 3-hour stop
check("input 1 min ago counts", is_active(60, False))
check("no input 5 min, nothing playing: stops", not is_active(300, False))
check("no input 2 h, film playing: counts", is_active(7200, True))
check("no input 3.5 h, film playing: stops (asleep)", not is_active(12600, True))

# a whole block: 20 real minutes of a film with no input ends the block on time
at = AutoTrainer(load=False)
at.media_frac = 0.9
at.start(1.0, 20)
first = at.block
mw = MotionWatch()
t, switched_at = 0.0, None
while t < 25 * 60:
    mw.feed(dark_film(t), t)
    _, flash = at.update(0.05, is_active(t + 300, mw.playing(t)), 0.9, 20)
    if flash and switched_at is None:
        switched_at = t
    t += 0.05
check("20-minute block ends after 20 real minutes of film", switched_at is not None and abs(switched_at - 1200) < 2,
      "block %s -> %s at %.0f s" % (first, at.block, switched_at or -1))

if "--live" in sys.argv:
    secs = float(sys.argv[sys.argv.index("--live") + 1])
    from depthsbs import winapi
    winapi.set_dpi_aware()
    import dxcam
    cam = dxcam.create(output_color="BGRA")
    mw = MotionWatch()
    t0 = time.perf_counter()
    on = n = 0
    last = None
    while time.perf_counter() - t0 < secs:
        f = cam.grab()
        now = time.perf_counter()
        if f is not None:
            last = f
            sm = f[0::2, 0::2, 2::-1].copy()
            mw.feed(sm, now)
        if now - t0 > 5:
            on += mw.playing(now)
            n += 1
        time.sleep(1 / 14)
    share = on / max(1, n)
    print("LIVE  real screen for %.0f s: counted as playing %.0f%% of the time" % (secs, share * 100))
    del cam

print("ALL PASS" if not fails else "FAILED: %s" % fails)
os._exit(1 if fails else 0)
