"""Does the photo/video finder leave text alone and find whole pictures? (Off-screen, no model.)
Usage: python tools/test_media.py   Prints PASS/FAIL per case."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depthsbs.media import MediaFinder  # noqa: E402
from test_edges import load_photo, photos, text_layer  # noqa: E402

H, W = 1080, 1920
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name, info, flush=True)


def half(a):
    a = a.astype(np.uint16)
    return ((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) // 4).astype(np.uint8)


def run(frames, dt=0.28, fast=False):
    f = MediaFinder(fast=fast)
    return [f.find(half(x), i * dt) for i, x in enumerate(frames)], f


rng = np.random.default_rng(2)
ph = load_photo(photos(4)[0])
bright = np.clip(ph.astype(np.int16) + 20, 0, 255).astype(np.uint8)
for paper, ink, name in ((250, 20, "white page"), (30, 220, "dark page")):
    page = np.full((H, W, 3), paper, np.uint8)
    text_layer(rng, 0, 0, W, H, 30, ink, page)
    page = np.clip(page + 0, 0, 255).astype(np.uint8)
    (m,), _ = run([page])
    check("%s full of text: no photo" % name, not m.any(), "%.1f%%" % (100 * m.mean()))
    both = page.copy()
    both[300:800, 700:1500] = paper
    both[320:780, 720:1480] = bright[300:760, 500:1260]
    (m,), f = run([both])
    r = f.rects[0] if f.rects else None
    ok = len(f.rects) == 1 and all(abs(a - b) <= 1 for a, b in zip(r, (360, 160, 740, 390)))
    check("%s with a photo: exactly the photo, to the pixel" % name, ok, str(f.rects))
    ms, _ = run([np.roll(page, -9 * i, 0) for i in range(25)])
    check("%s scrolling for 7 s: no photo" % name, not any(x.any() for x in ms))
film = [np.clip(np.roll(bright, 6 * i, 1) + rng.normal(0, 3, (H, W, 1)), 0, 255).astype(np.uint8) for i in range(6)]
dark = [(np.roll(bright, 6 * i, 1) * 0.04 + rng.random((H, W, 1)) * 2).astype(np.uint8) for i in range(20)]
for x in film + dark:
    x[:140] = x[940:] = 0
ms, _ = run(film + dark)
cov = [x[72:468].mean() for x in ms]
check("film stays whole from a bright into a dark scene", min(cov) > 0.95, "least %.0f%%" % (100 * min(cov)))
ms, _ = run(film + [np.full((H, W, 3), 250, np.uint8)] * 24)
check("video closed, empty page: area gone within ~6 s", not ms[-1].any())
# fast_finder must find exactly the same areas, look by look
for name, frames in (("page with a photo", [both, both]), ("film into a dark scene", film + dark),
                     ("scrolling page", [np.roll(page, -9 * i, 0) for i in range(8)])):
    res = []
    for fast in (False, True):
        f = MediaFinder(fast=fast)
        res.append([(f.find(half(x), i * 0.28), list(f.rects)) for i, x in enumerate(frames)])
    same = all(np.array_equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(*res))
    check("fast finder, %s: same areas as before" % name, same)
print("ALL PASS" if not bad else "%d FAILED" % bad)
