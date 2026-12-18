"""Word shifts from a full-size copy. The half-size copy can't tell a word space from
a letter gap (measured on real text: 4 of 20 lines right at best), so the spot being picked is
copied at full size on the GPU and read back a frame later. No window, no real screen.
Checks: the copy equals the screen picture (place and colour); every word of a drawn page is found;
a shift covers 1, 2, 3 or 4 neighbouring words, each about as often; the read never waits."""
import os
import random
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import moderngl  # noqa: E402
import numpy as np  # noqa: E402

from depthsbs import hunt_extra as H  # noqa: E402
from depthsbs.renderer import Renderer  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


ctx = moderngl.create_standalone_context()
W, Hh = 640, 360
r = Renderer(ctx, (W, Hh))
ctx.simple_framebuffer((W, Hh)).use()
img = np.full((Hh, W, 4), 255, np.uint8)
truth = []
for li in range(3):                 # 3 lines, words of 3-6 letters: letters 2 px apart, words 8 px
    y, x, line = 60 + 40 * li, 50, []
    for wlen in (3, 5, 4, 6, 3):
        x0 = x
        for _ in range(wlen):
            img[y:y + 22, x:x + 6, :3] = 30
            x += 8
        line.append((x0, x - 2))
        x += 8
    truth.append(line)
img[10:20, 600:610, :3] = (0, 0, 200)      # BGRA: red 200
r.upload_screen(img)


def fetch(rect, start):
    r.request_region(rect, start)
    worst = 0.0
    for f in range(start + 1, start + 40):
        a = time.perf_counter()
        got = r.fetch_region(f)
        worst = max(worst, time.perf_counter() - a)
        if got:
            return got, worst
    return None, worst


got, worst = fetch((40, 50, 400, 200), 1)
check("copy arrives", got is not None)
rect, sub = got
check("copy is the screen picture, same place", sub.shape == (150, 360, 3) and np.array_equal(sub[:, :, 0], img[50:200, 40:400, 2]))
check("busy: a second request waits its turn", r.request_region((0, 0, 50, 50), 5) and not r.request_region((0, 0, 60, 60), 5))
r.region_req = None
got2, _ = fetch((595, 5, 615, 25), 50)
check("colours in RGB order", list(got2[1][10, 10]) == [200, 0, 0], got2[1][10, 10])
check("fetching never waits long", worst < 0.05, "%.3f s" % worst)

lines = H.find_lines(sub, rect)
check("every line found", len(lines) == 3, len(lines))
check("every word found, one box per word", [len(ln) for ln in lines] == [5, 5, 5], [len(ln) for ln in lines])
check("word boxes on the words", all(abs(a[0] + H.WORD_PAD - t0) <= 1 and abs(a[2] - H.WORD_PAD - 1 - t1) <= 1
                                     for ln, tr in zip(lines, truth) for a, (t0, t1) in zip(ln, tr)))
rng = random.Random(4)
ks, one_line = [], True
for _ in range(800):
    b = H.pick_group(lines, rng)
    one_line &= sum(1 for ln in lines if ln[0][1] <= b[1] and b[3] <= ln[0][3]) == 1 and b[3] - b[1] == lines[0][0][3] - lines[0][0][1]
    ks.append(sum(1 for ln in lines for w in ln if w[0] >= b[0] and w[2] <= b[2] and w[1] >= b[1] and w[3] <= b[3]))
c = Counter(ks)
check("a shift covers 1 to 4 words", set(c) == {1, 2, 3, 4}, c)
check("each count about as often (random)", min(c.values()) > 150, c)
check("a group stays on one line", one_line)

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
