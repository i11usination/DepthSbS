"""shared_beat: every shift steps at the same 30 moments a second. Made-up time and page, shows nothing.
Checks, against the same shifts without it: the same parts, sizes, starts, ends and random numbers; each
amount is the same curve read at most 1/30 s away; fewer moments at which something changes."""
import math
import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs import drift
from depthsbs.config import Settings

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


PARTS = [(x, y, x + 300, y + 90) for x in range(40, 1700, 340) for y in range(60, 900, 130)]
HZ = 144.0


def shifts(shared):
    out = []
    for k in range(8):
        d = drift.PageDrift(1.2, (1920, 1080), rng=random.Random(k), hunt=k > 1, sides=k == 1)
        d.shared = shared
        out.append(d)
    return out


a, b = shifts(False), shifts(True)
same = near = True
moves = [0, 0]
last = [None, None]
worst = 0.0
for i in range(int(HZ * 120)):
    now = 5000.0 + i / HZ
    got = [[d.update(now, "fine", PARTS if d.cur is None else [], (900, 500)) for d in g] for g in (a, b)]
    for p, q in zip(a, b):
        same &= p.cur == q.cur and p.next_at == q.next_at and p.rng.getstate() == q.rng.getstate()
        if q.cur:
            t = max(0.0, drift.beat(now) - q.cur["born"])
            worst = max(worst, abs(t - (now - q.cur["born"])))
    for g in (0, 1):
        moves[g] += got[g] != last[g]
        last[g] = got[g]
check("same parts, sizes, starts, ends, random numbers", same)
check("a step lands at most 1/30 s away", worst <= 1 / 30.0 + 1e-6, "%.1f ms" % (worst * 1000))
check("fewer moments with a change", moves[1] < 0.7 * moves[0] and moves[1] / 120.0 < 36,
      "%.0f -> %.0f a second" % (moves[0] / 120.0, moves[1] / 120.0))
check("beats are 1/30 s apart", all(abs(drift.beat(n / 30.0 + 0.01) - n / 30.0) < 1e-9 for n in range(100, 4000, 7)))
check("on by default", Settings().shared_beat is True)
check("a beat never lies ahead", all(drift.beat(t) <= t for t in (math.pi * k for k in range(1, 3000))))
sys.exit(1 if bad else 0)
