"""Deep scan that goes on across steps. A made-up page tree (no real windows):
a container with 12 rows of 4 parts each; every GetChildren call takes 10 ms, so one 0.25 s step
can't walk it all. Checks:
  - while nothing moves, later steps carry on and the result grows to the whole band;
  - the shown result never shrinks while idle (an idle rescan replaces it only when as full);
  - any input starts a fresh scan at once (as before);
  - no single step runs much over the cap."""
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import layout  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))
    if not ok:
        FAILS.append(name)


class R:
    def __init__(self, l, t, r, b):
        self.left, self.top, self.right, self.bottom = l, t, r, b


class Node:
    def __init__(self, rect, kids=(), parent=None, kind="PaneControl"):
        self.BoundingRectangle = R(*rect)
        self.kids = list(kids)
        self.parent = parent
        self.ControlTypeName = kind
        self.NativeWindowHandle = 0
        for k in self.kids:
            k.parent = self

    def GetChildren(self):
        time.sleep(0.01)
        return self.kids

    def GetParentControl(self):
        return self.parent


rows = []
for i in range(12):
    y = 120 + 60 * i
    words = [Node((110 + 180 * j, y + 5, 270 + 180 * j, y + 45)) for j in range(4)]
    rows.append(Node((100, y, 900, y + 55), words))
page = Node((90, 100, 910, 900), rows)
window = Node((0, 0, 1920, 1040), [page], kind="WindowControl")
window.NativeWindowHandle = 77
hit = rows[5].kids[1]

auto = types.SimpleNamespace(ControlFromPoint=lambda x, y: hit, ControlsAreSame=lambda a, b: a is b)
tick = [1]
layout.winapi = types.SimpleNamespace(foreground_root=lambda: 77, root_of=lambda h: h,
                                      last_input_tick=lambda: tick[0])
s = types.SimpleNamespace(deep_local=True)
loc = layout.LocalScanner(s, lambda: (400, 450), (1920, 1080))
loc.MAX_S = 0.05

counts, worst = [], 0.0
for i in range(40):
    a = time.perf_counter()
    loc.step(auto)
    worst = max(worst, time.perf_counter() - a)
    counts.append(len(loc.result[2]) if loc.result else 0)
    time.sleep(0.01)
full = 12 * 5            # 12 rows + 48 parts, all inside the +-350 px band
check("first step finds only part of it", 0 < counts[0] < full, counts[:3])
check("idle: later steps carry on to the whole band", counts[-1] == full, (counts[-1], full))
check("idle: the shown result never shrinks", all(b >= a for a, b in zip(counts, counts[1:])), counts)
check("no step runs far over the cap", worst < loc.MAX_S + 0.06, "%.3f s" % worst)

loc.next_at = 0.0                       # an idle rescan comes due: starts small, must not show yet
loc.state = None
loc.step(auto)
check("idle rescan doesn't thin the layers", len(loc.result[2]) == full, len(loc.result[2]))

tick[0] = 2                             # the mouse moves: fresh scan, shown at once
loc.step(auto)
check("input: a fresh scan is shown at once", 0 < len(loc.result[2]) < full, len(loc.result[2]))

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
