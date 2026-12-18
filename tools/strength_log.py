"""Read-only background logger: how much depth sits near the mouse in each program.

Every few seconds, for the window in front, it runs the deep scan around the mouse twice
(with the app's time limit, and with a long one) and prints one line of numbers:
program, boxes found, distinct levels, time used. Nothing is saved but those numbers;
no screen picture is taken. Usage: strength_log.py [minutes=60] [every=5]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
sys.argv = sys.argv[:1]
import uiautomation as auto  # noqa: E402
from depthsbs import layout, winapi  # noqa: E402
from depthsbs.config import Settings  # noqa: E402
import tools.audit_windows as A  # noqa: E402

MIN = float(args.get("minutes", 60))
EVERY = float(args.get("every", 5))
LONG_S = 3.0


def one(loc, x, y, cap):
    loc.MAX_S = cap
    t0 = time.perf_counter()
    try:
        res = loc.scan(auto, x, y)
    except Exception:
        res = None
    ms = (time.perf_counter() - t0) * 1000
    if res is None:
        try:                                  # why: mouse over another window, or no container
            h = winapi.root_of(auto.ControlFromPoint(x, y).NativeWindowHandle or 0)
            why = "over:" + A.exe_of(h)[:6] if h and h != winapi.foreground_root() else "nobox"
        except Exception:
            why = "err"
        return why, 0, 0, ms
    boxes = res[2]
    return "%dx%d" % (res[1][2] - res[1][0], res[1][3] - res[1][1]), len(boxes), len(set(lv for _, lv in boxes)), ms


def main():
    s = Settings.load()
    end = time.time() + MIN * 60
    print("time     program            container   short: boxes lv ms     long: boxes lv ms", flush=True)
    with auto.UIAutomationInitializerInThread():
        loc = layout.LocalScanner(s, lambda: (0, 0), (A.W, A.H))
        last = None
        while time.time() < end:
            time.sleep(EVERY)
            if winapi.last_input_tick() == last:
                continue                      # nothing moved: same as last time, skip
            last = winapi.last_input_tick()
            fg = winapi.foreground_root()
            if not fg:
                continue
            exe = A.exe_of(fg)
            x, y = auto.GetCursorPos()
            c1, b1, l1, m1 = one(loc, x, y, 0.25)
            _, b2, l2, m2 = one(loc, x, y, LONG_S)
            print("%s %-18s %-11s %5d %3d %5.0f   %5d %3d %5.0f" % (
                time.strftime("%H:%M:%S"), exe[:18], c1, b1, l1, m1, b2, l2, m2), flush=True)


if __name__ == "__main__":
    main()
