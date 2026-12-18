"""Read-only problem finder: for every window that shows on screen now, build the 3D
layer map the way the app does when that window is in front, and look for known kinds of fault.
Prints numbers and program names only (no window titles, no pictures saved or shown).

Faults looked for:
  page read on      the page reader switched on (fine for PDF readers; wrong for normal programs)
  text cuts         depth steps running through text lines (InkGuide.report)
  plane split       one depth step running across most of the window: the page looks like two planes
  tiny slivers      lifted parts thinner than 6 px (a flickery thin line of depth)
  deep stack        more than 6 levels stacked in one spot
Usage: audit_windows.py [settings: name=value ...]"""
import ctypes
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import layout, winapi  # noqa: E402
from depthsbs.config import Settings  # noqa: E402

import dxcam  # noqa: E402
import uiautomation as auto  # noqa: E402

winapi.set_dpi_aware()
W, H = winapi.screen_size()
S = layout.SCALE


def exe_of(hwnd):
    pid = ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)
    buf = ctypes.create_unicode_buffer(260)
    n = ctypes.c_ulong(260)
    ok = ctypes.windll.kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) if h else 0
    if h:
        ctypes.windll.kernel32.CloseHandle(h)
    return os.path.basename(buf.value) if ok else "?"


def two_planes(m, rect, g=4):
    """Shares of the window held by its two biggest connected areas of one depth (1/4 scale).
    Two big ones side by side = the page looks like two planes."""
    l, t, r, b = (v // S for v in rect)
    sub = m[max(0, t):b:g, max(0, l):r:g]
    q = np.round(sub * 100).astype(np.int32)
    h, w = q.shape
    seen = np.zeros(q.shape, bool)
    sizes = []
    for y in range(h):
        for x in range(w):
            if seen[y, x]:
                continue
            v, n, st = q[y, x], 0, [(y, x)]
            seen[y, x] = True
            while st:
                cy, cx = st.pop()
                n += 1
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and q[ny, nx] == v:
                        seen[ny, nx] = True
                        st.append((ny, nx))
            sizes.append(n)
    sizes.sort(reverse=True)
    tot = float(max(1, h * w))
    vals, cnt = np.unique(q, return_counts=True)
    two_planes.main = float(vals[np.argmax(cnt)]) / 100.0       # depth (px) of the commonest level
    return sizes[0] / tot, (sizes[1] / tot if len(sizes) > 1 else 0.0)


def plane_split(m, rect):
    """Longest straight depth step inside the window (not at its edges), as a share of its size."""
    l, t, r, b = (v // S for v in rect)
    l, t = max(0, l + 4), max(0, t + 4)
    r, b = min(m.shape[1], r - 4), min(m.shape[0], b - 4)
    if r - l < 20 or b - t < 20:
        return 0.0, 0.0
    sub = m[t:b, l:r]
    v = np.abs(np.diff(sub, axis=1)) > 1e-4          # steps between columns
    h = np.abs(np.diff(sub, axis=0)) > 1e-4
    return float(v.mean(axis=0).max()), float(h.mean(axis=1).max())


def slivers(lb, rect):
    l, t, r, b = rect
    n = 0
    for p in lb.parts:
        if p[0] >= l and p[1] >= t and p[2] <= r and p[3] <= b and min(p[2] - p[0], p[3] - p[1]) < 6:
            n += 1
    return n


def grab(cam):
    for _ in range(40):
        f = cam.grab()
        if f is not None:
            return np.ascontiguousarray(f[::2, ::2, [2, 1, 0]])
        time.sleep(0.05)
    return None


def main():
    s = Settings.load()
    watch = 0.0
    for kv in sys.argv[1:]:
        k, v = kv.split("=")
        if k == "watch":                  # watch=SECONDS: check the window in front whenever it changes
            watch = float(v)
            continue
        cur = getattr(s, k)
        setattr(s, k, (v.lower() == "true") if isinstance(cur, bool) else type(cur)(v))
    s.page_read = True                    # check the reader too
    s.scroll_follow = False
    s.snap_edges = True
    cam = dxcam.create(output_color="BGRA")
    print("%-22s %-26s %5s %6s %9s %7s %7s %6s %6s" % ("program", "class", "parts", "page", "cuts a+p",
                                                         "plane1", "plane2", "sliv", "maxlv"), flush=True)
    with auto.UIAutomationInitializerInThread():
        if not watch:
            half = grab(cam)
            if half is not None:
                check_windows(s, half, None)
            return
        t_end, last, last_t = time.time() + watch, None, 0.0
        while time.time() < t_end:
            fg = winapi.foreground_root()
            if fg and (fg != last or time.time() - last_t > 3.0):   # a new window, or every 3 s
                if fg != last:
                    time.sleep(1.0)               # let it finish drawing
                half = grab(cam)
                if half is not None:
                    print(time.strftime("%H:%M:%S"), end=" ", flush=True)
                    check_windows(s, half, fg)
                last, last_t = fg, time.time()
            time.sleep(0.5)


def check_windows(s, half, only):
    wins = winapi.visible_windows(set())
    # windows mostly not covered by others (the picture shows them)
    g = 16
    occ = np.zeros((H // g + 1, W // g + 1), bool)
    seen = []
    for hwnd, (l, t, r, b), cls in wins:
        sl = occ[max(0, t // g):max(0, b // g), max(0, l // g):max(0, r // g)]
        if sl.size:
            free = 1.0 - sl.mean()
            sl[...] = True
            if (free > 0.6 and (r - l) * (b - t) > 300 * 200 and cls not in ("Shell_TrayWnd", "GLFW30")
                    and (only is None or hwnd == only)):
                seen.append((hwnd, (l, t, r, b), cls))
    if True:
        for hwnd, rect, cls in seen:
            sc = layout.ElementScanner(s, lambda: (0, 0))
            tree = sc._scan_tree(auto, hwnd)
            stub = types.SimpleNamespace(tree=tree, tree_hwnd=hwnd, hover=[], focus=None, error=sc.error,
                                         leaf_big=sc.leaf_big)
            layout.winapi = types.SimpleNamespace(visible_windows=lambda exclude=(), _w=(hwnd, rect, cls): [_w])
            lb = layout.LayoutBuilder(s, (W, H), set(), stub, get_frame=lambda: half)
            lb.measure = True
            lb.build()
            lb.ink_at = 0.0
            lb.build()
            base = s.window_step_px
            sv, sh = two_planes(lb.map, rect)
            cuts = lb.cut_report[1]
            s.page_read = False
            lb0 = layout.LayoutBuilder(s, (W, H), set(), stub, get_frame=lambda: half)
            lb0.measure = True
            lb0.build(); lb0.ink_at = 0.0; lb0.build()
            s.page_read = True
            cuts = "%d+%d" % (lb0.cut_report[1], cuts - lb0.cut_report[1])
            l, t, r, b = (v // S for v in rect)
            maxlv = (lb.map[max(0, t):b, max(0, l):r].max() - base) / max(1e-6, s.element_step_px)
            print("%-22s %-26s %5d %6d %9s %6.0f%% %6.0f%% %6d %6.0f" % (
                exe_of(hwnd)[:22], cls[:26], len(tree), lb.n_page, cuts, sv * 100, sh * 100,
                slivers(lb, rect), maxlv), "main plane %.1f levels" % ((two_planes.main - base) / s.element_step_px), flush=True)
            layout.winapi = winapi


if __name__ == "__main__":
    main()
