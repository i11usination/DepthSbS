"""Interface depth: every window is a layer, and inside the active window every
panel / button / text element sits a little in front of its container.
Produces a half-resolution float map of disparity in screen pixels (before depth_gain)."""
import collections
import math
import threading
import time

import numpy as np

from . import page_read, winapi

SCALE = 2   # map is half resolution


class InkGuide:
    """Keeps depth edges out of text. An element's box (from UI Automation) often doesn't match
    what's drawn: text spills past it, or a background box sits under text of another element.
    A depth step along such an edge splits letters in two (half at one depth, half at another).

    Works on the half-size screen copy, same grid as the depth map. A possible cut (between two
    columns, or two rows) is "dirty" in a row (column) when there is ink within K px on either
    side of it: there the step would tear a letter, or stretch it. Clean cuts lie in blank space
    or exactly on a drawn edge. snap() slides each edge of a box to the nearest cleanest cut
    within R px (outward or inward), never past the window the box belongs to."""

    # (2 half-res px on each side of a cut must be free of ink, = 4 screen px)
    R = 32           # how far an edge may move (half-res px = 64 screen px)
    THR = 0.08       # brightness step (0..1) between neighbouring pixels that counts as ink

    def __init__(self):
        self.cv = None   # (H+1, W+1) row-cumulative dirty count for vertical cuts
        self.ch = None   # (H+1, W+1) column-cumulative dirty count for horizontal cuts
        self.dirty_v = self.dirty_h = None
        self._fp = None
        self._full_at = 0.0
        self.memo = {}   # previous snaps: keep an edge where it was unless clearly better (no jitter)
        # answers for the screen as last checked: the same box on the same screen gets the same
        # answer, so a still page costs a lookup per box instead of four searches (audit
        # the searches were ~20 of 24 ms per layer map on a busy page)
        self.cache = {}

    def update(self, rgb_half, pictures=None):
        # a still screen needs no new check: compare a sparse sample of the frame (~0.1 ms).
        # A small change (under 1% of the samples: a ticking clock, a blinking caret, an FPS
        # readout) waits up to 2 s; scrolling or a new page changes far more and goes at once.
        # pictures (media_guard's block map, 16 px blocks here): a change only inside photos /
        # video waits up to 2 s too. Boxes in there are kept flat by the guard, the text around
        # did not change, and the full check costs ~20 ms (measured: 5 a second for as
        # long as a video played, and every snapped edge was searched again each time).
        fp = rgb_half[::6, ::6, 1].copy()
        now = time.perf_counter()
        if self._fp is not None and fp.shape == self._fp.shape:
            diff = fp != self._fp
            changed = np.count_nonzero(diff)
            if changed == 0 or (changed * 100 < fp.size and now - self._full_at < 2.0):
                return
            if pictures is not None and now - self._full_at < 2.0:
                if pictures is not getattr(self, "_pic_src", None):
                    # one block wider all round: a picture's edge blocks are part page, part picture
                    w = np.pad(pictures, 1)
                    w = (w[1:-1, 1:-1] | w[:-2, 1:-1] | w[2:, 1:-1] | w[1:-1, :-2] | w[1:-1, 2:]
                         | w[:-2, :-2] | w[:-2, 2:] | w[2:, :-2] | w[2:, 2:])
                    rr = np.minimum(np.arange(fp.shape[0]) * 6 // 16, w.shape[0] - 1)
                    cc = np.minimum(np.arange(fp.shape[1]) * 6 // 16, w.shape[1] - 1)
                    self._pic_src, self._pic_out = pictures, ~w[rr][:, cc]
                if self._pic_out.shape == diff.shape and np.count_nonzero(diff & self._pic_out) * 100 < fp.size:
                    return
        self._fp = fp
        self._full_at = now
        self.cache = {}
        # brightness in 0..255 (green-weighted, whole numbers), one byte a pixel: from here on the
        # processor handles 32 pixels at a time (a third of the time, the same numbers)
        g = rgb_half[..., 0].astype(np.int16)
        g += 2 * rgb_half[..., 1]
        g += rgb_half[..., 2]
        g >>= 2
        g = g.astype(np.uint8)
        H, W = g.shape
        thr = int(self.THR * 255)
        ev = np.zeros((H, W + 1), bool)
        p, q = g[:, 1:], g[:, :-1]
        np.greater(np.maximum(p, q) - np.minimum(p, q), thr, out=ev[:, 1:W])  # transition between column c-1 and c
        eh = np.zeros((H + 1, W), bool)
        p, q = g[1:], g[:-1]
        np.greater(np.maximum(p, q) - np.minimum(p, q), thr, out=eh[1:H])     # transition between row r-1 and r
        # near: a transition within K (2) px of the cut, touch: within 1; not counting a drawn edge
        # exactly at the cut
        touch_v = np.zeros_like(ev)
        touch_v[:, 1:] = ev[:, :-1]
        touch_v[:, :-1] |= ev[:, 1:]
        near_v = touch_v.copy()
        near_v[:, 2:] |= ev[:, :-2]
        near_v[:, :-2] |= ev[:, 2:]
        touch_h = np.zeros_like(eh)
        touch_h[1:] = eh[:-1]
        touch_h[:-1] |= eh[1:]
        near_h = touch_h.copy()
        near_h[2:] |= eh[:-2]
        near_h[:-2] |= eh[2:]
        self.dirty_v = near_v                                    # (H, W+1)
        self.dirty_h = near_h                                    # (H+1, W)
        # search cost: touching a letter (ink within 1 px) counts 4x more than just being near
        # one (within K), so in dense text (lines 3-4 px apart) the cut still lands in the gap
        # int16 is enough: at most 5 per cell, 960 cells per line (4800 < 32767)
        wv = near_v.view(np.uint8) + 4 * touch_v.view(np.uint8)
        wh = near_h.view(np.uint8) + 4 * touch_h.view(np.uint8)
        cv = np.zeros((H + 1, W + 1), np.int16)
        for i in range(H):
            np.add(cv[i], wv[i], out=cv[i + 1])
        self.cv = cv
        self.ch = np.zeros((H + 1, W + 1), np.int16)
        np.cumsum(wh, axis=1, dtype=np.int16, out=self.ch[:, 1:])

    def _best(self, end, start, pos, lo_lim, hi_lim, prev):
        """end, start: running dirty counts of all cuts at the edge's two ends (end - start = dirty
        count of a cut there). Pick the cleanest cut near pos."""
        lo, hi = max(lo_lim, pos - self.R), min(hi_lim, pos + self.R)
        if hi < lo:
            return pos
        here = int(end[pos]) - int(start[pos]) if lo <= pos <= hi else None
        if here == 0:                                            # (most calls: no list of cuts needed)
            return pos
        cost = end[lo:hi + 1] - start[lo:hi + 1]
        best = int(cost.min())
        if prev is not None and lo <= prev <= hi and cost[prev - lo] <= best:
            return prev                                          # still as good: don't move
        if here is not None and here <= best:
            return pos
        pick = (cost == best).nonzero()[0]
        return lo + int(pick[np.abs(pick - (pos - lo)).argmin()])   # nearest of the cleanest

    def snap(self, rect, bounds):
        """rect, bounds: (l, t, r, b) half-res, exclusive right/bottom. Returns the snapped rect."""
        if self.cv is None:
            return rect
        if self.CACHE:
            hit = self.cache.get((rect, bounds))
            if hit is not None:
                return hit
            out = self.cache[(rect, bounds)] = self._snap(rect, bounds)
            return out
        return self._snap(rect, bounds)

    CACHE = True

    def _snap(self, rect, bounds):
        l, t, r, b = rect
        cv, ch = self.cv, self.ch
        H, W = cv.shape[0] - 1, cv.shape[1] - 1
        if not (0 <= l < r <= W and 0 <= t < b <= H):
            return rect
        # fast path: most boxes already have clean edges (4 lookups, no searching)
        if (cv[b, l] == cv[t, l] and cv[b, r] == cv[t, r] and ch[t, r] == ch[t, l] and ch[b, r] == ch[b, l]
                and rect not in self.memo):
            return rect
        bl, bt, br, bb = bounds
        prev = self.memo.get(rect)
        pl, pt, pr, pb = prev if prev else (None,) * 4
        bl, bt, br, bb = max(0, bl), max(0, bt), min(W, br), min(H, bb)
        l2 = self._best(cv[b], cv[t], l, bl, max(bl, r - 2), pl)        # dirty rows along a vertical cut
        r2 = self._best(cv[b], cv[t], r, min(br, l2 + 2), br, pr)
        t2 = self._best(ch[:, r2], ch[:, l2], t, bt, max(bt, b - 2), pt)    # dirty columns along a horizontal cut
        b2 = self._best(ch[:, r2], ch[:, l2], b, min(bb, t2 + 2), bb, pb)
        out = (l2, t2, r2, b2)
        self.memo[rect] = out
        return out

    def trim_memo(self):
        if len(self.memo) > 4000:
            self.memo.clear()

    @staticmethod
    def steps(m):
        """Depth steps of map m at vertical cuts (H, W+1) and horizontal cuts (H+1, W)."""
        H, W = m.shape
        sv = np.zeros((H, W + 1), bool)
        sv[:, 1:W] = np.abs(np.diff(m, axis=1)) > 0.25
        sh = np.zeros((H + 1, W), bool)
        sh[1:H, :] = np.abs(np.diff(m, axis=0)) > 0.25
        return sv, sh

    def report(self, m, base=None):
        """Detector: how many depth steps in map m run through ink. Returns (dirty step px,
        dirty runs). A run is a stretch of consecutive dirty step pixels along one cut; one
        text line crossing a box edge makes about one run. base: a map whose steps don't
        count (window edges: real edges where one window covers another)."""
        if self.dirty_v is None:
            return 0, 0
        sv, sh = self.steps(m)
        if base is not None:
            bv, bh = self.steps(base)
            sv &= ~bv
            sh &= ~bh
        dv = sv & self.dirty_v
        dh = sh & self.dirty_h
        runs = int((np.diff(dv.astype(np.int8), axis=0, prepend=0) == 1).sum()
                   + (np.diff(dh.astype(np.int8), axis=1, prepend=0) == 1).sum())
        return int(dv.sum() + dh.sum()), runs


class ElementScanner(threading.Thread):
    """UI Automation in its own COM thread: element tree of the active window,
    the chain of elements under the cursor, and the focused element."""

    def __init__(self, settings, get_cursor):
        super().__init__(daemon=True, name="uia")
        self.s = settings
        self.get_cursor = get_cursor
        self.stop_flag = False
        self.tree = []        # [(rect, level)] for the active window
        self.leaf_big = ([], set())  # page_read: (the tree, indexes into it) of big parts (>= 400x300)
                              # that are what is on top at their own centre (not a backdrop)
        self.tree_hwnd = None
        self.hover = []       # [(rect, level)] chain under the cursor, outermost first
        self.focus = None     # rect
        self.focus_text = None  # rect, only when the focused element is a text box (typing lens fallback)
        self.error = None
        self.local = None     # LocalScanner (deep_local), run from this thread
        self.side = None      # SideScanner (drift_sides), run from this thread

    @staticmethod
    def _rect(c):
        try:
            r = c.BoundingRectangle
            if r.right - r.left < 2 or r.bottom - r.top < 2:
                return None
            return (r.left, r.top, r.right, r.bottom)
        except Exception:
            return None

    @staticmethod
    def _inside(r, parent):
        """r trimmed to parent's visible area, or None if nothing of it shows. Elements report
        their full size, also the part scrolled out of view or hidden by their container; a
        depth box there would spill over the browser frame, the taskbar or other windows."""
        if parent is None:
            return r
        l, t, rr, b = max(r[0], parent[0]), max(r[1], parent[1]), min(r[2], parent[2]), min(r[3], parent[3])
        if rr - l < 2 or b - t < 2:
            return None
        return (l, t, rr, b)

    @staticmethod
    def _on_top(auto, c, r):
        """Is c what is on top at the centre of its visible rect r? (Chrome keeps empty backdrop
        and overlay panes the size of the page under/over the real one.)"""
        try:
            hit = auto.ControlFromPoint((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
            return hit is not None and auto.ControlsAreSame(hit, c)
        except Exception:
            return False

    def _scan_tree(self, auto, hwnd):
        out = []
        leaf_big = set()
        try:
            root = auto.ControlFromHandle(hwnd)
            vis = {0: self._rect(root)}     # visible area at each depth of the walk (parent chain)
            t_end = time.perf_counter() + 0.8
            for c, d in auto.WalkControl(root, includeTop=False, maxDepth=self.s.max_element_levels):
                r = self._rect(c)
                if r is None:                         # zero-size wrapper: its children use the parent's area
                    vis[d] = vis.get(d - 1)
                else:
                    r = self._inside(r, vis.get(d - 1))
                    vis[d] = r if r else (0, 0, 0, 0)  # children of a hidden element are hidden too
                    if r:
                        out.append((r, d))
                        if (getattr(self.s, "page_read", False) and r[2] - r[0] >= 400 and r[3] - r[1] >= 300
                                and self._on_top(auto, c, r)):
                            leaf_big.add(len(out) - 1)   # what you see there (then: nearly empty, see _page_parts)
                if len(out) >= 400 or time.perf_counter() > t_end:
                    break
        except Exception as e:
            self.error = str(e)
        self.leaf_big = (out, leaf_big)   # with its own tree: indexes never meet another tree
        return out

    def _hover_chain(self, auto, x, y):
        chain = []
        try:
            c = auto.ControlFromPoint(x, y)
            n = 0
            while c is not None and n < 12:
                r = self._rect(c)
                if r:
                    chain.append(r)
                if c.ControlTypeName == "WindowControl":
                    break
                c = c.GetParentControl()
                n += 1
        except Exception:
            pass
        chain.reverse()
        out, vis = [], None
        for r in chain:                      # outermost (the window) first: trim each to its parent
            r = self._inside(r, vis)
            if r is None:
                break
            vis = r
            out.append(r)
        return [(r, i + 1) for i, r in enumerate(out)]

    def run(self):
        import uiautomation as auto
        with auto.UIAutomationInitializerInThread():
            last_tree = 0.0
            while not self.stop_flag:
                if getattr(self.s, "paused", False):   # 3D paused: stop reading other apps
                    time.sleep(0.3)
                    continue
                if not self.s.element_depth:
                    self.tree, self.hover, self.focus = [], [], None
                    self.focus_text = None
                    if self.local is not None:
                        self.local.result = None
                    time.sleep(0.3)
                    continue
                now = time.perf_counter()
                fg = winapi.foreground_root()
                if fg and (fg != self.tree_hwnd or now - last_tree > 1.5):
                    self.tree = self._scan_tree(auto, fg)
                    self.tree_hwnd = fg
                    last_tree = time.perf_counter()
                x, y = self.get_cursor()
                self.hover = self._hover_chain(auto, x, y)
                try:
                    f = auto.GetFocusedControl()
                    self.focus = self._rect(f) if f else None
                    # a play button or link that has focus is not somewhere you type (space would open the lens)
                    self.focus_text = (self.focus if f and f.ControlTypeName in ("EditControl", "ComboBoxControl")
                                       else None)
                except Exception:
                    self.focus = self.focus_text = None
                if self.local is not None:
                    self.local.step(auto)
                if self.side is not None:
                    try:
                        self.side.step(auto)
                    except Exception:
                        self.side.queue = None
                time.sleep(0.12)


class LocalScanner:
    """Deep scan around where you work (setting deep_local).

    The page scan stops at max_element_levels (6) levels, which in Chrome and Electron apps
    reaches only the outer frame: a whole web page was one flat sheet. Here: from the
    point under the mouse, the highest container whose visible part is at most LOCAL_AREA of
    the screen is walked to the bottom, but only inside a band of +-LOCAL_BAND px around the
    point (where stereo is sharpest). Levels count only boxes that differ from their parent
    (wrappers of the same size add nothing you could see).  In a typical Electron app:
    ~30 boxes, 5 levels, ~0.15 s. Rescanned every LOCAL_ACTIVE_S while you use mouse/keys
    (scrolling), every LOCAL_IDLE_S otherwise.
    Runs inside ElementScanner's thread (step()): uiautomation keeps ONE automation object per
    process, and a second UIA thread blocked on it (seen in live runs: either this scan or
    the page scan came back empty)."""

    LOCAL_AREA = 0.6
    LOCAL_BAND = 350
    MAX_BOXES = 300
    MAX_S = 0.25              #  an uncapped scan took ~0.45 s and held up the mouse lift
    LOCAL_ACTIVE_S = 0.2
    LOCAL_IDLE_S = 2.0

    def __init__(self, settings, get_cursor, screen_wh, exclude=()):
        self.s = settings
        self.get_cursor = get_cursor
        self.W, self.H = screen_wh
        self.exclude = set(exclude)
        self.result = None    # (hwnd, container rect, [(rect, level from 1)]) or None
        self.took = 0.0
        self.last_input, self.next_at = None, 0.0
        self.state = None     # the scan being built: its walk goes on over the next steps

    @staticmethod
    def _clip(r, p):
        l, t, rr, b = max(r[0], p[0]), max(r[1], p[1]), min(r[2], p[2]), min(r[3], p[3])
        return (l, t, rr, b) if rr - l >= 2 and b - t >= 2 else None

    def scan(self, auto, x, y):
        fg = winapi.foreground_root()
        c = auto.ControlFromPoint(x, y)      # (passes through the click-through overlay, like the hover chain)
        chain, root = [], None
        while c is not None and len(chain) < 40:
            chain.append(c)
            if root is None:
                try:
                    h = c.NativeWindowHandle
                except Exception:
                    h = 0
                if h:      # the window the element belongs to (WindowFromPoint saw the overlay: 0 boxes live)
                    root = winapi.root_of(h)
            if c.ControlTypeName == "WindowControl":
                break
            c = c.GetParentControl()
        if not fg or root != fg or root in self.exclude:
            return None
        chain.reverse()
        vis, box, deepest = (0, 0, self.W, self.H), None, None
        for cc in chain:                    # outermost first: the first small-enough container
            r = ElementScanner._rect(cc)
            if r is None:
                continue
            r = self._clip(r, vis)
            if r is None:
                # a container whose reported box is off screen while its contents are on it
                # (Wikipedia's page container: y -1349..-470; YouTube too): step past it. Stopping
                # here left every Chrome page without a deep scan (0 boxes found)
                continue
            vis = r
            deepest = (cc, r)
            if (r[2] - r[0]) * (r[3] - r[1]) <= self.LOCAL_AREA * self.W * self.H:
                box = (cc, r)
                break
        if box is None:
            # no small container around the mouse (Chrome hit-tests Wikipedia's text to the whole
            # article block): search the deepest one, only in the band around the mouse as always
            box = deepest
        if box is None:
            return None
        band = (box[1][0], y - self.LOCAL_BAND, box[1][2], y + self.LOCAL_BAND)
        st = {"root": root, "box": box[1], "out": [], "stack": [(box[0], box[1], 0)],
              "chain": chain, "band": band, "y": y}
        self._walk(auto, st)
        self.state = st
        return (root, box[1], list(st["out"]))

    def _walk(self, auto, st):
        """Walks the scan's stack for up to MAX_S; what is left stays on it for the next step."""
        out, stack, chain, band, y = st["out"], st["stack"], st["chain"], st["band"], st["y"]
        t_end = time.perf_counter() + self.MAX_S
        while stack and len(out) < self.MAX_BOXES and time.perf_counter() < t_end:
            node, pr, lv = stack.pop()
            try:
                kids = node.GetChildren()
            except Exception:
                kids = []
            todo = []
            for k in kids:
                r = ElementScanner._rect(k)
                if r is None:               # zero-size wrapper: its children use the parent's area
                    todo.append((0, (k, pr, lv)))
                    continue
                r = self._clip(r, pr)
                if r is None and any(auto.ControlsAreSame(k, cc) for cc in chain):
                    # off screen by its own box, yet it holds what is under the mouse (Wikipedia's
                    # page container reports y -1349..-470): a bogus box, walk through it
                    todo.append((0, (k, pr, lv)))
                    continue
                if r is None or self._clip(r, band) is None:
                    continue                # hidden, or outside the band: skip it and its children
                same = all(abs(a - b) <= 2 for a, b in zip(r, pr))
                nl = lv if same else lv + 1
                if not same:
                    out.append((r, nl))
                gap = max(0, r[1] - y, y - r[3])          # px between the box and the mouse's line
                todo.append((gap, (k, r, nl)))
            # nearest last on the stack = walked first: when time runs out, the far edges are cut
            for _, item in sorted(todo, key=lambda e: -e[0]):
                stack.append(item)

    def step(self, auto):
        """Called from ElementScanner's loop (~8 times a second): rescans when due."""
        if not getattr(self.s, "deep_local", False):
            self.result = None
            return
        now = time.perf_counter()
        tick = winapi.last_input_tick()
        st = self.state
        if tick != self.last_input:
            self.state = None                 # anything moved: a fresh scan (below)
        elif st is not None and st["stack"] and len(st["out"]) < self.MAX_BOXES:
            self._go_on(auto)
            return
        if tick == self.last_input and now < self.next_at:
            return
        active = tick != self.last_input
        self.last_input = tick
        x, y = self.get_cursor()
        t0 = time.perf_counter()
        old = self.result
        try:
            res = self.scan(auto, x, y)
        except Exception:
            res, self.state = None, None
        self.took = time.perf_counter() - t0
        # active (mouse, keys, scrolling): shown at once, as before. Idle: a fresh scan replaces
        # the shown one only when it is as full, so the layers never thin out for a moment
        if active or res is None or old is None or old[0] != res[0] or len(res[2]) >= len(old[2]):
            self.result = res
        self.next_at = time.perf_counter() + (self.LOCAL_ACTIVE_S if active else self.LOCAL_IDLE_S)

    def _go_on(self, auto):
        """No input since the scan started: its walk goes on (the 0.25 s cap left most of a page
        unwalked:  ~6 boxes per scan, ~24-32 when walked to the end)."""
        st = self.state
        t0 = time.perf_counter()
        try:
            self._walk(auto, st)
        except Exception:
            st["stack"] = []
        self.took = time.perf_counter() - t0
        res = (st["root"], st["box"], list(st["out"]))
        old = self.result
        if old is None or old[0] != res[0] or len(res[2]) >= len(old[2]) or not st["stack"]:
            self.result = res


class SideScanner:
    """Page parts across the whole active window, for the side drift only (setting drift_sides). The page scan reaches only the outer frames in Chrome and
    Electron apps, and the deep scan only the band around the mouse, so away from the mouse there
    was nothing small enough to drift. This walks the active window's whole element tree, a little
    at a time (STEP_S of each ElementScanner round, so the mouse lift is not held up), widest
    first, and when done hands over the boxes (those that differ from their parent, trimmed to
    what shows); then waits RESCAN_S and starts again. A walk during which the page scrolled is
    thrown away (its boxes would mix two page positions); meanwhile the last result follows the
    scroll (LayoutBuilder). The boxes add no depth: only the side drift moves them."""

    STEP_S = 0.04
    RESCAN_S = 3.0
    MAX_BOXES = 600

    def __init__(self, settings, screen_wh, exclude=(), scroll_now=None):
        self.s = settings
        self.W, self.H = screen_wh
        self.exclude = set(exclude)
        self.scroll_now = scroll_now or (lambda: 0)     # LayoutBuilder's scroll count
        self.result = None    # (hwnd, [rect]) or None
        self.queue = None     # the walk under way: deque of (element, its visible area)
        self.hwnd = None
        self.found = []
        self.walk_s = 0.0
        self.took = 0.0       # seconds of UIA work the last finished walk needed (log)
        self.next_at = 0.0
        self.scroll0 = 0

    def step(self, auto):
        if not (getattr(self.s, "drift", False) and getattr(self.s, "drift_sides", False)):
            self.result, self.queue = None, None
            return
        fg = winapi.foreground_root()
        if not fg or fg in self.exclude:
            return
        t0 = time.perf_counter()
        if fg != self.hwnd:
            self.queue, self.next_at = None, 0.0
        if self.queue is None:
            if t0 < self.next_at:
                return
            try:
                root = auto.ControlFromHandle(fg)
                rr = ElementScanner._rect(root)
            except Exception:
                return
            if rr is None:
                return
            self.queue = collections.deque([(root, LocalScanner._clip(rr, (0, 0, self.W, self.H)) or rr)])
            self.hwnd, self.found, self.walk_s, self.scroll0 = fg, [], 0.0, self.scroll_now()
        t_end = t0 + self.STEP_S
        q, found = self.queue, self.found
        while q and len(found) < self.MAX_BOXES and time.perf_counter() < t_end:
            node, pr = q.popleft()
            try:
                kids = node.GetChildren()
            except Exception:
                kids = []
            for k in kids:
                r = ElementScanner._rect(k)
                if r is None:                   # zero-size wrapper: its children use the parent's area
                    q.append((k, pr))
                    continue
                r = LocalScanner._clip(r, pr)
                if r is None:                   # hidden (scrolled away, outside its container)
                    continue
                if not all(abs(a - b) <= 2 for a, b in zip(r, pr)):
                    found.append(r)
                q.append((k, r))
        self.walk_s += time.perf_counter() - t0
        if not q or len(found) >= self.MAX_BOXES:
            if self.scroll_now() == self.scroll0:
                self.result = (self.hwnd, found)
                self.took = self.walk_s
                self.next_at = time.perf_counter() + self.RESCAN_S
            else:
                self.next_at = 0.0              # scrolled meanwhile: walk again at once
            self.queue = None


LOCAL_EXTRA_LEVELS = 6     # deep_local: levels allowed above max_element_levels


PIC_BLOCK = 32       # media_guard: screen px per picture block (media.B on the quarter-size picture)
PIC_TOUCH = 3        # half-size px a box must reach into a picture block (both ways) to count
PIC_WHOLE = 0.85     # share of a picture's blocks a box must hold to lift the picture whole


def _label(m):
    """Connected groups (4-neighbour) of True cells: (labels 1..n, 0 = none; sizes indexed by label)."""
    lab = np.zeros(m.shape, np.int32)
    sizes = [0]
    rows, cols = m.shape
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]:
            continue
        k = len(sizes)
        lab[y0, x0] = k
        stack, n = [(y0, x0)], 0
        while stack:
            y, x = stack.pop()
            n += 1
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < rows and 0 <= xx < cols and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = k
                    stack.append((yy, xx))
        sizes.append(n)
    return lab, np.array(sizes)


def vertical_shift(prev, cur, maxs=80):
    """How far the picture moved up/down between two grey patches (same place, same size):
    s with cur[y] ~ prev[y - s] (s > 0: content moved down), or 0 when there is no clear
    single shift (no change, or something other than scrolling changed). Coarse search on every
    2nd row and even shifts, then refined by 1 row."""
    h = cur.shape[0]
    if h < 24 or prev.shape != cur.shape:
        return 0
    base = float(np.abs(cur - prev).mean())
    if base < 0.5:
        return 0                                   # nothing changed

    def err(s, step):
        if s >= 0:
            a, b = cur[s::step], prev[:h - s:step]
        else:
            a, b = cur[:h + s:step], prev[-s::step]
        if a.shape[0] < h // (3 * step) or a.shape != b.shape:
            return 1e9
        return float(np.abs(a - b).mean())

    maxs = min(maxs, h // 2)
    best = min(range(-maxs, maxs + 1, 2), key=lambda s: err(s, 2))
    best = min(range(best - 2, best + 3), key=lambda s: err(s, 1))
    e = err(best, 1)
    if best == 0 or e > 0.35 * base or e > 6.0:
        return 0                                   # no clean match: not a scroll
    return best


class LayoutBuilder(threading.Thread):
    def __init__(self, settings, screen_wh, exclude_hwnds, scanner, get_frame=None, local=None, side=None):
        super().__init__(daemon=True, name="layout")
        self.local = local             # LocalScanner (deep_local) or None
        self.side = side               # SideScanner (drift_sides) or None
        self.side_parts = []           # page parts across the active window, screen px: drift only, no depth
        self.side_ver = 0              # +1 whenever side_parts change (sent on their own, see workers)
        self.n_local = 0               # boxes from the deep scan in the last map (log)
        self.s = settings
        self.W, self.H = screen_wh
        self.exclude = exclude_hwnds
        self.scanner = scanner
        self.get_frame = get_frame     # newest half-size RGB screen copy, or None if nothing new
        self.ink = InkGuide()
        self.ink_ready = False
        self.measure = False           # tests: keep InkGuide.report() of each map in self.cut_report
        self.cut_report = (0, 0)
        self.stop_flag = False
        self.map = np.zeros((self.H // SCALE, self.W // SCALE), np.float32)
        self.version = 0
        self.layers = []   # for the HUD: [(name, disparity_px)]
        self.parts = []    # rects (screen px) of windows and page parts, for drift.py
        self.top_level = 0.0
        self.snaps = None              # where the next map sent lands at once (_landing)
        self.pic_off = {}              # media_guard: boxes kept off pictures, and when last
        self.last_made_from = None     # what the last map was worked out from (_made_from)
        self.guard_held = True         # a box in it was kept off a picture only for a while
        self.snap_lock = threading.Lock()
        self.last_frame = None         # newest half-size screen copy (page_read)
        self.page_cache = None         # page_read: (rect, signature, time, parts)
        self.n_page = 0                # parts read from the screen in the last map (log)

    def _clip(self, r):
        l, t, rr, b = r
        l, t = max(0, l // SCALE), max(0, t // SCALE)
        rr, b = min(self.W // SCALE, rr // SCALE), min(self.H // SCALE, b // SCALE)
        if rr <= l or b <= t:
            return None
        return l, t, rr, b

    def _snap(self, rect, bounds):
        if self.ink_ready and getattr(self.s, "snap_edges", True):
            return self.ink.snap(rect, bounds)
        return rect

    def _track_scroll(self, hwnd, rect):
        """scroll_follow: the page scan and the deep scan are a few tenths
        of a second old, so on scrolling the text moved at once and its layers followed later.
        Measures how far the front window's picture moved up/down since the last map (centre strip,
        grey, half size) and adds it up in scroll_total (screen px); _scroll_since shifts each
        scan's boxes by what was scrolled after that scan arrived. A new scan resets it."""
        f = self.get_frame() if self.get_frame is not None else None
        c = self._clip(rect)
        if f is None or c is None or f.shape[:2] != self.map.shape:
            return
        l, t, r, b = c
        w = r - l
        cut = max(w // 4, (w - 480) // 2)
        if b - t < 48 or w - 2 * cut < 32:
            return
        g = f[t:b, l + cut:r - cut:2, :3]          # (made grey only when it is compared)
        key = (hwnd, c)
        prev = getattr(self, "scroll_prev", None)
        self.scroll_prev = g
        if key != getattr(self, "scroll_key", None) or prev is None or prev.shape != g.shape:
            self.scroll_key = key
            self.scroll_seen = {}
            return                                           # other window or size: start again
        if not self._scroll_possible((l + cut, t, r - cut, b)):
            return
        if np.array_equal(prev, g):
            return                                           # the same picture: no shift
        was = getattr(self, "scroll_grey", None)             # (the strip it was made from, its grey)
        old = was[1] if was is not None and was[0] is prev else prev.astype(np.float32).mean(axis=2)
        self.scroll_grey = (g, g.astype(np.float32).mean(axis=2))
        sh = vertical_shift(old, self.scroll_grey[1])
        if sh:
            self.scroll_total = getattr(self, "scroll_total", 0) + sh * SCALE
            self.scrolled = True

    SCROLL_INPUT_S = 1.5     # a page scrolls only while, or just after, you give input
    SCROLL_PIC = 0.5         # share of the measuring strip that may be photo / video

    def _idle_s(self):
        return winapi.idle_seconds()

    def _scroll_possible(self, strip):
        """Is a picture moving up/down in this strip (map px) a page scrolling? Not when there
        is no input (a video plays), and not when the strip is mostly photo or video: a
        camera tilting up or down was measured as scrolling (measured: a 4 px tilt read
        as an 8 px scroll), which moved every page layer and cut every fade short."""
        if self._idle_s() > self.SCROLL_INPUT_S:
            return False
        pic = getattr(self.s, "media_rects", None)
        if isinstance(pic, np.ndarray) and pic.size:
            pb = PIC_BLOCK // SCALE
            l, t, r, b = strip
            part = pic[t // pb:-(-b // pb), l // pb:-(-r // pb)]
            if part.size and float(part.mean()) > self.SCROLL_PIC:
                return False
        return True

    def _scroll_since(self, name, obj):
        """Screen px the page scrolled since this scan result (obj) first came in (0 when off)."""
        if not getattr(self.s, "scroll_follow", False):
            return 0
        seen = getattr(self, "scroll_seen", None)
        if seen is None:
            seen = self.scroll_seen = {}
        total = getattr(self, "scroll_total", 0)
        was = seen.get(name)
        if was is None or was[0] is not obj:
            seen[name] = (obj, total)
            return 0
        return total - was[1]

    def _media_ok(self, rect):
        """media_guard: no lifted box may cut through a picture. There was
        a "glass strip" across the top of a YouTube video: an invisible player box (title /
        gradient row, 1275x20 px) lifted by the deep scan shifted a band of the picture. Any site or
        app has such boxes (controls, captions, overlays), so this looks at the screen, not at names:
        the picture finder's blocks that show picture content (media.MediaFinder.picture, 32 px),
        grouped into connected pictures. A box (half-size px) is kept only if it reaches into no
        picture, or holds at least PIC_WHOLE of every picture it reaches into. (The first version
        compared with the finder's overall areas; those can be far too big - YouTube's ambient
        glow made one area of the whole page - so a strip was "under 2%" and passed.)"""
        pic = getattr(self.s, "media_rects", None) if getattr(self.s, "media_guard", False) else None
        if pic is None or not isinstance(pic, np.ndarray) or not pic.any():
            return True
        if pic is not getattr(self, "pic_src", None):           # new grid: label its pictures once
            self.pic_src = pic
            self.pic_lab, self.pic_size = _label(pic)
            self.pic_memo = {}
            cum = np.zeros((pic.shape[0] + 1, pic.shape[1] + 1), np.int32)
            np.cumsum(np.cumsum(pic, axis=0, dtype=np.int32), axis=1, out=cum[1:, 1:])
            self.pic_cum = cum.tolist()                          # plain lists: fastest for single lookups
            now0 = time.perf_counter()
            self.pic_off = {k: v for k, v in self.pic_off.items() if now0 - v < self.PIC_HOLD_S}
        now = time.perf_counter()
        ok = self.pic_memo.get(rect)
        if ok is None:                                           # same box, same pictures: same answer
            ok = self.pic_memo[rect] = self._media_clear(rect)
            if not ok:
                self.pic_off[rect] = now
            elif len(self.pic_off) > 2000:
                self.pic_off.clear()
        if ok and rect in self.pic_off:
            # a playing video changes the picture map with every look; a box inside it that was
            # kept off must not flash up for one look (audit: a control bar did, 2 looks in 60)
            if now - self.pic_off[rect] < self.PIC_HOLD_S:
                self.guard_held = True          # (this answer ends with time alone: see _unchanged)
                return False
            del self.pic_off[rect]
        return ok

    PIC_HOLD_S = 1.5

    def _media_clear(self, rect):
        pic = self.pic_src
        rows, cols = pic.shape
        pb = PIC_BLOCK // SCALE                                   # block size in half-size px
        l, t, r, b = rect
        c0, c1, r0, r1 = max(0, l // pb), min(cols, -(-r // pb)), max(0, t // pb), min(rows, -(-b // pb))
        if c1 <= c0 or r1 <= r0:
            return True
        cum = self.pic_cum
        if cum[r1][c1] - cum[r0][c1] - cum[r1][c0] + cum[r0][c0] == 0:
            return True                                          # no picture block anywhere near
        xs, ys = np.arange(c0, c1) * pb, np.arange(r0, r1) * pb
        ox = np.clip(np.minimum(r, xs + pb) - np.maximum(l, xs), 0, pb)    # overlap per block, px
        oy = np.clip(np.minimum(b, ys + pb) - np.maximum(t, ys), 0, pb)
        lab = self.pic_lab[r0:r1, c0:c1]
        # a thin box (an 8 px progress bar) across a block border reaches only half its height
        # into each block: it counts when it reaches PIC_TOUCH or half its own size
        ty, tx = min(PIC_TOUCH, max(1, (b - t) // 2)), min(PIC_TOUCH, max(1, (r - l) // 2))
        touch = (lab > 0) & (oy[:, None] >= ty) & (ox[None, :] >= tx)
        if not touch.any():
            return True
        inside = (oy[:, None] * 2 >= pb) & (ox[None, :] * 2 >= pb)            # block centre inside
        for k in np.unique(lab[touch]):
            if np.count_nonzero((lab == k) & inside) < PIC_WHOLE * self.pic_size[k]:
                return False               # cuts through this picture: skip
        return True

    MAX_SNAPS = 8

    def _landing(self, geometry, scroll_rect):
        """Setting layer_fade_s:
        layer changes ease toward their new depth instead of switching at once. The easing itself
        runs in the drawing process, every drawn frame (renderer.step_layout; it
        ran here, in ~18 uneven steps a second, and a whole map crossed the pipe for each step).
        This returns where the new map must NOT ease but land at once, as boxes in map px: where
        a window moved, opened, closed or changed size (easing would leave a ghost of its depth
        behind), and the front window while its page scrolls (the layers move with the text).
        None = everything (first map, or too many boxes). Which window is in front is not a
        reason: switching windows eases. (Before: any such change anywhere, even a tooltip
        opening, and every window switch, made every running fade jump to its end.)"""
        new = dict(geometry)
        old = getattr(self, "geometry", None)
        self.geometry = new
        if old is None:
            return None
        out = []
        for h in set(old) | set(new):
            if old.get(h) != new.get(h):
                out += [self._clip(r) for r in (old.get(h), new.get(h)) if r is not None]
        if scroll_rect is not None:
            out.append(self._clip(scroll_rect))
        out = [r for r in out if r is not None]
        return None if len(out) > self.MAX_SNAPS else out

    def _page_parts(self, elems, wrect, tree):
        n_tree = len(tree)
        """page_read: inside the biggest element that has (almost) nothing inside it and covers
        at least a quarter of the window (a PDF page, an e-book, a remote desktop), parts read
        from the screen picture, one level per part above that element. Read again when the
        picture there changes, at most ~3 times a second."""
        if not getattr(self.s, "page_read", False) or self.last_frame is None:
            return []
        wl, wt, wr, wb = wrect
        warea = max(1, (wr - wl) * (wb - wt))
        best, barea = None, 0
        lt, leaves = getattr(self.scanner, "leaf_big", ([], set()))
        if lt is not tree:
            return []
        for i, ((l, t, r, b), d) in enumerate(elems[:n_tree]):
            if i not in leaves:
                continue
            area = (r - l) * (b - t)
            if r - l < 400 or b - t < 300 or area < 0.25 * warea or area <= barea:
                continue
            inner = sum((r2 - l2) * (b2 - t2) for (l2, t2, r2, b2), _ in elems
                        if l <= l2 and t <= t2 and r2 <= r and b2 <= b and (r2 - l2) * (b2 - t2) < area)
            if inner < 0.15 * area:
                best, barea = ((l, t, r, b), d), area
        if best is None:
            self.page_cache = None
            return []
        rect, d = best
        f = self.last_frame
        l, t, r, b = (max(0, v // SCALE) for v in rect)
        sig = hash(f[t:b:8, l:r:8].tobytes())
        now = time.perf_counter()
        c = self.page_cache
        if c is not None and c[0] == rect and (c[1] == sig or now - c[2] < 0.3):
            parts = c[3]
        else:
            try:
                parts = page_read.read(f, rect, SCALE)
            except Exception:
                parts = []
            self.page_cache = (rect, sig, now, parts)
        if getattr(self.s, "page_lift", False) and parts:
            # page_lift: a PDF/e-book page is one bare element near the window's bottom level
            # (SumatraPDF: level 1, parts reached 3), while a web page sits at the top level with the
            # deep scan above it (Chrome: 6, boxes up to 12). Put the page where a web page
            # sits and its parts above it, so both get the same room.
            d = max(d, self.s.max_element_levels)
            return [(rect, d)] + [(pr, d + lv) for pr, lv in parts]
        return [(pr, d + lv) for pr, lv in parts]

    def _made_from(self, wins, fg):
        """Everything the map is worked out from (besides the screen copy, which counts through the ink
        check's answers and, for a page read from the picture, not at all here: see _unchanged)."""
        s, sc = self.s, self.scanner
        tree, (lt, leaves) = sc.tree, getattr(sc, "leaf_big", ([], set()))
        return {"settings": {k: v for k, v in vars(s).items() if k != "media_rects"}, "windows": wins, "front": fg,
                "scroll": getattr(self, "scroll_total", 0), "ink": self.ink_ready, "frame": self.last_frame is None,
                "tree": tree, "leaves": (lt is tree, leaves), "hover": sc.hover, "focus": sc.focus,
                "local": self.local.result if self.local is not None else None,
                "side": self.side.result if self.side is not None else None,
                "cuts": self.ink.cache, "pictures": getattr(s, "media_rects", None)}

    def _unchanged(self, new):
        """True: this map would be the last one again (on a still page the same map would be
        worked out 8-10 times a second). Never while the page scrolls, while a box is held off a picture
        for a while (_media_ok), or while the page's parts are read from the picture (_page_parts)."""
        old = self.last_made_from
        if old is None or self.scrolled or self.measure or self.guard_held or self.page_cache is not None:
            return False
        if new["cuts"] is not old["cuts"]:                  # (a new dict with every new look for ink)
            return False
        p, q = old["pictures"], new["pictures"]
        if p is not q and (self.pic_off or not isinstance(p, np.ndarray) or not np.array_equal(p, q)):
            return False                                    # (pic_off: when a box was last kept off counts)
        for k, v in new.items():
            if k not in ("cuts", "pictures") and v is not old[k] and v != old[k]:
                return False
        seen = getattr(self, "scroll_seen", None) or {}
        now = [n for n in ("tree", "local", "side", "hover") if n in seen and seen[n][0] is not new[n]]
        if any(seen[n][1] != new["scroll"] for n in now):
            return False                                    # the same boxes again, but the old ones were moved along
        for n in now:
            self._scroll_since(n, new[n])                   # new scans count from this scroll position on
        return True

    def build(self):
        s = self.s
        now = time.perf_counter()
        if (self.get_frame is not None and s.element_depth and (getattr(s, "snap_edges", True) or self.measure)
                and now - getattr(self, "ink_at", 0.0) >= 0.2):        # text check at most 5 times a second
            self.ink_at = now
            f = self.get_frame()
            if f is not None and f.shape[:2] == self.map.shape:
                self.last_frame = f
                pic = getattr(s, "media_rects", None) if getattr(s, "media_guard", False) else None
                self.ink.update(f, pic if isinstance(pic, np.ndarray) and pic.any() else None)
                self.ink.trim_memo()
                self.ink_ready = True
        screen_b = (0, 0, self.W // SCALE, self.H // SCALE)
        wins = winapi.visible_windows(self.exclude)   # top first
        # occupancy test at 1/16 scale: windows completely hidden don't take a layer
        g = 16
        occ = np.zeros((self.H // g + 1, self.W // g + 1), bool)
        shown = []
        for hwnd, (l, t, r, b), cls in wins:
            sl = occ[max(0, t // g):max(0, b // g), max(0, l // g):max(0, r // g)]
            if sl.size and not sl.all():
                shown.append((hwnd, (l, t, r, b), cls))
                sl[...] = True
        shown.reverse()   # bottom first
        m = np.zeros_like(self.map)
        fg = self.scanner.tree_hwnd if s.element_depth else None
        geometry = tuple((h_, r_) for h_, r_, _ in shown)   # window places and sizes (not their order)
        self.scrolled = False
        frect = None
        if getattr(s, "scroll_follow", False) and fg is not None:
            frect = next((r_ for h_, r_, _ in shown if h_ == fg), None)
            if frect is not None:
                self._track_scroll(fg, frect)
        made_from = self._made_from(wins, fg)
        if self._unchanged(made_from):
            return
        self.guard_held = False
        layers = [("desktop", 0.0)]
        self.n_guarded = 0   # boxes skipped by media_guard in this map (log)
        parts = []        # page parts that can drift (drift.py), screen px
        side_parts = []   # drift_sides: parts across the active window (drift only), screen px
        level = 0
        top = 0.0
        for hwnd, rect, cls in shown:
            level += 1
            base = level * s.window_step_px
            c = self._clip(rect)
            if c is None:
                continue
            l, t, r, b = c
            m[t:b, l:r] = base
            top = max(top, base)
            name = "taskbar" if cls == "Shell_TrayWnd" else "window %d" % level
            layers.append((name, base))
            if cls != "Shell_TrayWnd":
                parts.append((l * SCALE, t * SCALE, r * SCALE, b * SCALE))
            if hwnd == fg:
                emax = base
                tree = self.scanner.tree
                dy = self._scroll_since("tree", tree)
                elems = [((r_[0], r_[1] + dy, r_[2], r_[3] + dy), d_) for r_, d_ in tree] if dy else list(tree)
                cap = s.max_element_levels
                lr = self.local.result if (self.local is not None and getattr(s, "deep_local", False)) else None
                self.n_local = 0
                if lr is not None and lr[0] == hwnd:
                    # deep scan around the mouse: its levels start where the page scan's level is
                    # at the container's centre, and may go LOCAL_EXTRA_LEVELS higher
                    _, (cl, ct, cr, cb), boxes = lr
                    cx, cy = (cl + cr) // 2, (ct + cb) // 2
                    start = max([min(d, cap) for (l0, t0, r0, b0), d in elems
                                 if l0 <= cx < r0 and t0 <= cy < b0] or [0])
                    dy = self._scroll_since("local", lr)   # scroll_follow: move with the page since the scan
                    elems += [((r_[0], r_[1] + dy, r_[2], r_[3] + dy), start + lv) for r_, lv in boxes]
                    self.n_local = len(boxes)
                    cap += LOCAL_EXTRA_LEVELS
                page = self._page_parts(elems, (l * SCALE, t * SCALE, r * SCALE, b * SCALE), tree)
                page_set = set(pr for pr, _ in page)
                self.n_page = len(page)
                if page and getattr(s, "page_lift", False):
                    cap = max(cap, s.max_element_levels + LOCAL_EXTRA_LEVELS)   # same room as the deep scan
                elems += page
                for erect, d in sorted(elems, key=lambda e: e[1]):
                    ec = self._clip(erect)
                    if ec is None:
                        continue
                    el, et, er, eb = ec
                    el, et, er, eb = max(el, l), max(et, t), min(er, r), min(eb, b)
                    if er <= el or eb <= et:
                        continue
                    if erect not in page_set:         # page_read parts already sit on blank lines
                        el, et, er, eb = self._snap((el, et, er, eb), (l, t, r, b))
                    if not self._media_ok((el, et, er, eb)):
                        self.n_guarded += 1
                        continue
                    v = base + min(d, cap) * s.element_step_px
                    np.maximum(m[et:eb, el:er], v, out=m[et:eb, el:er])
                    parts.append((el * SCALE, et * SCALE, er * SCALE, eb * SCALE))
                    emax = max(emax, v)
                if emax > base:
                    layers.append(("elements", emax))
                top = max(top, emax)
                sr = self.side.result if self.side is not None else None
                if sr is not None and sr[0] == hwnd:
                    # drift_sides: the same trimming, snapping and picture guard as the boxes above,
                    # but these only give the side drift something to move (no depth of their own)
                    sdy = self._scroll_since("side", sr)
                    for rr in sr[1]:
                        ec = self._clip((rr[0], rr[1] + sdy, rr[2], rr[3] + sdy) if sdy else rr)
                        if ec is None:
                            continue
                        el, et, er, eb = max(ec[0], l), max(ec[1], t), min(ec[2], r), min(ec[3], b)
                        if er <= el or eb <= et:
                            continue
                        el, et, er, eb = self._snap((el, et, er, eb), (l, t, r, b))
                        if self._media_ok((el, et, er, eb)):
                            side_parts.append((el * SCALE, et * SCALE, er * SCALE, eb * SCALE))
        if s.element_depth:
            hov = self.scanner.hover
            hdy = self._scroll_since("hover", hov)
            for rect, i in hov[-3:]:
                if hdy:
                    rect = (rect[0], rect[1] + hdy, rect[2], rect[3] + hdy)
                c = self._clip(rect)
                if c:
                    l, t, r, b = self._snap(c, screen_b)
                    if self._media_ok((l, t, r, b)):
                        m[t:b, l:r] += s.hover_lift_px / 3.0
            if self.scanner.focus:
                c = self._clip(self.scanner.focus)
                if c:
                    l, t, r, b = self._snap(c, screen_b)
                    if self._media_ok((l, t, r, b)):
                        m[t:b, l:r] += s.focus_lift_px
        landing = self._landing(geometry, frect if self.scrolled else None)
        if self.measure:
            self.cut_report = self.ink.report(m)
        self.parts = parts
        self.last_made_from = made_from
        if side_parts != self.side_parts:
            self.side_parts = side_parts
            self.side_ver += 1
        if layers == self.layers and np.array_equal(m, self.map):
            return     # nothing moved: don't send (and re-upload) the same 1 MB map again
        with self.snap_lock:
            self.snaps = None if (landing is None or self.snaps is None) else self.snaps + landing
            self.map = m
            self.layers = layers
            self.top_level = float(m.max())
            self.version += 1

    def run(self):
        while not self.stop_flag:
            if getattr(self.s, "paused", False):   # 3D paused: no work at all
                time.sleep(0.3)
                continue
            try:
                self.build()
            except Exception:
                pass
            time.sleep(0.1)
