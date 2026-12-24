"""DepthSbS: a side-by-side desktop that carries depth everywhere, for passive
stereo training while using the computer normally. Start with run.py,
which restores the mouse pointer even if this process crashes."""
import ctypes
import json
import os
import random
import sys
import time

try:
    import _winapi    # (has_data: a quick look into the workers' pipes)
except ImportError:
    _winapi = None
import numpy as np

from . import winapi
from .config import Settings, AI_SCOPES, ROOT

winapi.set_dpi_aware()

import glfw          # noqa: E402  (after DPI awareness)
import moderngl      # noqa: E402

import multiprocessing as mp                   # noqa: E402
from dataclasses import asdict                 # noqa: E402

from . import closing_notice, hud, workers     # noqa: E402
import threading                               # noqa: E402
from .hotkeys import Hotkeys, hard_exit, key_name        # noqa: E402
from .layout import SCALE                      # noqa: E402
from .layerfade import FadeTrack, merge_snaps  # noqa: E402
from .renderer import Renderer                 # noqa: E402
from .gpucapture import GpuCapture, ThreadedCapture             # noqa: E402
from .framebus import FrameBus                 # noqa: E402
from .auto import AutoTrainer, BLOCKS, CONTROLLED, MotionWatch, NoInputLog, is_active      # noqa: E402
from .dots import CUE_RGB, CUE_THICK, HiddenShapes, LEVELS, level_values      # noqa: E402
from .drift import PageDrift, beat, beat_no, SIZES as DRIFT_SIZES      # noqa: E402
from . import hunt_extra          # noqa: E402
from .tilt import TiltTrainer, tilt_px      # noqa: E402
from .typing_lens import LensView, TypingWatcher  # noqa: E402

# keys for values auto mode controls; they do nothing while auto runs
AUTO_LOCKED = {"depth_up", "depth_down", "ai_scope", "sparse", "dots"}
SOFT_SWITCH_S = 6.0     # soft_switch: AI EVERYWHERE's clay and SPARSE's outlines fade over this long
DOTS_FADE_S = 1.5       # soft_switch: the stereo dot texture fades in/out over this long


def smooth01(t):
    """Smoothstep: starts and ends gently."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)
# the speed + quality tweaks: on by default, off with --old (never saved); Ctrl+Alt+Y then flips them
TWEAKS = ("ai_follow_motion", "ai_fit_shape", "fast_finder", "ai_sharp_stills", "capture_skip_pointer",
          "fast_readback", "capture_thread", "skip_same")   # ai_light_model: slower on some GPUs

STALL_DUMP_S = 30.0      # watchdog: last resort if no Python thread can run for this long
KEEP_ALIVE_S = 0.25      # skip_same: with nothing to draw, a frame is still shown this often (so
#                          Windows keeps delivering desktop frames and the capture is known to be alive)
SMALL_EVERY = 1.0 / 15   # at most 15 half-size copies a second go to the analysis process
                         # (AI depth runs at ~12-15/s anyway; more copies were wasted work)


WHY_SHOWN = {} if os.environ.get("DEPTHSBS_WHY") else None      # test aid, see loop()
# Self-capture guard: once a second, check_capture asks Windows whether the overlay is still hidden
# from screen capture and hides it again if not. (A guess from the pixels, "both
# screen halves look alike", paused the overlay instead; it fired on dark film scenes. Measured:
# no pixel test separated real self-capture from films and text pages.)


class LoopSampler:
    """Where the time goes, written to the log once a minute ("load, last 60 s: ...") and at the stop.
    50 times a second the line the drawing thread is at is noted; once a minute the processor time
    of this process's threads, of the helper processes and of the whole computer is read, and the
    processor's clock as Windows reports it. Cost about 0.1% of a core.
     on the real screen (busy chip, warm processor) the time goes elsewhere than in
    background runs, and only a real run shows where. Written every minute because the quit key ends
    the app the hard way when the shutdown takes over 1.5 s (then no stop summary is written)."""

    def __init__(self, thread_id, procs=(), log=None, period=0.02, every=60.0):
        from collections import Counter
        self.tid, self.period, self.every, self.stop, self.log = thread_id, period, every, False, log
        self.procs = list(procs)                       # (name, pid) of the helper processes
        self.lines, self.steps, self.n = Counter(), Counter(), 0
        self.k32 = ctypes.WinDLL("kernel32")           # (own copy: its call types are set here)
        self.k32.OpenThread.restype = self.k32.OpenProcess.restype = ctypes.c_void_p
        self.k32.OpenThread.argtypes = self.k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        self.k32.GetThreadTimes.argtypes = self.k32.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
        self.k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self.every = float(os.environ.get("DEPTHSBS_LOAD_S", every))      # (tests: a shorter time)
        # speed check: the same small piece of work (0.5 MB checksum, off the Python lock) every 2 s;
        # the quickest of a minute shows how fast the processor really runs just then
        import zlib
        self.blob, self.crc, self.fixed, self.fixed0 = bytes(range(256)) * 2048, zlib.crc32, None, None
        self.before = self._read()
        threading.Thread(target=self._run, daemon=True, name="sampler").start()

    def _busy(self, opener, getter, ident):
        """Processor seconds used so far by a thread or process; None if it can't be read."""
        h = opener(0x0800 if opener == self.k32.OpenThread else 0x1000, 0, ident)    # ..._QUERY_LIMITED_INFORMATION
        if not h:
            return None
        t = (ctypes.c_uint64 * 4)()
        ok = getter(h, ctypes.byref(t, 0), ctypes.byref(t, 8), ctypes.byref(t, 16), ctypes.byref(t, 24))
        self.k32.CloseHandle(h)
        return (t[2] + t[3]) / 1e7 if ok else None

    def _read(self):
        d = {"at": time.perf_counter(), "me": time.process_time(), "threads": {}, "procs": {}}
        for t in threading.enumerate():
            v = self._busy(self.k32.OpenThread, self.k32.GetThreadTimes, t.native_id or 0)
            if v is not None:
                d["threads"][(t.name, t.native_id)] = v
        for name, pid in self.procs:
            d["procs"][name] = self._busy(self.k32.OpenProcess, self.k32.GetProcessTimes, pid)
        t = (ctypes.c_uint64 * 3)()                    # idle, kernel (with idle), user: summed over all cores
        if self.k32.GetSystemTimes(ctypes.byref(t, 0), ctypes.byref(t, 8), ctypes.byref(t, 16)):
            d["sys"] = (t[0] / 1e7, (t[1] + t[2]) / 1e7)
        return d

    def _clock(self):
        """(now, most) MHz averaged over the cores, as Windows reports it; None if unavailable."""
        try:
            n = os.cpu_count() or 1
            buf = (ctypes.c_uint32 * (6 * n))()        # Number, MaxMhz, CurrentMhz, MhzLimit, 2 idle states
            if ctypes.WinDLL("powrprof").CallNtPowerInformation(11, None, 0, buf, ctypes.sizeof(buf)) != 0:
                return None
            return sum(buf[6 * i + 2] for i in range(n)) / n, sum(buf[6 * i + 1] for i in range(n)) / n
        except Exception:
            return None

    def _run(self):
        me = os.path.abspath(__file__)
        t_rep = time.perf_counter()
        while not self.stop:
            time.sleep(self.period)
            f = sys._current_frames().get(self.tid)
            if f is None:
                continue
            self.lines[(os.path.basename(f.f_code.co_filename), f.f_lineno, f.f_code.co_name)] += 1
            while f is not None:
                if f.f_code.co_name == "loop" and os.path.abspath(f.f_code.co_filename) == me:
                    self.steps[f.f_lineno] += 1
                    break
                f = f.f_back
            self.n += 1
            if self.n % 100 == 1:
                t0 = time.perf_counter()
                self.crc(self.blob)
                d = (time.perf_counter() - t0) * 1000
                self.fixed = d if self.fixed is None else min(self.fixed, d)
            if self.log is not None and time.perf_counter() - t_rep >= self.every:
                t_rep = time.perf_counter()
                try:
                    self.log(self.report())
                except Exception as e:
                    self.log("load report failed: %r" % (e,))

    def report(self, top=10):
        """The time since the last report (the counters start anew)."""
        import linecache
        now, was = self._read(), self.before
        self.before = now
        span = max(1e-3, now["at"] - was["at"])
        lines, steps, n = self.lines, self.steps, max(1, self.n)
        from collections import Counter
        self.lines, self.steps, self.n = Counter(), Counter(), 0
        pc = lambda v: "%.0f%%" % (v / span * 100)                      # share of one core
        th = sorted(((v - was["threads"].get(k, 0.0), k[0]) for k, v in now["threads"].items()), reverse=True)
        mine = now["me"] - was["me"]
        rest = mine - sum(v for v, _ in th)
        out = ["load, last %.0f s: this process %s of a core (%s; threads not ours, e.g. the graphics driver's: %s)" % (
            span, pc(mine), ", ".join("%s %s" % (name, pc(v)) for v, name in th if v / span >= 0.005), pc(max(0.0, rest)))]
        for name, v in now["procs"].items():
            w = was["procs"].get(name)
            if v is not None and w is not None:
                out.append("%s process %s" % (name, pc(v - w)))
        if "sys" in now and "sys" in was:
            idle, total = now["sys"][0] - was["sys"][0], now["sys"][1] - was["sys"][1]
            if total > 0:
                out.append("whole computer %.0f%% busy" % ((1 - idle / total) * 100))
        if self.fixed is not None:
            if self.fixed0 is None:
                self.fixed0 = self.fixed
            out.append("speed check: the same piece of work took %.2f ms (at the start %.2f)" % (self.fixed, self.fixed0))
            self.fixed = None
        ck = self._clock()
        if ck:
            out.append("processor clock as Windows names it %.1f of %.1f GHz" % (ck[0] / 1000, ck[1] / 1000))
        out.append("drawing thread by step of loop(): " + ", ".join(
            "%.0f%% L%d `%s`" % (c / n * 100, ln, linecache.getline(__file__, ln).strip()[:44])
            for ln, c in steps.most_common(top)))
        out.append("by line: " + ", ".join("%.0f%% %s:%d %s" % (c / n * 100, k[0], k[1], k[2])
                                           for k, c in lines.most_common(top)))
        return " | ".join(out)


class PipeSender:
    """Sends to a helper process from a thread of its own, so the drawing thread never waits for a
    helper.  (thread places in the log): the layout process was sending its 1 MB map
    while the drawing thread was sending it a "media" note; the pipe holds 8 KB, so each waited for
    the other to read, for good: "drawing loop stalled", hard exit. Messages go out in the order
    given; one with a key replaces an older one with the same key that has not gone out yet."""

    def __init__(self, conn, name):
        from collections import deque
        self.conn, self.items, self.dead = conn, deque(), False
        self.lock, self.wake, self.idle = threading.Lock(), threading.Event(), threading.Event()
        self.idle.set()
        threading.Thread(target=self._run, daemon=True, name=name).start()

    def send(self, msg, key=None):
        if self.dead:
            return
        with self.lock:
            if key is not None:
                for i, (k, _) in enumerate(self.items):
                    if k == key:
                        self.items[i] = (key, msg)
                        break
                else:
                    self.items.append((key, msg))
            else:
                self.items.append((None, msg))
            self.idle.clear()
        self.wake.set()

    def _run(self):
        while True:
            self.wake.wait()
            with self.lock:
                if not self.items:
                    self.wake.clear()
                    self.idle.set()
                    continue
                _, msg = self.items.popleft()
            try:
                self.conn.send(msg)               # may wait for the helper: on this thread only
            except (BrokenPipeError, OSError):    # the helper is gone
                self.dead = True
                with self.lock:
                    self.items.clear()
                    self.idle.set()
                return

    def flush(self, timeout):
        """Waits until everything has gone out (or the time is up)."""
        return self.idle.wait(timeout)


class AnalysisState:
    """Latest results received from the analysis process."""

    def __init__(self):
        self.ai = None
        self.ai_rect = (0.0, 0.0, 1.0, 1.0)
        self.guide = None
        self.ai_ms = 0.0
        self.ai_device = None
        self.error = None
        self.mask = None
        self.mask_shape_px = None
        self.anchor_cands = None
        self.plain = None
        self.plain_shape_px = None
        self.rate = 0.0


class LayoutState:
    """Latest interface depth map received from the layout process."""

    def __init__(self, W, H):
        self.map = np.zeros((H // SCALE, W // SCALE), np.float32)
        self.layers = [("desktop", 0.0)]
        self.top_level = 0.0
        self.version = 0
        self.n_elements = 0
        self.error = None
        self.parts = []          # rects (screen px) that can drift (drift.py)
        self.side_parts = []     # drift_sides: page parts found across the whole active window (drift only)
        self.snaps = None        # boxes (map px) that land at once in the next upload; None = all
        self.fade = FadeTrack()  # depth of single points while layers fade (layerfade.py)

LOG = os.path.join(ROOT, "depthsbs.log")
STOP_PATH = os.path.join(ROOT, "stop.request")      # written by the DepthSbS window to end a run
LOG_MAX = 5 * 1024 * 1024                          # the log starts anew (old one kept as .old) past this


def log(*a):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n")


def save_png(path, rgb):
    """Minimal PNG writer (no extra packages) for test snapshots."""
    import struct
    import zlib
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Anchor:
    __slots__ = ("x", "y", "offset", "born", "life", "disp", "rgb", "disp_at")

    def __init__(self, x, y, offset, life):
        self.x, self.y, self.offset, self.born, self.life = x, y, offset, time.perf_counter(), life
        self.disp, self.rgb, self.disp_at = 0.0, (0.5, 0.5, 0.5), -1.0   # cached depth + ink (anchor_look)

    def alpha(self, now):
        t = now - self.born
        fade = 0.6
        if t < fade:
            return t / fade
        if t > self.life - fade:
            return max(0.0, (self.life - t) / fade)
        return 1.0


class App:
    keys_told = False    # shortcuts another program owns were reported
    tt = None        # tilt training and view switching (tilt mode only)

    def __init__(self, test_seconds=None, snapshot=None, overrides=None, test_cmds=None):
        self.s = Settings.load()
        saved = Settings.load()
        for k, v in (overrides or {}).items():
            setattr(self.s, k, v)
        # values set for this run only (--new, tests): the file keeps its own values
        self.pinned = {k: getattr(saved, k) for k in (overrides or {}) if hasattr(saved, k)}
        # photo/video depth is locked at its default for consistent training
        # (its Ctrl+Alt+PgUp/PgDn keys were removed). Only a --set for tests changes it.
        if "ai_range_px" not in (overrides or {}):
            self.s.ai_range_px = Settings().ai_range_px
        self.tweak_key = any(k in TWEAKS for k in (overrides or {}))
        self.test_cmds = sorted(test_cmds or [])
        self.W, self.H = winapi.screen_size()
        self.test_seconds = test_seconds
        self.snapshot = snapshot
        self.paused = False
        self.frame = None
        self.cursor_xy = (self.W // 2, self.H // 2)
        self.cursor_cache = {}
        self.cursor_handle = None
        self.cursor_hot = (0, 0)
        self.anchors = []
        self.layout_focus = None   # focused element rect from the element scanner
        self.hud_until = 0.0
        self.hud_message = None
        self.hud_dirty = True
        self.started = time.perf_counter()
        self.fps = 0.0
        self.shown_ps = None         # skip_same: frames really shown in the last second
        self.closing = False
        self.flash_until = 0.0
        # auto mode: self.manual keeps your own values of what auto controls; settings.json
        # always stores those, never the values auto is running
        self.auto = AutoTrainer(load=not test_seconds, cycle=self.s.auto_cycle)
        self.auto.configure(self.s.plan_order, self.s.plan_minutes, self.s.block_depth, self.s.depth_rise_pct)
        self.no_input = None if test_seconds or not self.s.no_input_log else NoInputLog()   # notes hours counted while maybe asleep
        self.motion = MotionWatch()      # "is something playing" for auto's clock
        # tilt mode: parallel / cross halves of each block and tilt training (tilt.py)
        self.tt = None
        self.eyes_view, self.eyes_until = None, 0.0     # the view the eye drawing showed last
        self.own_parallel = self.s.parallel      # your own view: what settings.json keeps
        if self.s.auto_views or self.s.tilt_train:
            self.tt = TiltTrainer(persist=not test_seconds, views=self.s.auto_views, tilt=self.s.tilt_train)
            self.tt.switch_s = max(0.0, float(self.s.view_switch_minutes or 0.0)) * 60.0
        self.manual = {k: getattr(self.s, k) for k in CONTROLLED}
        self.auto_flash = None
        self.media_frac = 0.0
        if self.s.auto_mode:
            self.auto_flash = self.auto.start(self.s.depth_gain, self.s.auto_block_minutes)
            self.apply_auto(self.auto.update(0.0, False, 0.0, self.s.auto_block_minutes)[0], send=False)
        self.shapes = HiddenShapes(self.s.px_to_arcmin(1.0, self.W, self.H))
        self.drift = PageDrift(self.s.px_to_arcmin(1.0, self.W, self.H), (self.W, self.H))
        self.drift_side = PageDrift(self.s.px_to_arcmin(1.0, self.W, self.H), (self.W, self.H), sides=True)
        self.drift_now = (None, 0.0, False, None, 0.0)   # (rect, px, text only, side rect, side px) this frame
        # quick shifts (setting quick_shifts): FINE-sized, fast, jumping from part to part, two at once
        # (near where you work and away); picture / word shifts (setting hunt_extra, hunt_extra.py)
        apx = self.s.px_to_arcmin(1.0, self.W, self.H)
        self.quick_on = bool(getattr(self.s, "quick_shifts", False))
        self.quick = self.quick_side = None
        self.quick_now = (None, 0.0, None, 0.0)
        if self.quick_on:
            self.quick = PageDrift(apx, (self.W, self.H), hunt=True)
            self.quick_side = PageDrift(apx, (self.W, self.H), sides=True, hunt=True)
        extra = getattr(self.s, "hunt_extra", "") or ""
        self.pic_drift = (hunt_extra.PictureDrift(apx, (self.W, self.H), self._hunt_ai)
                          if extra in ("pictures", "auto") else None)
        self.word_drift = (hunt_extra.WordDrift(apx, (self.W, self.H), lambda: self.small)
                           if extra in ("words", "auto") else None)
        self.drift3 = self.pic_drift or self.word_drift
        self.drift3_now = (None, 0.0, None)              # picture/word shift this frame: (rect, px, band)
        # spread shifts (setting shift_spread): words anywhere in view, not near the mouse
        n = max(0, min(hunt_extra.SPREAD_MAX, int(getattr(self.s, "shift_spread", 0) or 0))) if self.quick_on else 0
        self.spread = [hunt_extra.SpreadWordDrift(apx, (self.W, self.H), lambda: self.small,
                                                  lambda: [d.cur["rect"] for d in self.spread if d.cur],
                                                  get_ai=self._hunt_ai)
                       for _ in range(n)]
        self.spread_now = []
        self.word_px, self.word_req = {}, None     # full-size copies of spots for the word shifts
        for d in [self.word_drift, *self.spread]:
            if d is not None:
                d.get_full = self._word_pixels
        clamp = lambda v: max(0.05, min(4.0, float(v)))
        for d in (self.quick, self.quick_side):
            if d is not None:
                d.scale = clamp(getattr(self.s, "quick_shift_scale", 1.0))
        for d in [self.word_drift, *self.spread]:
            if d is not None:
                d.scale = clamp(getattr(self.s, "word_shift_scale", 1.0))
        for d in (self.drift, self.drift_side, self.quick, self.quick_side, self.word_drift, self.pic_drift, *self.spread):
            if d is not None:
                d.shared = bool(getattr(self.s, "shared_beat", False))
        for d in [self.word_drift, self.pic_drift, *self.spread]:
            if d is not None:
                d.clear = bool(getattr(self.s, "word_clear", False))
                d.pic_big = bool(getattr(self.s, "picture_bigger", False))
        self.plain_obj = None
        self.last_tick = time.perf_counter()
        self.ai_weight = 1.0      # 0.35..1: AI depth fades back when it can't keep up with video
        self.aiw = {"t0": time.perf_counter(), "sent": 0, "got": 0, "target": 1.0}

    def block_minutes(self):
        """Minutes of the running auto block (its own plan_minutes, or auto_block_minutes)."""
        return self.auto.minutes_for(self.auto.block, self.s.auto_block_minutes)

    def save_settings(self):
        if self.test_seconds:   # automated tests never touch your settings
            return
        o = dict(self.manual) if self.s.auto_mode else {}
        if self.tt:
            o["parallel"] = self.own_parallel
        o.update(self.pinned)
        self.s.save(o)

    def apply_auto(self, values, send=True):
        """Put auto's current values into effect; workers hear about it only when something
        other than depth (which is drawn here) changed."""
        s = self.s
        changed = False
        for k, v in values.items():
            if getattr(s, k) != v:
                if k != "depth_gain":
                    changed = True
                setattr(s, k, v)
        if changed:
            self.hud_dirty = True
            if send:
                self.send_settings()

    # ------------------------------------------------------------ setup
    def setup(self):
        # drawing comes first: above other programs' normal priority, so frames never wait
        # behind background work (a build, a download); it needs little CPU, so others barely notice
        if not winapi.set_priority(winapi.ABOVE_NORMAL_PRIORITY_CLASS, render_thread=True):
            log("could not raise drawing priority")
        if not glfw.init():
            raise RuntimeError("glfw init failed")
        glfw.window_hint(glfw.DECORATED, False)
        glfw.window_hint(glfw.FLOATING, True)
        glfw.window_hint(glfw.MOUSE_PASSTHROUGH, True)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
        glfw.window_hint(glfw.FOCUSED, False)
        glfw.window_hint(glfw.RESIZABLE, False)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        # Created hidden and one pixel taller than the screen: a window that exactly covers the
        # monitor can be switched by Windows into a full-screen mode that ignores the
        # "hide from capture" flag, so the app would capture itself (windows within windows).
        glfw.window_hint(glfw.VISIBLE, False)
        self.win = glfw.create_window(self.W, self.H + 1, "DepthSbS", None, None)
        glfw.set_window_pos(self.win, 0, 0)
        glfw.make_context_current(self.win)
        mode = glfw.get_video_mode(glfw.get_primary_monitor())
        hz = mode.refresh_rate if mode else 60
        every = max(1, round(hz / self.s.max_fps)) if self.s.max_fps > 0 else 1
        glfw.swap_interval(every)
        self.refresh_s = every / float(hz)   # time between two shown frames
        self.hz, self.every, self.slow_s = hz, every, 0
        log("screen %d Hz, drawing every %d refresh(es) = %.0f fps" % (hz, every, hz / every))
        self.hwnd = glfw.get_win32_window(self.win)
        self.excluded = winapi.make_overlay(self.hwnd, self.s.overlay_alpha)
        if not self.excluded:
            raise RuntimeError("Windows refused to hide the overlay from capture (needs Windows 10 2004+)")
        glfw.show_window(self.win)
        winapi.make_overlay(self.hwnd, self.s.overlay_alpha)
        self.ctx = moderngl.create_context()
        self.r = Renderer(self.ctx, (self.W, self.H))
        self.r.set_keep_ratio(self.s.keep_ratio)
        self.gcap = None
        self.cam = None
        self.start_capture()
        self.small = None            # latest half-size RGB copy of the desktop
        self.small_due = True        # a new desktop frame arrived since the last copy
        self.small_at = 0.0
        # skip_same: a frame is drawn and shown only when something in it changed
        self.frame_new = True        # a new desktop picture arrived since the picture was last made
        self.lineup_due = True       # ... and the AI depth has not been lined up with it yet
        self.force_present = True    # show a frame whatever happens (start, resume)
        self.shown_sig = None        # pointer, HUD, lens... as last shown
        self.last_present = 0.0
        self.bus = FrameBus((self.H // 2, self.W // 2, 3))
        self.mag = winapi.Magnifier()
        if self.s.hide_pointer:
            self.mag.hide()
        self.analyzer = AnalysisState()
        self.layout = LayoutState(self.W, self.H)
        sd = asdict(self.s)
        self.an_conn, child_a = mp.Pipe()
        self.lo_conn, child_l = mp.Pipe()
        self.an_send, self.lo_send = PipeSender(self.an_conn, "to analysis"), PipeSender(self.lo_conn, "to layout")
        self.procs = [
            mp.Process(target=workers.analysis_worker, args=(child_a, sd, self.bus.name, self.bus.shape),
                       daemon=True, name="analysis"),
            mp.Process(target=workers.layout_worker, args=(child_l, sd, (self.W, self.H), [int(self.hwnd)],
                                                           self.bus.name, self.bus.shape),
                       daemon=True, name="layout"),
        ]
        for p, cls in zip(self.procs, (winapi.ABOVE_NORMAL_PRIORITY_CLASS, winapi.BELOW_NORMAL_PRIORITY_CLASS)):
            p.start()
            winapi.set_process_priority(p.pid, cls)   # from its first moment, not after its imports
        if self.tweak_key:
            from . import hotkeys
            hotkeys.BINDINGS.append((hotkeys.MOD_CONTROL | hotkeys.MOD_ALT, ord("Y"), "tweaks",
                                     "Ctrl+Alt+Y  new tweaks on/off"))
        from . import hotkeys
        if self.s.tilt_train:
            hotkeys.BINDINGS += hotkeys.TILT_BINDINGS
        hotkeys.BINDINGS[:] = hotkeys.with_keys(hotkeys.BINDINGS, dict(self.s.keys or {}))
        self.hotkeys = Hotkeys()
        self.hotkeys.start()
        self.typing = TypingWatcher(self.s.lens_hold_s)
        self.typing.start()
        self.lens = LensView((self.W, self.H))
        self.lens_diag = [0, 0, 0]
        self.heartbeat = time.perf_counter()
        threading.Thread(target=self.watchdog, daemon=True, name="watchdog").start()
        self.last_new_frame = time.perf_counter()
        self.capture_restarts = 0
        self.layout_version = -1
        self.ai_obj = None
        self.mask_obj = None
        self.started = time.perf_counter()
        log("start", self.W, self.H, "GL", self.ctx.info["GL_RENDERER"])
        self.show_hud("DepthSbS started")
        if self.auto_flash:
            self.flash(*self.auto_flash, seconds=4.0)
        if self.tt and self.s.auto_views and self.s.view_eyes and self.s.view_eyes_s > 0.0:
            for parallel in (True, False):
                hud.render_eyes(parallel)
        self.last_tick = time.perf_counter()

    # ------------------------------------------------------------ depth at a point (mirrors the shader)
    def disparity_at(self, x, y, with_ai=True):
        s = self.s
        lm = self.layout.map
        row, col = min(lm.shape[0] - 1, max(0, y // SCALE)), min(lm.shape[1] - 1, max(0, x // SCALE))
        fade = float(getattr(s, "layer_fade_s", 0.0))
        now = time.perf_counter()
        if self.layout.fade.active(now, fade):     # layers on their way: the depth shown right now
            d = self.layout.fade.at(row, col, now, fade)
        else:
            d = float(lm[row, col])
        a = self.analyzer
        if with_ai and s.ai_scope != "off" and a.ai is not None and a.mask is not None:
            u, v = x / self.W, y / self.H
            x0, y0, x1, y1 = a.ai_rect
            if x0 <= u <= x1 and y0 <= v <= y1:
                Hp, Wp = a.mask_shape_px
                mr = min(a.mask.shape[0] - 1, int(v * (self.H / 4) / Hp * a.mask.shape[0]))
                mc = min(a.mask.shape[1] - 1, int(u * (self.W / 4) / Wp * a.mask.shape[1]))
                m = min(1.0, max(0.0, (float(a.mask[mr, mc]) - 0.3) / 0.4))
                ai = a.ai
                ar = min(ai.shape[0] - 1, int((v - y0) / (y1 - y0) * ai.shape[0]))
                ac = min(ai.shape[1] - 1, int((u - x0) / (x1 - x0) * ai.shape[1]))
                d += m * s.ai_range_px * self.ai_weight * (float(ai[ar, ac]) - 0.5)
        d *= s.depth_gain
        rect, px, text_only, rect2, px2 = self.drift_now     # drifting page parts (not scaled by gain)
        r3, p3, band3 = self.drift3_now
        r4, p4, r5, p5 = self.quick_now
        for r_, p_ in ((rect, px), (rect2, px2)):
            if r_ and p_ and not text_only and r_[0] <= x < r_[2] and r_[1] <= y < r_[3]:
                d += p_
        for r_, p_ in ((r3 if band3 is None else None, p3), (r4, p4), (r5, p5)):   # (a picture band: skipped)
            if r_ and p_ and r_[0] <= x < r_[2] and r_[1] <= y < r_[3]:
                d += p_
        return d

    @staticmethod
    def _toward(v, target, step):
        """Move v toward target by at most step (soft_switch fades)."""
        return min(target, v + step) if v < target else max(target, v - step)

    def _reset_shifts(self, now):
        """Quick and picture/word shifts start over (tilt measuring, Ctrl+Alt+D)."""
        for d in (self.quick, self.quick_side, self.pic_drift, self.word_drift, *getattr(self, "spread", ())):
            if d is not None:
                d.reset(now)
        self.spread_now = []
        self.drift3_now, self.quick_now = (None, 0.0, None), (None, 0.0, None, 0.0)

    def update_drift(self, now):
        spread = getattr(self, "spread", ())     # (stand-in apps in older tests have none)
        if self.tt and self.tt.cal:          # measuring the tilt: nothing else may pull the picture apart
            if self.drift_now[0] is not None or self.drift_now[3] is not None:
                self.drift.reset(now)
                self.drift_side.reset(now)
            self.drift_now = (None, 0.0, False, None, 0.0)
            self._reset_shifts(now)
            self.r.set_drift(None, 0.0)
            self.r.set_spread([])
            return
        """Drifting page parts (drift.py): only while auto runs with the setting on."""
        s = self.s
        if s.drift and s.auto_mode and self.auto.block:
            caret = self.typing.caret
            focus = ((caret[0] + caret[2]) // 2, (caret[1] + caret[3]) // 2) if caret else self.cursor_xy
            dblock = self.auto.block
            if self.quick_on and dblock == "fine":
                dblock = None              # quick shifts: in FINE they replace the slow drifts
            # parts a shift is changing right now are not picked by the slow drifts either
            # (not the spread words: they give way instead, so the other shifts pick as before)
            busy = [d.cur["rect"] for d in (self.quick, self.quick_side, self.drift3) if d is not None and d.cur]
            side_cur = self.drift_side.cur["rect"] if (getattr(s, "drift_sides", False) and self.drift_side.cur) else None
            clear = lambda q: all(q[2] <= m[0] or q[0] >= m[2] or q[3] <= m[1] or q[1] >= m[3] for m in busy)
            # (and not the side drift's part: the side drift already avoids the middle one's)
            mbusy = busy + ([side_cur] if side_cur else [])
            mclear = lambda q: all(q[2] <= m[0] or q[0] >= m[2] or q[3] <= m[1] or q[1] >= m[3] for m in mbusy)
            # the lists of parts are read only by a shift that picks a new part in this very frame
            # (PageDrift.update): made only then
            due = lambda d, b: b in DRIFT_SIZES and d.cur is None and (d.next_at is None or now >= d.next_at)
            mparts = self.layout.parts if (not mbusy or not due(self.drift, dblock)) else [
                q for q in self.layout.parts if mclear(q)]
            rect, px = self.drift.update(now, dblock, mparts, focus)
            rect2, px2 = None, 0.0
            if getattr(s, "drift_sides", False):
                # the side drift: same rules, parts away from where you work, never overlapping the
                # middle drift's part (its own pick, so the middle drift runs exactly as before)
                mid = self.drift.cur["rect"] if self.drift.cur else None
                pool = [] if not due(self.drift_side, dblock) else [
                    q for q in self.layout.parts + self.layout.side_parts
                    if (mid is None or q[2] <= mid[0] or q[0] >= mid[2] or q[3] <= mid[1] or q[1] >= mid[3])
                    and clear(q)]
                rect2, px2 = self.drift_side.update(now, dblock, pool, focus)
            # dots block: only the text drifts, never the plain areas that carry the dots
            self.drift_now = (rect, px, self.auto.block == "dots", rect2, px2)
            # quick and picture/word shifts: always FINE-sized; never during the dots block
            sblock = None if self.auto.block == "dots" else "fine"
            overlap = lambda a, m: not (a[2] <= m[0] or a[0] >= m[2] or a[3] <= m[1] or a[1] >= m[3])
            sp_run = [d.cur["rect"] for d in spread if d.cur]
            pref = lambda pool: [q for q in pool if not any(overlap(q, m) for m in sp_run)] or pool
            free = lambda taken: [q for q in self.layout.parts + self.layout.side_parts
                                  if all(q[2] <= m[0] or q[0] >= m[2] or q[3] <= m[1] or q[1] >= m[3] for m in taken)]
            # parts already changing (slow drifts, and shifts that are running) are never picked again
            taken = [q for q in (rect, rect2) if q] + [d.cur["rect"] for d in (self.quick, self.quick_side, self.drift3)
                                                        if d is not None and d.cur]
            if self.quick_on:
                r4, p4 = self.quick.update(now, sblock, pref(free(taken)) if due(self.quick, sblock) else [], focus)
                taken += [r4] if r4 else []
                r5, p5 = self.quick_side.update(now, sblock, pref(free(taken)) if due(self.quick_side, sblock) else [], focus)
                taken += [r5] if r5 else []
                self.quick_now = (r4, p4, r5, p5)
            if self.drift3 is not None:
                if self.drift3.cur is None:      # a new pick: a picture when one is on screen ("auto")
                    box = (hunt_extra.media_box(self._hunt_ai()[2], (self.W, self.H))
                           if self.pic_drift is not None else None)
                    use = self.pic_drift if (box or self.word_drift is None) else self.word_drift
                    if use is not self.drift3:
                        nxt = self.drift3.next_at
                        self.drift3 = use
                        self.drift3.next_at = nxt     # keeps the pace when it changes kind
                    # (the picture shift changes the whole photo: not while a slow drift holds part of it)
                    pool3 = (([box] if box and not any(overlap(box, m) for m in taken) else [])
                             if self.drift3 is self.pic_drift else pref(free(taken)) if due(self.drift3, sblock) else [])
                else:
                    pool3 = []
                r3, p3 = self.drift3.update(now, sblock, pool3, focus)
                self.drift3_now = (r3, p3, self.drift3.band if (r3 and self.drift3.cur) else None)
                taken += [r3] if (r3 and self.drift3.cur) else []
            # shift_spread: words anywhere in view, each on a part nothing else is changing. They
            # come last and give way: a spread word inside a part another change just took ends
            # (blocking whole paragraphs left the near shifts few parts to pick)
            for d in spread:
                if d.cur and any(overlap(d.cur["rect"], m) for m in taken):
                    d.reset(now)
                    d.gave_way = getattr(d, "gave_way", 0) + 1
            self.spread_now = []
            for d in spread:
                d.blocked = taken            # (picture patches ignore the parts list: see _pick_picture)
                rs, ps = d.update(now, sblock, free(taken) if due(d, sblock) else [], focus)
                if rs and d.cur and d.cur["born"] == now:
                    d.started = getattr(d, "started", 0) + 1
                if rs:
                    taken.append(rs)
                    self.spread_now.append((rs, ps, d.band if d.cur else None))
        else:
            self.drift_now = (None, 0.0, False, None, 0.0)
            self.drift3_now, self.quick_now = (None, 0.0, None), (None, 0.0, None, 0.0)
            self.spread_now = []
        self.r.set_drift(*self.drift_now, *self.drift3_now, *self.quick_now)
        if spread or getattr(self.r, "spread_state", None):
            self.r.set_spread(self.spread_now)

    def _word_pixels(self, rect):
        """Word shifts: a full-size copy of rect (asked once, ready a frame or two later), or None."""
        if not hasattr(self.r, "request_region"):
            return False                     # (stand-in renderers in tests: the half-size way)
        if rect is None:
            return None                      # (just asking whether full-size copies exist)
        e = self.word_px.get(tuple(rect))
        if e is not None:
            return e[1]
        if self.word_req is None:
            if self.r.request_region(rect, int(self.prof["n"])):
                self.word_req = tuple(rect)
        return None

    def _word_pixels_poll(self, frame_no):
        if getattr(self, "word_req", None) is None or not hasattr(self.r, "fetch_region"):
            return
        got = self.r.fetch_region(frame_no)
        if got is not None:
            now = time.perf_counter()
            self.word_px = {k: v for k, v in self.word_px.items() if now - v[0] < 1.0}
            self.word_px[self.word_req] = (now, got[1])
            self.word_req = None
        elif self.r.region_req is None:      # dropped (too old)
            self.word_req = None

    def _hunt_ai(self):
        """Picture shifts: (AI map, its screen rect, the media mask cut to the screen) or Nones."""
        a = self.analyzer
        if a.ai is None or a.mask is None or not a.mask_shape_px or self.s.ai_scope == "off":
            return None, None, None
        Hp, Wp = a.mask_shape_px
        mh = max(1, int(round(a.mask.shape[0] * (self.H / 4) / Hp)))
        mw = max(1, int(round(a.mask.shape[1] * (self.W / 4) / Wp)))
        return a.ai, a.ai_rect, a.mask[:mh, :mw]

    # ------------------------------------------------------------ HUD
    def show_hud(self, message=None, seconds=None):
        if not self.s.hud and message is None:
            return
        self.hud_message = message
        self.hud_until = time.perf_counter() + (seconds or self.s.hud_seconds)
        self.hud_dirty = True

    def build_hud(self):
        s = self.s
        am = lambda px: s.px_to_arcmin(px, self.W, self.H)
        g = s.depth_gain
        lines = [
            "%s view    depth x%.2f" % ("PARALLEL" if s.parallel else "CROSS", g),
            "window layer %.2f px (%.1f')   element %.2f px (%.1f')" % (
                s.window_step_px * g, am(s.window_step_px * g), s.element_step_px * g, am(s.element_step_px * g)),
            "AI %s  range %.1f px (%.1f')  %s" % (
                s.ai_scope, s.ai_range_px * g, am(s.ai_range_px * g), "sparse" if s.sparse else "full"),
            "anchors %s   elements %s   cursor on surface %s" % (
                "on" if s.anchors else "off", "on" if s.element_depth else "off",
                "on" if s.cursor_on_surface else "off"),
        ]
        if self.tt:
            lines.append("tilt %s   now %.1f deg   max %s" % (
                "on" if self.tt.on else "off", self.tt.angle,
                "  ".join("%s %.1f" % kv for kv in self.tt.max.items()) or "not measured (%s)" % key_name("cal")))
        if s.auto_mode:
            from .auto import BLOCKS
            lines.append("AUTO: %s  %.0f of %.0f min   dots %s" % (
                BLOCKS[self.auto.block]["label"], self.auto.elapsed / 60, self.block_minutes(),
                "level %d" % s.dots_level if s.stereo_dots else "off"))
        else:
            lines.append("auto off (%s)   stereo dots %s" % (key_name("auto"), "level %d" % s.dots_level if s.stereo_dots else "off"))
        a = self.analyzer
        if a.error:
            lines.append("AI problem: " + a.error[:60])
        else:
            # skip_same: frames are shown only when something changed, so a still page shows few
            lines.append("AI %.0f ms on GPU %s   %s" % (
                a.ai_ms, a.ai_device, "%.0f frames shown/s (only changes are drawn)" % self.shown_ps
                if self.s.skip_same and self.shown_ps is not None else "%.0f fps" % self.fps))
        ladder = [(n, v * g, (200, 200, 200) if n == "desktop" else (120, 180, 255))
                  for n, v in self.layout.layers[-6:]]
        if s.ai_scope != "off":
            ladder.append(("AI far", -s.ai_range_px * g / 2, (255, 160, 90)))
            ladder.append(("AI near", s.ai_range_px * g / 2, (255, 160, 90)))
        cx, cy = self.cursor_xy
        ladder.append(("cursor", self.cursor_disp, (120, 255, 140)))
        self.r.upload_hud(hud.render(lines, ladder, self.hud_message))
        self.hud_dirty = False

    # ------------------------------------------------------------ commands
    def command(self, cmd):
        s = self.s
        if cmd == "quit":
            return False
        if self.paused and cmd != "pause":
            return True   # while paused only resume and quit work
        if self.tt:
            if cmd in ("cal_press", "cal_stop", "cal_nokey", "cal", "tilt") or (self.tt.cal and cmd != "pause"):
                self.tilt_command(cmd)
                return True
            if cmd == "view" and s.auto_mode and s.auto_views:
                self.flash("AUTO is running", "it switches between parallel and cross by itself")
                return True
        if cmd == "tweaks":                            # --old only: compare old and new live
            on = not all(getattr(s, k) for k in TWEAKS)
            for k in TWEAKS:
                setattr(s, k, on)
            self.send_settings()
            self.flash("NEW TWEAKS " + ("ON" if on else "OFF"),
                       "depth follows motion, picture-shaped AI input, sharper stills, faster finder + copying"
                       if on else "as before", seconds=2.0)
            return True
        if cmd == "dots" and s.auto_mode and s.auto_cycle == "fixed":
            # fixed cycle: dots take over now (the running block waits) / end and resume
            now = time.perf_counter()
            fl = self.auto.dots_key(s.depth_gain, s.auto_block_minutes)
            if fl is None:
                return True
            title, detail = fl
            self.apply_auto(self.auto.update(0.0, False, self.media_frac, s.auto_block_minutes)[0])
            log("auto block:", self.auto.block, "(Ctrl+Alt+D)")
            self.shapes.reset(now)
            self.drift.reset(now)
            self.drift_side.reset(now)
            self._reset_shifts(now)
            self.flash(title, detail, seconds=3.0)
            self.hud_dirty = True
            return True
        if s.auto_mode and cmd in AUTO_LOCKED:
            self.flash("AUTO is running", key_name("auto") + " stops auto and gives back your own settings")
            return True
        if cmd == "auto":
            self.toggle_auto()
            return True
        if cmd == "lens":
            s.typing_lens = not s.typing_lens
            self.save_settings()
            self.flash("TYPING LENS " + ("ON" if s.typing_lens else "OFF"),
                       "while you type, the line you type on shows enlarged above it" if s.typing_lens else "")
            return True
        if cmd == "lens_zoom":
            s.lens_zoom = 1.5 if s.lens_zoom < 1.25 else 1.0
            self.save_settings()
            self.flash("TYPING LENS x%.1f" % s.lens_zoom, "true size" if s.lens_zoom == 1.0 else "bigger")
            return True
        if cmd == "dots_answer":
            if s.stereo_dots:
                self.flash(*self.shapes.answer(time.perf_counter(), self.W, self.H), seconds=2.5)
            else:
                self.flash("Stereo dots are off", "")
            return True
        if cmd in ("dots_easier", "dots_harder"):      # yours to set, also while auto runs
            s.dots_level = min(len(LEVELS), max(1, int(s.dots_level) + (1 if cmd == "dots_harder" else -1)))
            self.shapes.reset(time.perf_counter())
            self.save_settings()
            self.hud_dirty = True
            self.flash("Dots level %d of %d" % (s.dots_level, len(LEVELS)), self.dots_text())
            return True
        if cmd == "dots":
            s.stereo_dots = not s.stereo_dots
            self.manual["stereo_dots"] = s.stereo_dots
            self.shapes.reset(time.perf_counter())
        elif cmd == "depth_up":
            s.depth_gain = round(min(8.0, s.depth_gain + 0.25), 2)
        elif cmd == "depth_down":
            s.depth_gain = round(max(0.0, s.depth_gain - 0.25), 2)
        elif cmd == "view":
            s.parallel = not s.parallel
            self.own_parallel = s.parallel
        elif cmd == "keep_ratio":
            s.keep_ratio = not s.keep_ratio
            self.r.set_keep_ratio(s.keep_ratio)
        elif cmd == "ai_scope":
            s.ai_scope = AI_SCOPES[(AI_SCOPES.index(s.ai_scope) + 1) % len(AI_SCOPES)]
        elif cmd == "sparse":
            s.sparse = not s.sparse
        elif cmd == "anchors":
            s.anchors = not s.anchors
            self.anchors.clear()
        elif cmd == "elements":
            s.element_depth = not s.element_depth
        elif cmd == "hud":
            self.show_hud(seconds=6.0)
            return True
        elif cmd == "pause":
            self.set_paused(not self.paused)
            return True
        if not s.auto_mode:
            self.manual = {k: getattr(s, k) for k in CONTROLLED}
        self.save_settings()
        self.send_settings()
        self.flash(*self.flash_text(cmd))
        return True

    def toggle_auto(self):
        s = self.s
        now = time.perf_counter()
        if not s.auto_mode:
            self.manual = {k: getattr(s, k) for k in CONTROLLED}
            s.auto_mode = True
            title, detail = self.auto.start(s.depth_gain, s.auto_block_minutes)
            self.apply_auto(self.auto.update(0.0, False, self.media_frac, s.auto_block_minutes)[0])
            self.flash(title, detail, seconds=3.0)
        else:
            s.auto_mode = False
            self.auto.save()
            self.apply_auto(self.manual)
            if self.tt:
                s.parallel = self.own_parallel
            self.flash("AUTO OFF", "your own settings: depth x%.2f, AI %s%s%s" % (
                s.depth_gain, s.ai_scope, ", sparse" if s.sparse else "", ", dots" if s.stereo_dots else ""),
                seconds=2.5)
        self.shapes.reset(now)
        self.save_settings()
        self.send_settings()
        self.hud_dirty = True

    # ------------------------------------------------------------ tilt training
    def tilt_command(self, cmd):
        """Ctrl+Alt+R, Ctrl+Alt+U, and SPACE / Esc while the max is being measured."""
        tt, s = self.tt, self.s
        if tt.cal:
            if cmd == "cal_press":
                done = tt.cal.press()
                if done:
                    msg, text = tt.finish_view(done)
                    log("tilt measured:", text)
                    if done["last"]:
                        self.end_cal()
                        self.flash(*msg, seconds=6.0)
                    else:
                        tt.cal.t = -5.0              # time to read the result and change the view
                        self.flash(msg[0], msg[1] + "   next: " + ("parallel" if tt.cal.parallel else "cross"),
                                   seconds=5.0)
                        self.cal_said = None
            elif cmd in ("cal_stop", "cal", "cal_nokey"):
                log("tilt measuring stopped (%s)" % cmd, "unfinished:", tt.keep_unfinished() or "no presses")
                self.end_cal()
                self.flash("Measuring stopped", "SPACE is taken by another program" if cmd == "cal_nokey"
                           else "finished views are kept, the rest stays as it was", seconds=3.0)
            return
        if cmd == "tilt":
            tt.on = not tt.on
            tt.now = None                            # says what it does now
            if not s.auto_mode:
                self.flash("TILT " + ("ON" if tt.on else "OFF"), "works while auto runs (%s)" % key_name("auto"))
        elif cmd == "cal":
            if not (s.auto_mode and s.tilt_train):
                self.flash("Turn auto on first", "%s, then %s" % (key_name("auto"), key_name("cal")))
                return
            tt.start_cal(s.parallel)
            self.cal_said = None
            self.hotkeys.set_cal(True)
            # plain depth while measuring: HEAVY's big depth would split on its own
            self.apply_auto({"depth_gain": 1.0, "ai_scope": "media", "sparse": False, "stereo_dots": False})
            log("tilt measuring started")

    def end_cal(self):
        """Back to the running block, its depth gliding in as at a block start."""
        self.hotkeys.set_cal(False)
        self.tt.stop_cal()
        self.auto.ramp_from, self.auto.ramp_t = self.s.depth_gain, 0.0

    def tick_cal(self, dt):
        cal = self.tt.cal
        got = cal.update(dt)
        self.tt.angle, self.s.parallel = cal.angle, cal.parallel
        if got == "stop":
            log("tilt measuring stopped: no key pressed twice; unfinished:", self.tt.keep_unfinished() or "no presses")
            self.end_cal()
            self.flash("Measuring stopped", "no SPACE was pressed", seconds=3.0)
        elif cal.t >= 0.0 and cal.message() != self.cal_said:
            self.cal_said = cal.message()
            self.flash(*self.cal_said, seconds=600.0)

    def dots_text(self):
        lo, hi, _ = level_values(self.s.dots_level)
        return "hidden shapes %.0f\"-%.0f\" deep%s" % (
            lo, hi, "" if self.s.stereo_dots else "   (stereo dots are off now)")

    def flash_text(self, cmd):
        """(big title, small detail) describing the setting a hotkey just changed."""
        s = self.s
        am = lambda px: s.px_to_arcmin(px, self.W, self.H)
        onoff = lambda v: "ON" if v else "OFF"
        g = s.depth_gain
        if cmd == "view":
            return ("PARALLEL" if s.parallel else "CROSS",
                    "view mode (parallel = eyes diverge, cross = eyes cross)")
        if cmd in ("depth_up", "depth_down"):
            return ("Depth x%.2f" % g,
                    "window layer %.2f px = %.1f'   photo/video range %.1f px = %.1f'" % (
                        s.window_step_px * g, am(s.window_step_px * g), s.ai_range_px * g, am(s.ai_range_px * g)))
        if cmd == "ai_scope":
            return ("AI depth: " + {"media": "photos + video", "everything": "EVERYTHING", "off": "OFF"}[s.ai_scope],
                    "")
        if cmd == "sparse":
            return ("Sparse depth " + onoff(s.sparse), "edges only, your brain fills the flat areas" if s.sparse else "")
        if cmd == "anchors":
            return ("Anchors " + onoff(s.anchors), "")
        if cmd == "elements":
            return ("Element depth " + onoff(s.element_depth), "")
        if cmd == "keep_ratio":
            return ("16:9 halves" if s.keep_ratio else "Squeezed halves", "")
        if cmd == "dots":
            return ("Stereo dots " + onoff(s.stereo_dots),
                    "level %d of %d: %s" % (s.dots_level, len(LEVELS), self.dots_text()) if s.stereo_dots else "")
        return (cmd, "")

    def flash(self, title, detail="", seconds=1.5):
        if self.test_seconds:
            log("flash:", title, "|", detail)
        self.r.upload_flash(hud.render_flash(title, detail))
        self.flash_until = time.perf_counter() + seconds

    def view_eyes(self, now):
        """The view has changed: a pair of eyes in the middle of the screen for view_eyes_s, turned in
        for cross, out for parallel. Returns how visible."""
        s = self.s
        if not (self.tt and s.auto_views and s.view_eyes and s.view_eyes_s > 0.0):
            return 0.0
        if self.eyes_view is not s.parallel:
            self.eyes_view, self.eyes_until = s.parallel, now + s.view_eyes_s
            self.r.upload_eyes(hud.render_eyes(s.parallel))
        left = self.eyes_until - now
        return 0.85 * min(1.0, left / 0.4) if left > 0.0 else 0.0      # fades out at the end

    def send_small(self, sm, now):
        """Hands a half-size copy of the desktop to the analysis process and keeps the counts that
        go with it."""
        self.bus.write(sm)
        if self.s.auto_mode:
            self.motion.feed(sm, now)
        self.aiw["sent"] += 1
        if getattr(self, "perf", None):
            self.perf["sent"] += 1

    def send_settings(self):
        d = asdict(self.s)
        for c in (self.an_send, self.lo_send):
            c.send(d)

    @staticmethod
    def has_data(conn):
        """conn.poll() without its slow part (~0.15 ms a call on Windows, twice every pass): only
        looks whether bytes are waiting. A closed pipe raises OSError, handled like end-of-file."""
        h = getattr(conn, "_handle", None)
        if h is None or _winapi is None:
            return conn.poll()
        return bool(conn._got_empty_message or _winapi.PeekNamedPipe(h)[0] != 0)

    def poll_workers(self):
        a, l = self.analyzer, self.layout
        try:
            while self.has_data(self.an_conn):
                m = self.an_conn.recv()
                if m[0] == "ai":
                    _, a.ai, a.ai_rect, a.ai_ms, a.ai_device, a.error, a.guide = m[:7]
                    a.ai_fresh = m[7] if len(m) > 7 else True   # False: moved with the picture / sharpened
                elif m[0] == "mask":
                    _, a.mask, a.mask_shape_px = m
                elif m[0] == "anchors":
                    a.anchor_cands = m[1]
                elif m[0] == "plain":
                    _, a.plain, a.plain_shape_px = m
                elif m[0] == "status":
                    _, a.ai_ms, a.ai_device, a.error, a.rate = m
                elif m[0] == "still":
                    a.still = m[1]
                elif m[0] == "media":                 # pass on to the layout process (media_guard)
                    self.lo_send.send(("media", m[1]), key="media")     # (only the newest counts)
            while self.has_data(self.lo_conn):
                m = self.lo_conn.recv()
                if m[0] == "layout":
                    _, mp16, l.layers, l.top_level, l.n_elements, l.error = m[:6]
                    l.parts = m[6] if len(m) > 6 else []
                    l.local = m[7] if len(m) > 7 else (0, 0, 0)  # deep-scan boxes, ms, kept off pictures
                    # where this map lands at once (the rest eases); several maps in one go add up
                    snaps = m[8] if len(m) > 8 else None
                    l.snaps = snaps if l.version == self.layout_version else merge_snaps(l.snaps, snaps)
                    l.map = mp16.astype(np.float32)
                    l.version += 1
                elif m[0] == "side":                  # drift_sides: parts for the side drift only
                    _, l.side_parts, l.side_scan = m
                elif m[0] == "focus":
                    self.layout_focus = m[1]
        except (EOFError, OSError):
            pass

    # ------------------------------------------------------------ safety
    def watchdog(self):
        """If the drawing loop stops for 3 s, nothing on screen can be trusted: exit hard.
         (1) every thread's place in the code goes into the log first, so a stall
        can be traced; (2) a second timer that needs no Python thread ends the app if even this
        thread can't run for STALL_DUMP_S (drawing stuck inside a call that holds Python's lock:
        before, the overlay would have stayed frozen over the screen with the hotkeys dead)."""
        import faulthandler
        try:
            trace = open(LOG, "a", encoding="utf-8")
        except Exception:
            trace = None
        every, n = max(1, int(STALL_DUMP_S / 3.0)), 0      # set the second timer anew every STALL_DUMP_S / 6
        while not self.closing:
            if trace is not None and n % every == 0:
                faulthandler.dump_traceback_later(STALL_DUMP_S, exit=True, file=trace)
            n += 1
            time.sleep(0.5)
            now = time.perf_counter()
            # the first 20 s get 10 s of grace: on a busy computer the graphics driver can take
            # several seconds to prepare the shaders for the first frames
            limit = 10.0 if now - self.started < 20.0 else 3.0
            if not self.closing and now - self.heartbeat > limit:
                if trace is not None:
                    try:
                        trace.write(time.strftime("%H:%M:%S ") + "drawing loop stalled: every thread's place follows\n")
                        trace.flush()
                        faulthandler.dump_traceback(file=trace, all_threads=True)
                        trace.flush()
                    except Exception:
                        pass
                hard_exit("drawing loop stalled for %.0f s" % limit)
        faulthandler.cancel_dump_traceback_later()


    def warn(self, text):
        if self.test_seconds:   # automated tests: log only, no dialog
            log("warning shown:", text.splitlines()[0])
            return

        def box():
            ctypes.windll.user32.MessageBoxW(None, text, "DepthSbS", 0x40 | 0x40000)  # info, topmost
        threading.Thread(target=box, daemon=True).start()

    # ------------------------------------------------------------ capture
    def start_capture(self):
        """GPU path (screen stays on the GPU, ~0.5 ms a frame) if the driver supports it;
        otherwise the old CPU path through dxcam (~20 ms a frame)."""
        self.frame_ticks = None
        if os.environ.get("DEPTHSBS_CPU_CAPTURE"):   # tests: force the fallback path
            self.gpu_ok = False
        if self.gcap is None and self.cam is None and getattr(self, "gpu_ok", True):
            try:
                self.gcap = self.new_gpu_capture()
                self.r.use_shared_screen(self.gcap.texture)
                log("capture: GPU (zero-copy)")
                return
            except Exception as e:
                self.gpu_ok = False
                log("capture: GPU path unavailable (%s); using CPU path" % e)
        if self.gcap is not None:
            return
        import dxcam   # here, not at the top: worker processes re-import this module and don't need it
        self.cam = dxcam.create(output_color="BGRA")
        self.cam.start(target_fps=self.s.capture_fps, video_mode=False)

    def grab_frame(self):
        """True if a new desktop frame is now in the screen texture."""
        if self.gcap is None and self.cam is None:   # GPU capture lost and not back yet
            now = time.perf_counter()
            if now - getattr(self, "last_recreate", 0.0) > 1.0:
                self.last_recreate = now
                self.recreate_gpu_capture()
            return False
        self.r.fast_read = self.s.fast_readback
        if self.gcap is not None and isinstance(self.gcap, ThreadedCapture) != bool(self.s.capture_thread) \
                and getattr(self, "cap_mode_tried", None) != self.s.capture_thread:
            self.cap_mode_tried = self.s.capture_thread      # Ctrl+Alt+Y: switch the capture's thread
            self.recreate_gpu_capture()
            log("capture:", "own thread" if isinstance(self.gcap, ThreadedCapture) else "drawing thread")
        if self.gcap is not None:
            self.gcap.skip_pointer = self.s.capture_skip_pointer
            self.gcap.skip_same = bool(self.s.skip_same)
            try:
                if self.gcap.grab():
                    self.r.screen_tex = self.gcap.texture   # the shared texture holding the new frame
                    return True
                return False
            except Exception as e:   # mode change, secure desktop, driver reset
                log("GPU capture lost:", e)
                self.recreate_gpu_capture()
                return False
        ticks = self.cam.latest_frame_ticks
        if ticks is None or ticks == self.frame_ticks:
            return False
        self.frame_ticks = ticks
        f = self.cam.grab(copy=False)   # view of dxcam's buffer; the copy-out runs on its thread
        if f is None:
            return False
        self.r.upload_screen(f)
        return True

    def new_gpu_capture(self):
        if self.s.capture_thread:
            try:
                return ThreadedCapture(self.ctx, self.win)
            except Exception as e:
                log("capture thread unavailable (%s); capturing on the drawing thread" % e)
        return GpuCapture(self.ctx)

    def recreate_gpu_capture(self):
        old = self.gcap
        self.gcap = None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        self.frame_new = True
        try:
            self.gcap = self.new_gpu_capture()
            self.r.screen_tex = self.gcap.texture
        except Exception as e:
            log("GPU capture could not restart:", e)

    def check_capture(self, now):
        """Once a second: restart capture if it died or stopped delivering frames while you
        were using the computer; pause the overlay if it keeps failing."""
        if not winapi.hidden_from_capture(self.hwnd):      # see the note at WHY_SHOWN
            ok = winapi.hide_from_capture(self.hwnd)
            log("overlay was no longer hidden from screen capture; hidden again:", ok)
        if self.cam is not None and not self.cam.is_capturing:
            self.restart_capture("capture thread stopped")
            return
        idle_ms = winapi.idle_seconds() * 1000.0
        if now - self.last_new_frame > 5.0 and idle_ms < 5000:
            if self.capture_restarts >= 2:
                log("capture gave no frames after 2 restarts; pausing")
                self.set_paused(True)
                self.warn("DepthSbS paused: the screen capture stopped working.\n"
                          "Press %s to try again, or %s to quit." % (key_name("pause"), key_name("quit")))
                self.capture_restarts = 0
            else:
                self.restart_capture("no new frames for 5 s while in use")
            self.last_new_frame = now

    def restart_capture(self, why):
        log("restarting capture:", why)
        self.capture_restarts += 1
        if self.gcap is not None:
            self.recreate_gpu_capture()
            return
        try:
            self.cam.stop()
        except Exception:
            pass
        try:
            self.cam.release()
        except Exception:
            pass
        self.cam = None
        self.start_capture()

    def set_paused(self, p):
        self.paused = p
        if p and self.tt and self.tt.cal:
            self.end_cal()                # SPACE goes back to the other programs
            self.flash_until = 0.0
        self.hotkeys.set_active(not p)
        if p and getattr(self, "typing", None):
            self.typing.enabled = False   # no key watching while paused (the lens turns it back on)
        for c in (self.an_send, self.lo_send):   # background work stops too while paused
            c.send(("paused", p))
        if p:
            glfw.hide_window(self.win)
            self.mag.show()
        else:
            glfw.show_window(self.win)
            winapi.make_overlay(self.hwnd, self.s.overlay_alpha)
            if self.s.hide_pointer:
                self.mag.hide()
            self.force_present = self.frame_new = True
            self.eyes_view = None         # back from normal seeing: show the eyes for this view again
            self.flash("3D ON", self.resume_text(), seconds=4.0)

    def resume_text(self):
        """After a pause: the view, and that auto waited (loop() skips its clock while paused)."""
        view = "%s view" % ("parallel" if self.s.parallel else "cross")
        if not self.s.auto_mode:
            return view
        left = max(0.0, self.block_minutes() * 60.0 - self.auto.elapsed)
        return "%s, auto waited: %s, %d min left" % (view, BLOCKS[self.auto.block]["label"], round(left / 60.0))

    # ------------------------------------------------------------ per-frame pieces
    def update_cursor(self):
        h, x, y, showing = winapi.cursor_info()
        self.cursor_xy = (x, y)
        if h and h != self.cursor_handle:
            if h not in self.cursor_cache:
                try:
                    self.cursor_cache[h] = winapi.cursor_image(h)
                except Exception:
                    self.cursor_cache[h] = None
            img = self.cursor_cache[h]
            if img is not None:
                self.r.upload_cursor(img[0])
                self.cursor_hot = (img[1], img[2])
            self.cursor_handle = h
        if self.s.cursor_on_surface:
            self.cursor_disp = self.disparity_at(x, y) + self.s.cursor_lift_px * max(self.s.depth_gain, 0.25)
        else:
            self.cursor_disp = (self.layout.top_level + 1.0) * self.s.depth_gain

    def update_anchors(self, now):
        s = self.s
        self.anchors = [a for a in self.anchors if now - a.born < a.life]
        if not s.anchors:
            return
        cands = self.analyzer.anchor_cands
        if cands is None or len(cands) == 0 or len(self.anchors) >= s.anchor_count:
            return
        if random.random() > 0.15:   # spawn gradually, not all at once
            return
        for _ in range(10):
            x, y = cands[random.randrange(len(cands))]
            if all((x - a.x) ** 2 + (y - a.y) ** 2 > 120 ** 2 for a in self.anchors):
                sign = 1 if len(self.anchors) % 2 == 0 else -1
                self.anchors.append(Anchor(int(x), int(y), sign * s.anchor_offset_px, random.uniform(4.0, 7.0)))
                return

    def anchor_disparity(self, a):
        """The figure next to the anchor: the nearest depth found within ~24 px."""
        best = -1e9
        for dx in (-24, -12, 0, 12, 24):
            for dy in (-24, 0, 24):
                best = max(best, self.disparity_at(a.x + dx, a.y + dy))
        return best + a.offset * max(self.s.depth_gain, 0.25)

    def anchor_look(self, a, now):
        """Depth and ink colour of an anchor dot, recomputed 10 times a second, not every frame:
        depth maps change at most ~15 times a second, and doing it every frame (15 depth
        look-ups per dot) took about a quarter of the drawing process's time."""
        # (shared_beat: all dots at the same moment, every 3rd beat, instead of each at its own)
        at = beat_no(now) // 3 if getattr(self.s, "shared_beat", False) else None
        if (now - a.disp_at >= 0.1) if at is None else (at != a.disp_at):
            a.disp_at = now if at is None else at
            a.disp = self.anchor_disparity(a)
            sm = self.small
            bg = sm[min(a.y // 2, sm.shape[0] - 1), min(a.x // 2, sm.shape[1] - 1)].mean() / 255.0 \
                if sm is not None else 0.5
            a.rgb = (0.05, 0.05, 0.05) if bg > 0.5 else (0.95, 0.95, 0.95)
        return a.disp, a.rgb

    VIDEO_AFTER_S = 1.0      # ai_ease_s: the picture under the AI changing this long = video

    def picture_moving(self, now):
        """True while the picture under the AI has kept changing for VIDEO_AFTER_S (video, a moving
        picture): then new AI depth lands at once, as before ai_ease_s. A picture that opens or
        zooms in changes for a moment only, so its new depth still eases in."""
        if getattr(self.analyzer, "still", True):
            self.moving_since = None
            return False
        if getattr(self, "moving_since", None) is None:
            self.moving_since = now
        return now - self.moving_since >= self.VIDEO_AFTER_S

    def update_ai_weight(self, now, dt):
        """When the picture is moving (video) but AI depth arrives slowly (busy computer),
        each depth map lags the picture and the 3D wobbles. Then AI depth is faded back
        (to 35% at 2 updates/s, full from 8/s) instead. Still pictures keep full depth."""
        w = self.aiw
        if now - w["t0"] >= 1.0:
            span = now - w["t0"]
            sent, got = w["sent"] / span, w["got"] / span
            if not self.s.ai_fade_video:
                w["target"] = 1.0                 # chosen: full AI depth on video always
            elif getattr(self.analyzer, "still", False):
                w["target"] = 1.0                 # picture under AI unchanged (AI skipped on purpose)
            elif sent >= 6.0:                     # moving picture: judge how well AI keeps up
                w["target"] = float(np.clip((got - 2.0) / 6.0, 0.35, 1.0))
            elif sent < 1.0:
                w["target"] = 1.0                 # still picture: the last depth map stays right
            w.update(t0=now, sent=0, got=0)
        self.ai_weight += (w["target"] - self.ai_weight) * min(1.0, dt / 1.5)

    def perf_frame(self, now):
        """Every 10 s, log how smooth the last 10 s were: frames per second, hitches
        (frames that took over 25 ms, i.e. a skipped screen refresh), the worst frame,
        AI depth updates per second, copies sent to the AI, and this process's CPU use."""
        p = getattr(self, "perf", None)
        if p is None:
            p = self.perf = {"t0": now, "last": now, "n": 0, "hitch": 0, "worst": 0.0,
                             "cpu0": time.process_time(), "ai": 0, "sent": 0, "moved": 0,
                             "dp": (self.r.depth_passes, self.r.ai_passes),
                             "prof0": dict(self.prof), "scene0": list(self.r.scene_stats),
                             "cap0": dict(getattr(self.gcap, "timing", None) or {})}
        dt = now - p["last"]
        p["last"] = now
        p["n"] += 1
        if dt > 0.025:
            p["hitch"] += 1
        p["worst"] = max(p["worst"], dt)
        span = now - p["t0"]
        if span >= 10.0:
            cpu = (time.process_time() - p["cpu0"]) / span * 100
            sc = [(b - a_) / span for a_, b in zip(p["scene0"], self.r.scene_stats)]
            shown = (self.prof.get("shown", 0.0) - p["prof0"].get("shown", 0.0)) / span
            # skip_same: the loop checks for changes every refresh but shows a frame only when one is
            # there, so "fps" would mislead: checks, frames shown, and how the picture was made
            head = ("perf: %.0f fps" % (p["n"] / span) if not self.s.skip_same else
                    "perf: %.0f checks/s, %.0f shown/s (picture drawn anew: all %.0f/s, a part %.0f/s, "
                    "kept %.0f/s)" % (p["n"] / span, shown, sc[2], sc[1], sc[0]))
            if WHY_SHOWN:
                log("shown with the picture kept, last %.0f s:" % span,
                    ", ".join("%s %d" % kv for kv in sorted(WHY_SHOWN.items(), key=lambda kv: -kv[1])))
                WHY_SHOWN.clear()
            log("%s  hitches %d  worst %.0f ms  AI %.1f/s  copies %.1f/s  AI weight %.2f  "
                "main CPU %.0f%% of a core  depth maps %.0f/s (AI lined up %.0f/s)%s" % (
                    head, p["hitch"], p["worst"] * 1000, p["ai"] / span,
                                              p["sent"] / span, getattr(self, "ai_weight", 1.0), cpu,
                                              (self.r.depth_passes - p["dp"][0]) / span,
                                              (self.r.ai_passes - p["dp"][1]) / span,
                                              "  moved with picture %.0f/s" % (p["moved"] / span) if p["moved"] else "")
                + "  lens typed/caret/drawn %d/%d/%d frames, watcher %s" % (
                    *self.lens_diag, "alive" if self.typing.is_alive() else "DEAD")
                + ("  caret missing in %r: %s" % (self.typing.front, getattr(self.typing.msaa, "err", None))
                   if self.lens_diag[0] and not self.lens_diag[1] else "")
                + ("" if self.typing.enabled else " off")
                + ("  drifts %d so far (parts %d)" % (self.drift.shown, len(self.layout.parts)) if self.s.drift else "")
                + ("  shifts near %d / away %d / word-picture %d / spread %d (gave way %d) so far" % (
                    self.quick.shown, self.quick_side.shown,
                    sum(d.shown for d in (self.pic_drift, self.word_drift) if d is not None),
                    sum(getattr(d, "started", 0) for d in self.spread),
                    sum(getattr(d, "gave_way", 0) for d in self.spread)) if self.quick_on else "")
                + ("  side drifts %d so far (side parts %d, scan %s)" % (
                    self.drift_side.shown, len(self.layout.side_parts), getattr(self.layout, "side_scan", "-"))
                   if self.s.drift and getattr(self.s, "drift_sides", False) else "")
                + ("  deep scan %d boxes %d ms, %d kept off pictures" % (tuple(getattr(self.layout, "local", ())) + (0, 0, 0))[:3]
                   if self.s.deep_local else "")
                + ("  page read %d parts" % (tuple(getattr(self.layout, "local", ())) + (0, 0, 0, 0))[3]
                   if getattr(self.s, "page_read", False) else "")
                + "  ms/frame " + " ".join(
                    "%s %.1f" % (k, (self.prof.get(k, 0.0) - p["prof0"].get(k, 0.0)) / max(1, p["n"]) * 1000)
                    for k in ("grab", "small", "cursor", "draw", "swap", "idle"))
                + ("  (swap per shown frame %.1f)" % (
                    (self.prof.get("swap", 0.0) - p["prof0"].get("swap", 0.0)) / max(1.0, shown * span) * 1000)
                   if self.s.skip_same else "")
                + self.capture_note(p["cap0"], span))
            self.lens_diag = [0, 0, 0]
            self.perf = None

    def capture_note(self, before, span):
        """For the perf line: what the capture thread did since `before` (a copy of its counters)."""
        t = getattr(self.gcap, "timing", None)
        if not t or "lock" not in t:
            return ""
        d = {k: t.get(k, 0.0) - before.get(k, 0.0)
             for k in ("frames", "same_per_1000", "lock", "compare", "copy", "compares")}
        n = max(1.0, d["frames"] + d["same_per_1000"])
        return ("  capture: %.0f frames/s handed over, %.0f/s dropped as equal, lock %.1f ms a frame, "
                "%.0f equal-frame tests/s of %.1f ms" % (
                    d["frames"] / span, d["same_per_1000"] / span, d["lock"] / n * 1000,
                    d["compares"] / span, d["compare"] / max(1.0, d["compares"]) * 1000))

    def tick_auto(self, now, dt):
        """Auto mode: count active time, rotate blocks, slide depth toward the block's value."""
        if self.tt and self.tt.cal:       # measuring the max tilt: the block and the hours wait
            self.tick_cal(dt)
            return
        idle_ms = winapi.idle_seconds() * 1000.0
        watching = self.motion.playing(now) or (self.media_frac > 0.05 and now - self.last_new_frame < 1.0)
        active = is_active(idle_ms / 1000.0, watching)
        if self.no_input is not None:
            noted = self.no_input.update(idle_ms / 1000.0, watching)
            if noted:
                log("no-input limit hit:", noted.strip())
        values, flash = self.auto.update(dt, active, self.media_frac, self.s.auto_block_minutes)
        self.apply_auto(values)
        if flash:
            log("auto block:", self.auto.block, "(resumed)" if "resumed" in flash[1] else "")
            self.shapes.reset(now)
            self.flash(*flash, seconds=4.0)
        if self.tt:
            first = self.tt.now is None or self.tt.now[0] != self.auto.block
            self.s.parallel, msg = self.tt.update(dt, self.auto.block, self.auto.elapsed,
                                                  self.block_minutes() * 60.0, active, self.own_parallel)
            if msg:
                title, detail = msg
                log("view:", title, "|", detail)
                if first:                 # with the block's name, as its own start message
                    title, detail = "AUTO: " + BLOCKS[self.auto.block]["label"], title.lower() + ", " + detail
                if self.s.view_messages or not self.s.auto_views:     # view-change messages: own switch
                    self.flash(title, detail, seconds=4.0)

    def typing_lens_args(self, now, dt, vs):
        """While typing: the line around the text cursor at true width, just above it, at the
        depth of the text box (a hair in front), so it reads like a normal screen. Returns the
        arguments for Renderer.draw_lens, or None when there is no lens to draw."""
        s, tw = self.s, self.typing
        tw.enabled = s.typing_lens
        tw.hold_s = s.lens_hold_s
        tw.focus_rect = self.layout_focus
        caret = tw.caret
        if caret and self.test_seconds and caret != getattr(self, "lens_logged", None):
            self.lens_logged = caret
            log("typing lens: caret %s via %s" % (caret, tw.how))
        view = self.lens.update(caret, s.typing_lens, dt, s.lens_width_px, s.lens_zoom)
        ld = self.lens_diag                      # per perf line: frames typing seen / caret found / lens drawn
        ld[0] += time.perf_counter() - tw.typed_at < tw.hold_s
        ld[1] += caret is not None
        ld[2] += view is not None
        if view is None:
            return None
        src, c, alpha = view
        mx, my = (c[0] + c[2]) // 2, (c[1] + c[3]) // 2
        disp = self.disparity_at(mx, my, with_ai=False) + 1.0 * max(s.depth_gain, 0.25)
        return (tuple(src), tuple(c), s.lens_zoom, disp, vs, alpha)

    def stay_on_top(self, now):
        """Tooltips and hover popups open as always-on-top windows above the overlay and
        would show flat (un-3D'd) over the 3D view. Checked every frame; when something is
        above us, the overlay moves back on top, so the popup is captured and shown in 3D.
        Windows that always win (Start menu, Alt+Tab) are retried only once a second."""
        if now < getattr(self, "top_retry_at", 0.0):
            return
        if winapi.overlay_covered(self.hwnd):
            winapi.keep_topmost(self.hwnd)
            self.top_fails = getattr(self, "top_fails", 0) + 1
            if self.top_fails >= 5:          # still covered after 5 tries: a window we can't beat
                self.top_retry_at = now + 1.0
                self.top_fails = 0
        else:
            self.top_fails = 0

    # ------------------------------------------------------------ main loop
    def check_rate(self, work_s, checks):
        """max_fps 0 on a screen over 75 Hz: if the work per frame (without waiting) stays above
        80% of a refresh for 5 s in a row, draw on every 2nd refresh from then on."""
        if self.s.max_fps > 0 or self.every != 1 or self.hz <= 75 or checks <= 0:
            return
        self.slow_s = self.slow_s + 1 if work_s / checks > 0.8 / self.hz else 0
        if self.slow_s >= 5:
            self.every = 2
            glfw.swap_interval(2)
            self.refresh_s = 2.0 / self.hz
            log("drawing can't keep up with %d Hz: every 2nd refresh from now on (%.0f fps)" % (self.hz, self.hz / 2.0))

    def loop(self):
        from collections import defaultdict
        self.prof = defaultdict(float)
        self.sampler = LoopSampler(threading.get_ident(), [(p.name, p.pid) for p in getattr(self, "procs", [])], log)
        self.cursor_disp = 0.0
        last_top = 0.0
        frames, t_fps, shown0 = 0, time.perf_counter(), 0.0
        spent0 = 0.0
        stop_seen = 0.0
        while not glfw.window_should_close(self.win):
            now = time.perf_counter()
            while not self.hotkeys.q.empty():
                if not self.command(self.hotkeys.q.get()):
                    return
            if self.test_seconds and now - self.started > self.test_seconds:
                return
            while self.test_cmds and now - self.started >= self.test_cmds[0][0]:
                cmd = self.test_cmds.pop(0)[1]
                log("test command:", cmd)
                if not self.command(cmd):
                    return
            if not self.keys_told and now - self.started > 5.0:
                self.keys_told = True
                if self.hotkeys.failed:        # another program owns the shortcut: say so (
                    log("keys taken by another program:", "; ".join(self.hotkeys.failed))   # e.g. Ctrl+Alt+M
                    self.flash("Key taken", self.hotkeys.failed[0] + ("  (+%d more, see the log)" % (
                        len(self.hotkeys.failed) - 1) if len(self.hotkeys.failed) > 1 else ""), seconds=5.0)
            self.heartbeat = now
            if self.paused:
                glfw.wait_events_timeout(0.1)
                continue
            prof = self.prof
            t_a = time.perf_counter()
            # a pending half-size copy (started last frame) is ready now: hand it to analysis
            frame_no = int(prof["n"])
            sm = self.r.fetch_small(frame_no)
            self._word_pixels_poll(frame_no)
            if sm is not None:
                prof["small_read"] += time.perf_counter() - t_a
                self.small = sm
                self.send_small(sm, now)
            prof["small"] += time.perf_counter() - t_a
            t_b = time.perf_counter()
            if self.grab_frame():
                self.last_new_frame = now
                self.capture_restarts = 0
                self.small_due = True
                self.frame_new = self.lineup_due = True
                self.r.screen_new = True        # ai_fit: look whether the picture under the AI changed
                prof["new"] += 1
            g = self.gcap
            # skip_same: the capture thread drops frames that equal the last one, so "no new
            # frame" now really means the desktop picture is unchanged
            dedup = bool(self.s.skip_same and g is not None and getattr(g, "can_compare", False))
            if dedup and g.seen_at > self.last_new_frame:
                self.last_new_frame = g.seen_at     # Windows still delivers frames: the capture is alive
                self.capture_restarts = 0
            if self.small_due and now - self.small_at >= SMALL_EVERY and self.r.request_small(frame_no):
                self.small_due = False
                self.small_at = now
                # AI depth is lined up with the new picture at this rate too, only while it moves.
                # (Redoing it for every captured frame cost ~10 fps on the Silent profile: the
                # capture delivers ~70 frames a second even when nothing on the page changes.)
                self.r.screen_dirty = not getattr(self.analyzer, "still", False)
                self.lineup_due = not self.r.screen_dirty
            elif (dedup and self.small is not None and not self.small_due and not self.r.small_queue
                  and not self.r.copying and now - self.small_at >= SMALL_EVERY):
                # the desktop picture is unchanged: the analysis gets the same copy again at the same
                # rate as when every (equal) frame was copied, so it behaves exactly as before
                self.small_at = now
                self.send_small(self.small, now)
                # (lining the AI depth up with a picture it is already lined up with gives the same
                # numbers: done once per new picture, as soon as the analysis says it moves)
                if getattr(self.analyzer, "still", False):
                    self.r.screen_dirty = False
                elif self.lineup_due:
                    self.r.screen_dirty, self.lineup_due = True, False
            prof["grab"] += time.perf_counter() - t_b
            self.poll_workers()
            if self.layout.version != self.layout_version:
                self.layout_version = self.layout.version
                fade = float(getattr(self.s, "layer_fade_s", 0.0))
                t_up = time.perf_counter()
                self.r.upload_layout(self.layout.map, fade, self.layout.snaps, t_up)
                self.layout.fade.push(self.layout.map, t_up, fade, self.layout.snaps)
            self.r.step_layout(time.perf_counter())
            a = self.analyzer
            if a.ai is not None and a.ai is not self.ai_obj:
                self.ai_obj = a.ai
                self.r.upload_ai(a.ai, a.guide)
                fresh = getattr(a, "ai_fresh", True)
                if fresh:                       # AI weight follows real AI updates only: depth amounts as before
                    self.aiw["got"] += 1
                if getattr(self, "perf", None):
                    self.perf["ai" if fresh else "moved"] += 1
            if a.mask is not None and a.mask is not self.mask_obj:
                self.mask_obj = a.mask
                self.r.upload_mask(a.mask)
                self.media_frac = float((a.mask > 0.5).mean())
            if self.s.ai_scope == "everything":
                self.media_frac = 1.0      # as before soft_switch (its mask there is photos/videos only)
            if a.plain is not None and a.plain is not self.plain_obj:
                self.plain_obj = a.plain
                self.r.upload_plain(a.plain)
            dt = min(0.5, max(0.0, now - self.last_tick))   # paused time doesn't count
            self.last_tick = now
            if self.s.auto_mode:
                self.tick_auto(now, dt)
            elif self.tt:
                self.tt.level(dt)
            if self.tt:
                self.r.set_tilt(tilt_px(self.tt.angle, self.W // 2))
            t_c = time.perf_counter()
            self.update_cursor()
            self.update_anchors(now)
            prof["cursor"] += time.perf_counter() - t_c
            t_c = time.perf_counter()
            s = self.s
            vs = 1.0 if s.parallel else -1.0
            mask_scale = (1.0, 1.0)
            if a.mask_shape_px:
                Hp, Wp = a.mask_shape_px
                mask_scale = ((self.W / 4) / Wp, (self.H / 4) / Hp)
            dots = s.stereo_dots and a.plain is not None
            soft = getattr(s, "soft_switch", False)
            self.dots_fade = self._toward(getattr(self, "dots_fade", 0.0), 1.0 if dots else 0.0,
                                          dt / DOTS_FADE_S if soft else 1.0)
            # soft_switch: the dot texture fades in and out (its last plain-area map stays on the GPU)
            dots_drawn = dots or (self.dots_fade > 0.0 and self.plain_obj is not None)
            plain_scale = (1.0, 1.0)
            shape, kind = None, 0
            if dots_drawn and a.plain_shape_px:
                Hp, Wp = a.plain_shape_px
                plain_scale = ((self.W / 4) / Wp, (self.H / 4) / Hp)
            if dots:
                shape, kind = self.shapes.update(now, a.plain, 16.0, s.dots_level)
                if self.test_seconds and self.shapes.shown != getattr(self, "shapes_logged", 0):
                    self.shapes_logged = self.shapes.shown
                    sh = self.shapes.shape
                    log("hidden shape: %s at (%.0f, %.0f) r %d  %.0f\" = %.2f px" % (
                        ("square", "circle", "ring", "diamond")[sh["kind"]], sh["x"], sh["y"], sh["r"],
                        sh["arcsec"], sh["px"]))
            self.r.set_dots(dots_drawn, level_values(s.dots_level)[2] * smooth01(self.dots_fade),
                            plain_scale, shape, kind)
            # soft_switch: AI EVERYWHERE's clay and SPARSE's outline effect fade in and out over
            # SOFT_SWITCH_S instead of switching at once (same amounts once there)
            step = dt / SOFT_SWITCH_S if soft else 1.0
            self.ai_all = self._toward(getattr(self, "ai_all", 0.0), 1.0 if s.ai_scope == "everything" else 0.0, step)
            self.sparse_lv = self._toward(getattr(self, "sparse_lv", 0.0), 1.0 if s.sparse else 0.0, step)
            hold = soft and s.ai_scope == "media" and self.ai_all > 0.0
            if hold != getattr(self, "ai_hold_sent", False):
                self.ai_hold_sent = hold
                self.an_send.send(("ai_hold_all", hold))
            self.r.ai_all = smooth01(self.ai_all) if soft else 0.0     # 0: the mask alone decides, as before
            self.update_drift(now)
            self.ctx.viewport = (0, 1, self.W, self.H)   # window is H+1 tall; the extra bottom row is off-screen
            self.update_ai_weight(now, dt)
            # the weight's slow drift is passed on ~7 times a second, not every frame
            if now - getattr(self, "weight_at", 0.0) > 0.15:
                self.weight_at, self.weight_drawn = now, self.ai_weight
            self.r.clean, self.r.line_up = s.clean_edges, s.ai_line_up
            self.r.even_text = 1 if s.even_text else 0
            # the picture itself (both eyes): brought up to date, not on the screen yet
            self.r.screen_same = dedup and not self.frame_new
            self.frame_new = False
            self.r.ai_ease_s = float(getattr(s, "ai_ease_s", 0.0))
            self.r.ai_fit = bool(getattr(s, "ai_fit", False))
            self.r.ease_now = now
            self.r.ai_land_all = self.picture_moving(now)
            changed = self.r.prepare_scene(vs, s.depth_gain, s.ai_range_px * self.weight_drawn, a.ai_rect,
                                           s.ai_scope != "off" and a.ai is not None, mask_scale,
                                           smooth01(self.sparse_lv) if soft else (1.0 if s.sparse else 0.0))
            # what goes on top of it, in drawing order: (Renderer method, arguments)
            over = []
            t_dots = beat(now) if getattr(s, "shared_beat", False) else now     # dots fade on the shared beat
            for an in self.anchors:
                al = an.alpha(t_dots)
                if al <= 0:
                    continue
                disp, rgb = self.anchor_look(an, now)
                over.append(("draw_dot", (an.x, an.y, 5, disp, vs, rgb, s.anchor_opacity * al)))
            cue = self.shapes.cue(now) * s.dots_cue if dots else 0.0
            if cue > 0.0:
                over.append(("draw_frame", (cue, CUE_RGB, CUE_THICK)))   # a new hidden shape has just started
            lens = self.typing_lens_args(now, dt, vs)
            if lens:
                over.append(("draw_lens", lens))
            cw, ch = self.r.cursor_size
            hx, hy = self.cursor_hot
            cx, cy = self.cursor_xy
            over.append(("draw_sprite", (self.r.cursor_tex, cx - hx, cy - hy, cw, ch, self.cursor_disp, vs)))
            if now < self.hud_until:
                if self.hud_dirty:
                    self.build_hud()
                hw, hh = self.r.hud_size
                hud_disp = (self.layout.top_level + 0.5 * s.ai_range_px + 1.0) * s.depth_gain
                over.append(("draw_sprite", (self.r.hud_tex, (self.W - hw * 2) // 2, 40, hw * 2,
                                             hh / self.r.yscale, hud_disp, vs, 0.95)))
            eyes = self.view_eyes(now)
            below = 0.0
            if eyes > 0.0:
                ew, eh = self.r.eyes_size
                top_disp = (self.layout.top_level + 0.5 * s.ai_range_px + 1.0) * s.depth_gain
                eh /= self.r.yscale
                over.append(("draw_sprite", (self.r.eyes_tex, (self.W - ew * 2) // 2, (self.H - eh) // 2,
                                             ew * 2, eh, top_disp, vs, eyes)))
                below = eh / 2 + self.r.flash_size[1] + 20      # a message then goes under the eyes
            if now < self.flash_until:
                fw, fh = self.r.flash_size
                flash_disp = (self.layout.top_level + 0.5 * s.ai_range_px + 1.0) * s.depth_gain
                over.append(("draw_sprite", (self.r.flash_tex, (self.W - fw * 2) // 2, self.H // 2 - fh + below,
                                             fw * 2, fh / self.r.yscale, flash_disp, vs, 0.95)))
            snap = bool(self.snapshot and now - self.started > (self.test_seconds or 3) - 1.0)
            sig = (over, self.r.sprite_ver, self.r.tilt_y)
            if WHY_SHOWN is not None and dedup and not changed:
                # test aid (DEPTHSBS_WHY=1): why a frame is shown although the picture itself is as it was
                old = self.shown_sig or ([], None)
                if sig != old:
                    if [n for n, _ in over] != [n for n, _ in old[0]]:
                        why = "other things on top"
                    elif sig[1] != old[1]:
                        why = "a sprite's picture"
                    elif sig[2:] != old[2:]:
                        why = "tilt"
                    else:
                        why = "; ".join("%s %s" % (n, [i for i, (x, y) in enumerate(zip(a, b)) if x != y])
                                        for (n, a), (_, b) in zip(over, old[0]) if a != b)
                elif snap or self.force_present:
                    why = "asked for"
                elif now - self.last_present >= KEEP_ALIVE_S:
                    why = "keep-alive"
                else:
                    why = None
                if why:
                    WHY_SHOWN[why] = WHY_SHOWN.get(why, 0) + 1
            # skip_same: a frame that would be the same as the one on screen is not drawn or shown
            # (the screen keeps showing the last one)
            if (not dedup or changed or sig != self.shown_sig or snap or self.force_present
                    or now - self.last_present >= KEEP_ALIVE_S):
                self.r.present_scene()
                for name, args in over:
                    getattr(self.r, name)(*args)
                if snap:
                    save_png(self.snapshot, self.r.read_pixels())
                    save_png(self.snapshot.replace(".png", "_src.png"), self.r.read_screen_full())
                    self.ctx.viewport = (0, 1, self.W, self.H)
                    self.snapshot = None
                t_d = time.perf_counter()
                prof["draw"] += t_d - t_c
                self.stay_on_top(now)
                glfw.swap_buffers(self.win)
                glfw.poll_events()
                prof["swap"] += time.perf_counter() - t_d
                prof["shown"] += 1
                self.shown_sig, self.last_present, self.force_present = sig, now, False
            else:
                t_d = time.perf_counter()
                prof["draw"] += t_d - t_c
                self.stay_on_top(now)
                glfw.poll_events()
                # wait for the next desktop frame or the next screen refresh, whichever comes first
                while time.perf_counter() - now < self.refresh_s - 0.0015 and getattr(g, "pub", None) is None:
                    time.sleep(0.0005)       # (~1 ms on Windows)
                prof["idle"] += time.perf_counter() - t_d
            prof["n"] += 1
            frames += 1
            self.perf_frame(now)
            if now - t_fps > 1.0:
                spent = prof["idle"] + prof["swap"]
                self.check_rate((now - t_fps) - (spent - spent0), frames)
                spent0 = spent
                if now - stop_seen > 1.0:
                    stop_seen = now
                    if os.path.exists(STOP_PATH):      # the DepthSbS window asked this run to end
                        log("stop asked by the DepthSbS window")
                        return
                self.fps = frames / (now - t_fps)
                self.shown_ps = (prof["shown"] - shown0) / (now - t_fps) if dedup else None
                shown0 = prof["shown"]
                frames, t_fps = 0, now
                winapi.keep_topmost(self.hwnd)
                self.check_capture(now)
                if abs(self.layout.top_level - last_top) > 1e-3:
                    last_top = self.layout.top_level

    def log_summary(self):
        """The stop lines for the log. Written early in shutdown(): the steps after it can take over
        the 1.5 s the quit key allows before it ends the app the hard way (a run's
        summary was lost that way)."""
        a = getattr(self, "analyzer", None)
        log("stop fps %.1f" % self.fps,
            "ai_ms %.1f dev %s err %s" % (a.ai_ms, a.ai_device, a.error) if a else "",
            "layers %s" % (self.layout.layers if getattr(self, "layout", None) else ""),
            "elements %d uia_err %s" % (self.layout.n_elements, self.layout.error)
            if getattr(self, "layout", None) else "")
        r = getattr(self, "r", None)
        if r is not None and getattr(r, "ai_ease_s", 0.0) > 0.0:
            log("ai_ease_s %.1f: %d easing steps of new AI depth; ai_fit %s: picture under the AI changed %d times"
                % (r.ai_ease_s, r.ease_passes, getattr(r, "ai_fit", False), getattr(r, "fit_hits", 0)))
        sm = getattr(self, "sampler", None)
        if sm is not None and sm.n:
            sm.stop = True
            log(sm.report())
        p = getattr(self, "prof", None)
        if p and p["n"]:
            log("ms/frame", {k: round(v / p["n"] * 1000, 1) for k, v in p.items() if k not in ("n", "shown", "new")},
                "checks", p["n"], "frames shown", p.get("shown", 0.0), "new pictures", p.get("new", 0.0))
        g = getattr(self, "gcap", None)
        if g is not None and g.timing.get("frames"):
            t = dict(g.timing)
            n = t["frames"] + t.get("same_per_1000", 0.0)          # every frame Windows delivered
            log("capture thread ms per delivered frame",
                {k: round(t[k] / n * 1000, 2) for k in ("acquire", "unlock", "copy", "lock", "lock_busy", "compare") if k in t},
                "handed over", int(t["frames"]), "dropped as equal", int(t.get("same_per_1000", 0.0)),
                "equal-frame tests", int(t.get("compares", 0.0)), "given up", int(t.get("given_up", 0.0)), "times",
                "BOTH WAYS: %d answers, %d disagree, %d equal" % (
                    g.timing.get("both_ways", 0), g.timing.get("both_ways_disagree", 0), g.timing.get("both_ways_equal", 0))
                if g.timing.get("both_ways") else "")

    def shutdown(self):
        self.closing = True
        # never let shutdown itself hang the screen: hard exit if it takes over 8 s
        t = threading.Timer(8.0, hard_exit, args=("shutdown took too long",))
        t.daemon = True
        t.start()
        try:
            glfw.hide_window(self.win)
        except Exception:
            pass
        if not self.test_seconds:
            closing_notice.show()      # the steps below take a few seconds
        if not self.test_seconds and getattr(self, "auto", None):
            self.auto.save()          # first: the steps below can hang until the 8 s hard exit
            if self.tt:
                self.tt.save()
        try:
            self.log_summary()
        except Exception as e:
            log("stop summary failed: %r" % (e,))
        senders = [c for c in (getattr(self, "an_send", None), getattr(self, "lo_send", None)) if c]
        for c in senders:
            c.send("stop")
        for c in senders:
            c.flush(1.0)
        for p in getattr(self, "procs", []):
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        if getattr(self, "hotkeys", None):
            self.hotkeys.stop()
        if getattr(self, "cam", None):
            try:
                self.cam.stop()
            except Exception:
                pass
        if getattr(self, "gcap", None):
            self.gcap.close()
        if getattr(self, "bus", None):
            self.bus.close(unlink=True)
        if getattr(self, "mag", None):
            self.mag.close()
        try:
            self.save_settings()
            if not self.test_seconds:
                self.auto.save()
        except OSError:
            pass
        glfw.terminate()


def main():
    sys.setswitchinterval(0.001)
    test = None
    snap = None
    sets = {}
    args = sys.argv[1:]
    if "--test" in args:
        test = float(args[args.index("--test") + 1])
    if "--old" in args:      # the speed + quality tweaks off for this run (never saved)
        sets.update({k: False for k in TWEAKS})
    if "--snapshot" in args:
        snap = args[args.index("--snapshot") + 1]
    # tests: --set key=value (JSON value; never saved), --cmds "cmd@seconds,cmd@seconds"
    cmds = []
    for i, a in enumerate(args):
        if a == "--set":
            k, v = args[i + 1].split("=", 1)
            try:
                sets[k] = json.loads(v)
            except ValueError:
                sets[k] = v           # a plain word, e.g. auto_cycle=fixed
        if a == "--cmds":
            cmds = [(float(t), c) for c, t in (x.split("@") for x in args[i + 1].split(","))]
    if not test:             # test runs (see-through overlay) may run next to a real one
        mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "DepthSbS_single_instance")
        if ctypes.windll.kernel32.GetLastError() == 183:
            print("DepthSbS is already running")
            return 1
    try:
        if os.path.exists(STOP_PATH):
            os.remove(STOP_PATH)
        if os.path.exists(LOG) and os.path.getsize(LOG) > LOG_MAX:
            os.replace(LOG, LOG + ".old")
    except OSError:
        pass
    app = App(test, snap, sets, cmds)
    try:
        app.setup()
        app.loop()
    except Exception as e:
        import traceback
        log("crash", traceback.format_exc())
        raise
    finally:
        app.shutdown()
        # skip interpreter teardown: dxcam's COM objects crash when garbage-collected late
        if sys.stdout is not None:     # the packaged exe has no console
            sys.stdout.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
