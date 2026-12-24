"""Heavy work runs in separate processes so the drawing loop never waits on it:
- analysis process: media mask, AI depth, anchor spots, from a half-size desktop copy
  the drawing process shares through memory (framebus.py)
- layout process: window stacking + UI Automation element depth
Each sends small results back through a pipe; the main process sends settings changes."""
import time
from dataclasses import fields

import numpy as np

from .config import Settings

try:
    import _winapi
except ImportError:
    _winapi = None


def has_data(conn):
    """conn.poll() without its slow part (~0.15 ms a call on Windows, and it hands Python's lock over
    several times, so on a busy computer a call takes 1-3 ms; made 50-100 times a second here): only
    looks whether bytes are waiting. A closed pipe raises OSError, as poll() + recv() did."""
    h = getattr(conn, "_handle", None)
    if h is None or _winapi is None or not hasattr(conn, "_got_empty_message"):
        return conn.poll()
    return bool(conn._got_empty_message or _winapi.PeekNamedPipe(h)[0] != 0)


def _apply(settings, d):
    for f in fields(Settings):
        if f.name in d:
            setattr(settings, f.name, d[f.name])


def _drain_settings(conn, settings):
    while has_data(conn):
        msg = conn.recv()
        if msg == "stop":
            return False
        if isinstance(msg, tuple) and msg[0] == "paused":   # 3D paused/resumed (not a saved setting)
            settings.paused = msg[1]
            continue
        if isinstance(msg, tuple) and msg[0] == "media":    # photo/video rects for media_guard (layout)
            settings.media_rects = msg[1]
            continue
        if isinstance(msg, tuple) and msg[0] == "ai_hold_all":   # soft_switch: AI clay fading out
            settings.ai_hold_all = msg[1]
            continue
        _apply(settings, msg)
    return True


def _log(*a):
    import os
    from .config import ROOT
    with open(os.path.join(ROOT, "depthsbs.log"), "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n")


def analysis_worker(conn, settings_dict, bus_name, bus_shape):
    import os
    try:
        _analysis_worker(conn, settings_dict, bus_name, bus_shape)
    except Exception:
        import traceback
        _log("analysis worker crashed", traceback.format_exc())
    os._exit(0)   # skip teardown: onnxruntime/DirectML objects can crash when garbage-collected late


def _analysis_worker(conn, settings_dict, bus_name, bus_shape):
    from . import winapi
    # above normal only while the model loads (at normal priority a busy computer delayed the
    # load by over a minute); after that normal, sharing the CPU fairly: at above normal it took
    # so much from a fully busy machine that drawing fell from ~55 to ~22 fps. When it falls
    # behind, the drawing process fades AI depth instead of letting it wobble.
    winapi.set_priority(winapi.ABOVE_NORMAL_PRIORITY_CLASS)
    from .analysis import Analyzer
    from .framebus import FrameBus
    s = Settings()
    _apply(s, settings_dict)
    bus = FrameBus(bus_shape, name=bus_name)
    an = Analyzer(s, bus.read)
    an.start()
    _log("analysis worker started")
    last = (None, None, None, None)
    last_status = 0.0
    load_logged = False
    last_still = False
    last_media = None
    try:
        while True:
            if not _drain_settings(conn, s):
                break
            now = time.perf_counter()
            if not load_logged and hasattr(an, "load_s"):
                load_logged = True
                winapi.set_priority(winapi.NORMAL_PRIORITY_CLASS)
                _log("AI model ready in %.1f s on GPU %s" % (an.load_s, an.ai_device), an.error or "")
            if now - last_status > 1.0:
                last_status = now
                conn.send(("status", an.ai_ms, an.ai_device, an.error, an.rate))
                if int(now) % 10 == 0:
                    _log("analysis", "rate %.1f/s ai %.0f ms" % (an.rate, an.ai_ms), getattr(an, "stage_ms", {}),
                         "moved %d sharpened %d" % (an.moved, an.sharpened) if s.ai_follow_motion or s.ai_sharp_stills else "",
                         "model loads %d (%.0f s)" % (an.loads, an.extra_load_s),
                         "skips", dict(an.skips),
                         "loaded " + ", ".join(an.load_log) if an.load_log else "")
                    an.skips.update(dict.fromkeys(an.skips, 0))
                    del an.load_log[:]
            if an.ai is not last[0]:
                conn.send(("ai", an.ai, an.ai_rect, an.ai_ms, an.ai_device, an.error, an.guide, an.ai_fresh))
            if an.mask is not last[1]:
                conn.send(("mask", an.mask, an.mask_shape_px))
            if an.anchor_cands is not last[2]:
                conn.send(("anchors", an.anchor_cands))
            if an.plain is not last[3]:
                conn.send(("plain", an.plain, an.plain_shape_px))
            if an.still != last_still:
                last_still = an.still
                conn.send(("still", an.still))
            if an.media_rects is not last_media:
                last_media = an.media_rects
                conn.send(("media", an.media_rects))
            last = (an.ai, an.mask, an.anchor_cands, an.plain)
            time.sleep(0.01)
    except (BrokenPipeError, EOFError, OSError):
        pass
    finally:
        an.stop_flag = True


def layout_worker(conn, settings_dict, screen_wh, exclude, bus_name=None, bus_shape=None):
    import os
    try:
        _layout_worker(conn, settings_dict, screen_wh, exclude, bus_name, bus_shape)
    except Exception:
        import traceback
        _log("layout worker crashed", traceback.format_exc())
    os._exit(0)


def _layout_worker(conn, settings_dict, screen_wh, exclude, bus_name=None, bus_shape=None):
    from . import winapi
    winapi.set_dpi_aware()
    winapi.set_priority(winapi.BELOW_NORMAL_PRIORITY_CLASS)   # window/element depth can wait a moment
    from .layout import ElementScanner, LayoutBuilder, LocalScanner, SideScanner
    get_frame = None
    if bus_name:   # the half-size screen copy (a second reader of the AI's frame bus): keeps depth edges out of text
        from .framebus import FrameBus
        get_frame = FrameBus(bus_shape, name=bus_name).read

    s = Settings()
    _apply(s, settings_dict)

    def cursor():
        h, x, y, _ = winapi.cursor_info()
        return x, y

    sc = ElementScanner(s, cursor)
    loc = LocalScanner(s, cursor, screen_wh, exclude)     # deep scan around the mouse (deep_local)
    sc.local = loc                                        # runs in the scanner's own UIA thread
    side = SideScanner(s, screen_wh, exclude)               # parts across the window (drift_sides)
    sc.side = side
    lb = LayoutBuilder(s, screen_wh, set(exclude), sc, get_frame, loc, side)
    side.scroll_now = lambda: getattr(lb, "scroll_total", 0)
    sc.start()
    lb.start()
    ver = -1
    side_ver = 0
    focus = None
    try:
        while True:
            if not _drain_settings(conn, s):
                break
            if sc.focus_text != focus:   # focused TEXT BOX (typing lens fallback when no text cursor is found)
                focus = sc.focus_text
                conn.send(("focus", focus))
            if lb.version != ver:
                with lb.snap_lock:               # the map together with where it lands at once
                    ver, mp, snaps = lb.version, lb.map, lb.snaps
                    lb.snaps = []
                conn.send(("layout", mp.astype(np.float16), lb.layers, lb.top_level,
                           len(sc.tree), sc.error, list(lb.parts),
                           (lb.n_local, round(loc.took * 1000), getattr(lb, "n_guarded", 0), lb.n_page), snaps))
            if lb.side_ver != side_ver:      # drift_sides: on their own (the map is sent only when it changes)
                side_ver = lb.side_ver
                conn.send(("side", list(lb.side_parts), "%d boxes, %d ms" % (
                    len(side.result[1]) if side.result else 0, round(side.took * 1000))))
            time.sleep(0.02)
    except (BrokenPipeError, EOFError, OSError):
        pass
    finally:
        sc.stop_flag = lb.stop_flag = True
