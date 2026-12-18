"""Global hotkeys (RegisterHotKey) on their own thread; commands go into a queue."""
import ctypes
import queue
import threading
from ctypes import wintypes

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x1, 0x2, 0x4000
WM_HOTKEY, WM_QUIT = 0x312, 0x12
VK_PAUSE, VK_PRIOR, VK_NEXT = 0x13, 0x21, 0x22
WM_SET_ACTIVE = 0x8001          # WM_APP + 1: (un)register the non-essential hotkeys
WM_SET_CAL = 0x8002             # (un)register SPACE and Esc, only while the tilt is being measured
CAL_KEYS = {201: (0x20, "cal_press"), 202: (0x1B, "cal_stop")}
ALWAYS = {"pause", "quit"}      # keys that work even while 3D is paused

# (modifiers, virtual key, command, description)
BINDINGS = [
    (MOD_CONTROL | MOD_ALT, ord("X"), "depth_up", "Ctrl+Alt+X  more depth"),
    (MOD_CONTROL | MOD_ALT, ord("W"), "depth_down", "Ctrl+Alt+W  less depth"),
    (MOD_CONTROL | MOD_ALT, ord("P"), "view", "Ctrl+Alt+P  parallel / cross view"),
    (MOD_CONTROL | MOD_ALT, ord("K"), "keep_ratio", "Ctrl+Alt+K  keep 16:9 / squeeze"),
    (MOD_CONTROL | MOD_ALT, ord("A"), "ai_scope", "Ctrl+Alt+A  AI depth: media / everything / off"),
    (MOD_CONTROL | MOD_ALT, ord("S"), "sparse", "Ctrl+Alt+S  sparse depth (edges only)"),
    (MOD_CONTROL | MOD_ALT, ord("N"), "anchors", "Ctrl+Alt+N  anchors on/off"),
    (MOD_CONTROL | MOD_ALT, ord("E"), "elements", "Ctrl+Alt+E  element depth on/off"),
    (MOD_CONTROL | MOD_ALT, ord("H"), "hud", "Ctrl+Alt+H  show HUD"),
    (MOD_CONTROL | MOD_ALT, ord("D"), "dots", "Ctrl+Alt+D  stereo dots on/off"),
    (MOD_CONTROL | MOD_ALT, ord("F"), "dots_easier", "Ctrl+Alt+F  stereo dots easier"),
    (MOD_CONTROL | MOD_ALT, ord("G"), "dots_harder", "Ctrl+Alt+G  stereo dots harder"),
    (MOD_CONTROL | MOD_ALT, ord("J"), "dots_answer", "Ctrl+Alt+J  stereo dots: show the shape"),
    (MOD_CONTROL | MOD_ALT, ord("T"), "auto", "Ctrl+Alt+T  auto mode on/off"),
    (MOD_CONTROL | MOD_ALT, ord("L"), "lens", "Ctrl+Alt+L  typing lens on/off"),
    (MOD_CONTROL | MOD_ALT, ord("Z"), "lens_zoom", "Ctrl+Alt+Z  typing lens bigger / true size"),
    (MOD_CONTROL | MOD_ALT, ord("B"), "pause", "Ctrl+Alt+B  pause / resume 3D"),
    (MOD_CONTROL | MOD_ALT, ord("C"), "quit", "Ctrl+Alt+C  quit"),
    (0, VK_PAUSE, "quit", "Pause key  panic quit"),
]
# only with tilt_train on
TILT_BINDINGS = [
    (MOD_CONTROL | MOD_ALT, ord("R"), "tilt", "Ctrl+Alt+R  tilt on/off"),
    (MOD_CONTROL | MOD_ALT, ord("U"), "cal", "Ctrl+Alt+U  measure the max tilt"),
]


def key_name(cmd):
    """The shortcut that runs this command now, as text (for messages on screen)."""
    for mod, vk, c, desc in BINDINGS + TILT_BINDINGS:
        if c == cmd:
            return desc.split("  ", 1)[0]
    return cmd


def with_keys(bindings, custom):
    """The bindings with the shortcuts changed in settings (`keys`: command -> "Ctrl+Alt+X").
    Only the first binding of a command changes (the Pause key stays a panic quit)."""
    from . import keys
    out, done = [], set()
    for mod, vk, cmd, desc in bindings:
        got = keys.parse(custom.get(cmd, "")) if cmd not in done and custom.get(cmd) else None
        done.add(cmd)
        if got:
            mod, vk = got
            desc = keys.text(mod, vk) + "  " + desc.split("  ", 1)[-1]
        out.append((mod, vk, cmd, desc))
    return out


def hard_exit(reason):
    """Last-resort exit: give the pointer back and kill this process immediately.
    The launcher (run.py) then restores the pointer again, and the worker
    processes notice their pipe is gone and exit too."""
    import os
    import time
    try:
        from .winapi import restore_cursor_everywhere
        restore_cursor_everywhere()
        from .config import ROOT
        with open(os.path.join(ROOT, "depthsbs.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + "hard exit: %s\n" % reason)
    except Exception:
        pass
    os._exit(3)


class Hotkeys(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="hotkeys")
        self.q = queue.Queue()
        self.tid = None
        self.failed = []

    def _register(self, active):
        """active=False (3D paused): only pause/resume and quit stay registered; every other
        key combination is released so other programs receive it normally."""
        for i, (mod, vk, cmd, desc) in enumerate(BINDINGS):
            hid = i + 1
            want = active or cmd in ALWAYS
            if want and hid not in self.registered:
                if user32.RegisterHotKey(None, hid, mod | MOD_NOREPEAT, vk):
                    self.registered.add(hid)
                else:
                    self.failed.append(desc)
            elif not want and hid in self.registered:
                user32.UnregisterHotKey(None, hid)
                self.registered.discard(hid)

    def set_active(self, active):
        """Thread-safe: hotkeys must be (un)registered on the thread that owns them."""
        if self.tid:
            user32.PostThreadMessageW(self.tid, WM_SET_ACTIVE, 1 if active else 0, 0)

    def set_cal(self, on):
        """Tilt calibration: SPACE and Esc come here instead of to other programs while it runs."""
        if self.tid:
            user32.PostThreadMessageW(self.tid, WM_SET_CAL, 1 if on else 0, 0)

    def run(self):
        self.tid = kernel32.GetCurrentThreadId()
        self.registered = set()
        self._register(True)
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_SET_ACTIVE:
                self._register(bool(msg.wParam))
                continue
            if msg.message == WM_SET_CAL:
                for hid, (vk, _) in CAL_KEYS.items():
                    user32.UnregisterHotKey(None, hid)
                    if msg.wParam and not user32.RegisterHotKey(None, hid, MOD_NOREPEAT, vk):
                        self.q.put("cal_nokey")
                continue
            if msg.message == WM_HOTKEY and msg.wParam in CAL_KEYS:
                self.q.put(CAL_KEYS[msg.wParam][1])
                continue
            if msg.message == WM_HOTKEY and 1 <= msg.wParam <= len(BINDINGS):
                cmd = BINDINGS[msg.wParam - 1][2]
                self.q.put(cmd)
                if cmd == "quit":
                    # works even if the drawing loop is stuck: hard exit after 1.5 s
                    t = threading.Timer(1.5, hard_exit, args=("quit key",))
                    t.daemon = True
                    t.start()
        for hid in list(self.registered):
            user32.UnregisterHotKey(None, hid)

    def stop(self):
        if self.tid:
            user32.PostThreadMessageW(self.tid, WM_QUIT, 0, 0)
