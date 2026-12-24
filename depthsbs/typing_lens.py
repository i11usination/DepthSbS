"""Typing lens: while you type, a strip of the line around the text cursor is shown at true
width (not squeezed into half the screen) just above that line, in both eyes, so letters
are as readable as on a normal screen.

TypingWatcher (a thread) notices that keys are being pressed (only THAT a key went down,
never which one; nothing is stored) and finds the text cursor ("caret"):
1. Windows' own caret (GetGUIThreadInfo): classic apps, and Chrome/Edge/Electron apps,
   which move a hidden system caret along with their text cursor for screen magnifiers;
2. the accessibility caret (MSAA OBJID_CARET) of the focused window;
3. a small focused input box (from the element scanner), when 1 and 2 find nothing.
LensView (main thread) turns that into a steady strip: the strip only re-centres when the
cursor nears its edge or changes line, so the text inside doesn't slide with every letter."""
import ctypes
import queue
import threading
import time
from ctypes import wintypes

from . import winapi

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# keys that count as typing / moving the text cursor (letters, digits, space, editing,
# punctuation, numpad, arrows, Home/End); shortcuts with Ctrl or Win held don't count
TYPING_VKS = ([0x08, 0x0D, 0x20, 0x2E, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28] + list(range(0x30, 0x3A))
              + list(range(0x41, 0x5B)) + list(range(0x60, 0x70)) + list(range(0xBA, 0xC1))
              + list(range(0xDB, 0xE0)) + [0xE2])
# keys that can OPEN the lens: typed characters only (letters, digits, numpad, punctuation). Space,
# Enter, arrows, Home/End, Backspace and Delete also drive videos, pages, games and menus, so they
# only keep an open lens open (space on a focused play button opened it)
OPEN_VKS = (list(range(0x30, 0x3A)) + list(range(0x41, 0x5B)) + list(range(0x60, 0x70))
            + list(range(0xBA, 0xC1)) + list(range(0xDB, 0xE0)) + [0xE2])
OPEN_SET = frozenset(OPEN_VKS)
VK_CONTROL, VK_LWIN, VK_RWIN = 0x11, 0x5B, 0x5C
OBJID_CARET = 0xFFFFFFF8

user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.c_void_p]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]


class GUITHREADINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("hwndActive", wintypes.HWND), ("hwndFocus", wintypes.HWND),
                ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
                ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND),
                ("rcCaret", wintypes.RECT)]


user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]
user32.GetGUIThreadInfo.restype = wintypes.BOOL


def _down(vk):
    return user32.GetAsyncKeyState(vk) & 0x8000


THREAD_INFO_ERR = [None]   # why the last lookup failed (log only)


def _thread_info():
    """The foreground thread's focus/caret info. Asks for thread 0 (= whichever thread is in front)
    first: inside the running app GetForegroundWindow() came back empty while typing, so the text cursor was never looked for."""
    gti = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
    if user32.GetGUIThreadInfo(0, ctypes.byref(gti)) and (gti.hwndActive or gti.hwndFocus):
        return (gti.hwndActive or gti.hwndFocus), gti
    fg = user32.GetForegroundWindow()
    if not fg:
        THREAD_INFO_ERR[0] = "no window in front"
        return None
    tid = user32.GetWindowThreadProcessId(fg, None)
    gti = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
    if not user32.GetGUIThreadInfo(tid, ctypes.byref(gti)):
        THREAD_INFO_ERR[0] = "thread info error %d" % ctypes.GetLastError()
        return None
    return fg, gti


def _system_caret(gti):
    if not gti.hwndCaret:
        return None
    r = gti.rcCaret
    if r.bottom - r.top < 4:
        return None
    p = wintypes.POINT(r.left, r.top)
    user32.ClientToScreen(gti.hwndCaret, ctypes.byref(p))
    return (p.x, p.y, p.x + max(1, r.right - r.left), p.y + (r.bottom - r.top))


class _Msaa:
    """Accessibility caret (needs COM on the calling thread; set up lazily)."""

    def __init__(self):
        self.ok = None
        self.iacc = None
        self.err = None     # last failure, for the log (caret not found live, found in a test)

    def _setup(self):
        try:
            import comtypes
            import comtypes.client
            comtypes.CoInitialize()
            comtypes.client.GetModule("oleacc.dll")
            from comtypes.gen.Accessibility import IAccessible
            self.iacc = IAccessible
            self.oleacc = ctypes.oledll.oleacc
            self.ok = True
        except Exception as e:
            self.ok = False
            self.err = "setup: %r" % e

    def caret(self, hwnd):
        if self.ok is None:
            self._setup()
        if not self.ok or not hwnd:
            return None
        try:
            p = ctypes.POINTER(self.iacc)()
            self.oleacc.AccessibleObjectFromWindow(wintypes.HWND(hwnd), wintypes.DWORD(OBJID_CARET),
                                                   ctypes.byref(self.iacc._iid_), ctypes.byref(p))
            if not p:
                self.err = "no caret object"
                return None
            x, y, w, h = p.accLocation(0)
            if h < 4:
                self.err = "caret height %d" % h
                return None
            return (x, y, x + max(1, w), y + h)
        except Exception as e:
            self.err = repr(e)[:80]
            return None


class _CaretWorker:
    """Runs the accessibility (MSAA) lookups on a thread of their own, with a time limit.
    That call can hang for good (the target window never answers); made on the
    watcher thread, it froze typing detection after the first key until a restart, and the
    lens never showed (log: typing seen for one 1.5 s spell, caret never found, no error).
    Now a hung call costs one lookup; after HUNG_S a fresh worker replaces the stuck one."""

    TIMEOUT_S = 0.25
    HUNG_S = 3.0
    MAX_WORKERS = 20         # stuck threads can't be killed; past this, MSAA is left alone

    def __init__(self):
        self.err = None
        self.workers = 0
        self._start()

    def _start(self):
        self.workers += 1
        self.busy_since = None
        self.req, self.res = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        threading.Thread(target=self._run, args=(self.req, self.res), daemon=True,
                         name="caret-msaa").start()

    def _run(self, req, res):
        msaa = _Msaa()
        while True:
            hwnd = req.get()
            try:
                c = msaa.caret(hwnd)
            except Exception as e:
                c, msaa.err = None, repr(e)[:80]
            if msaa.err:
                self.err = msaa.err
                msaa.err = None
            res.put(c)

    def caret(self, hwnd):
        if self.busy_since is not None:              # the last call ran over its time limit
            try:
                self.res.get_nowait()                # it has finished since: the worker is free
                self.busy_since = None
            except queue.Empty:
                if time.perf_counter() - self.busy_since < self.HUNG_S or self.workers >= self.MAX_WORKERS:
                    return None
                self._start()                        # stuck for good: leave it, use a new one
        self.req.put(hwnd)
        try:
            return self.res.get(timeout=self.TIMEOUT_S)
        except queue.Empty:
            self.busy_since = time.perf_counter()
            self.err = "accessibility lookup hung (that window isn't answering)"
            return None


def find_caret(msaa, focus_rect=None):
    """Screen rect (l, t, r, b) of the text cursor, and how it was found; (None, None) if none."""
    ti = _thread_info()
    if ti:
        fg, gti = ti
        c = _system_caret(gti)
        if c:
            return c, "system"
        c = msaa.caret(gti.hwndFocus or fg)
        if c:
            return c, "msaa"
    if focus_rect:
        l, t, r, b = focus_rect
        if 8 <= b - t <= 80 and r - l >= 40:          # a single-line input box: use its left part
            h = min(b - t, 32)
            cy = (t + b) // 2
            return (l + 12, cy - h // 2, l + 13, cy + h // 2), "focus box"
    return None, None


class TypingWatcher(threading.Thread):
    """Notices typing (30 checks a second) and, while typing, where the text cursor is."""

    def __init__(self, hold_s=1.5):
        super().__init__(daemon=True, name="typing")
        self.hold_s = hold_s
        self.enabled = True
        self.stop_flag = False
        self.typed_at = -1e9
        self.caret = None          # (l, t, r, b) or None
        self.how = None
        self.focus_rect = None     # set by the main process from the element scanner
        self.msaa = None
        self.front = ""            # front window title when the text cursor was last looked for (log only)
        self._quiet = None         # the time of the last input, once the keys were looked at well after it: none down

    def _typed(self):
        """2: a typed character (may open the lens), 1: another typing key (keeps it open), 0: none."""
        # no input at all since the keys were last looked at, and none was down: nothing can have
        # changed (asking Windows about 75 keys 30 times a second takes 2% of a core)
        last = winapi.last_input_tick()
        if last is not None and last == self._quiet:
            return 0
        settled = last is not None and (kernel32.GetTickCount() - last) & 0xFFFFFFFF > 100
        hit = self._look_at_keys()
        self._quiet = last if settled and not hit else None
        return hit

    def _look_at_keys(self):
        hit = 0
        for vk in TYPING_VKS:
            if user32.GetAsyncKeyState(vk) & 0x8001:   # down now, or pressed since last check
                hit = max(hit, 2 if vk in OPEN_SET else 1)
        if hit and (_down(VK_CONTROL) or _down(VK_LWIN) or _down(VK_RWIN)):
            return 0       # a shortcut (copy, paste, our own Ctrl+Alt keys), not typing
        return hit

    def run(self):
        msaa = self.msaa = _CaretWorker()
        while not self.stop_flag:
            now = time.perf_counter()
            if not self.enabled:
                self.caret = None
                time.sleep(0.1)
                continue
            k = self._typed()
            if k == 2 or (k == 1 and now - self.typed_at < self.hold_s):
                self.typed_at = now
            if now - self.typed_at < self.hold_s:
                try:
                    c, how = find_caret(msaa, self.focus_rect)
                except Exception as e:
                    c, how = None, None
                    msaa.err = "find: %r" % e
                if not c:
                    ti = _thread_info()
                    buf = ctypes.create_unicode_buffer(80)
                    user32.GetWindowTextW(ti[0] if ti else user32.GetForegroundWindow(), buf, 80)
                    self.front = buf.value[:40] + ("" if ti else " / " + str(THREAD_INFO_ERR[0]))
                if c:                      # keep the last position if the cursor blinks out
                    self.caret, self.how = c, how
            else:
                self.caret = None
            time.sleep(1 / 30)


class LensView:
    """Steady strip placement from the caret, plus fade in/out. Pure math (no drawing)."""

    def __init__(self, screen_wh):
        self.W, self.H = screen_wh
        self.src = None            # (x0, y0, w, h) source rect in screen px
        self.caret = None
        self.alpha = 0.0
        self.line_y = None

    def update(self, caret, active, dt, width_px, zoom):
        """caret: (l, t, r, b) or None. Returns (src rect, caret rect, opacity) or None."""
        target = 1.0 if (active and caret) else 0.0
        rate = 8.0 if target > self.alpha else 10.0      # in ~0.3 s, gone ~0.4 s after the hold ends
        self.alpha += (target - self.alpha) * min(1.0, dt * rate)
        if target == 0.0 and self.alpha < 0.02:
            self.alpha, self.src, self.line_y = 0.0, None, None
            return None
        if caret:
            self._place(caret, width_px, zoom)
            self.caret = caret
        if self.src is None:
            return None
        return self.src, self.caret, self.alpha

    def _place(self, caret, width_px, zoom):
        l, t, r, b = caret
        ch = b - t
        cy = (t + b) / 2.0
        # never wider than one eye's half (minus a margin) once zoomed
        sw = min(float(width_px), (self.W / 2.0 - 24.0) / zoom)
        sh = min(90.0, max(22.0, ch * 1.8))
        new_line = self.line_y is None or abs(cy - self.line_y) > ch * 0.5
        x0 = None if self.src is None else self.src[0]
        if new_line or x0 is None:
            x0 = l - 0.3 * sw
        elif l > x0 + 0.85 * sw:                         # typed towards the right edge
            x0 = l - 0.3 * sw
        elif l < x0 + 0.15 * sw:                         # moved back towards the left edge
            x0 = l - 0.7 * sw
        sw, sh = float(round(sw)), float(round(sh))
        x0 = float(round(min(max(0.0, x0), self.W - sw)))       # whole pixels keep the text sharp
        y0 = float(round(min(max(0.0, cy - sh / 2.0), self.H - sh)))
        self.line_y = cy
        self.src = (x0, y0, sw, sh)
