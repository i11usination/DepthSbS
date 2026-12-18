"""Thin ctypes wrappers for the Win32 calls the app needs."""
import ctypes
from ctypes import wintypes

import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
dwmapi = ctypes.windll.dwmapi

user32.GetWindowLongW.restype = ctypes.c_long
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
user32.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_ubyte, wintypes.DWORD]
user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetAncestor.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, wintypes.UINT]
dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
user32.GetIconInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
user32.DrawIconEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.HANDLE, ctypes.c_int,
                              ctypes.c_int, wintypes.UINT, wintypes.HBRUSH, wintypes.UINT]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                   ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.DeleteDC.argtypes = [wintypes.HDC]

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x80000
WS_EX_TRANSPARENT = 0x20
WS_EX_TOPMOST = 0x8
WS_EX_TOOLWINDOW = 0x80
WS_EX_NOACTIVATE = 0x8000000
WS_EX_APPWINDOW = 0x40000
LWA_ALPHA = 0x2
WDA_EXCLUDEFROMCAPTURE = 0x11
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
GA_ROOT = 2
HWND_TOPMOST = wintypes.HWND(-1)
SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x2, 0x1, 0x10


def set_dpi_aware():
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()


def screen_size():
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def make_overlay(hwnd, alpha=255):
    """Click-through, never focused, topmost, hidden from screen capture.
    Click-through (WS_EX_TRANSPARENT) windows don't count as covering for browsers' hidden-video
    pausing, so alpha 255 is safe there and lets Windows skip drawing what lies underneath."""
    ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    ex = (ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE) & ~WS_EX_APPWINDOW
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex)
    user32.SetLayeredWindowAttributes(hwnd, 0, int(alpha), LWA_ALPHA)
    ok = hide_from_capture(hwnd)
    keep_topmost(hwnd)
    return ok


def hide_from_capture(hwnd):
    return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))


def hidden_from_capture(hwnd):
    """Does Windows still keep this window out of screen captures? (True if it can't tell.)"""
    a = wintypes.DWORD()
    if not user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(a)):
        return True
    return a.value == WDA_EXCLUDEFROMCAPTURE


ABOVE_NORMAL_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS = 0x8000, 0x20, 0x4000
THREAD_PRIORITY_HIGHEST = 2


class _PowerThrottling(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


def set_priority(process_class, render_thread=False):
    """CPU priority of this process (all its threads, including the graphics driver's
    helper threads, which otherwise starve under load and make frames wait), and opt out
    of Windows power throttling: the overlay never has focus, so Windows would otherwise
    treat it as a background app and run it on slow, power-saving clocks."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE       # pseudo-handles (-1, -2) must stay 64-bit
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    me = k32.GetCurrentProcess()
    ok = k32.SetPriorityClass(me, process_class)
    if render_thread:
        ok = k32.SetThreadPriority(k32.GetCurrentThread(), THREAD_PRIORITY_HIGHEST) and ok
    try:
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        st = _PowerThrottling(1, 0x1, 0x0)     # EXECUTION_SPEED: controlled, not throttled
        ok = k32.SetProcessInformation(me, 4, ctypes.byref(st), ctypes.sizeof(st)) and ok   # ProcessPowerThrottling
    except (AttributeError, OSError):
        pass
    return bool(ok)


def set_process_priority(pid, process_class):
    """Set another process's priority right after starting it (a child would otherwise start
    at normal priority and load its libraries slowly on a busy computer)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(0x0200 | 0x1000, False, pid)   # SET_INFORMATION | QUERY_LIMITED_INFORMATION
    if not h:
        return False
    ok = k32.SetPriorityClass(h, process_class)
    k32.CloseHandle(h)
    return bool(ok)


def keep_topmost(hwnd):
    user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


user32.GetTopWindow.restype = wintypes.HWND
user32.GetTopWindow.argtypes = [wintypes.HWND]
user32.GetWindow.restype = wintypes.HWND
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
GW_HWNDNEXT = 2


def overlay_covered(hwnd, max_walk=64):
    """True if a visible window (a tooltip, a hover popup, another always-on-top app)
    sits above the overlay. Such a window would show flat, un-3D'd, over the 3D view."""
    h = user32.GetTopWindow(None)
    me = int(hwnd)
    for _ in range(max_walk):
        if not h:
            return False
        if int(h) == me:
            return False
        if user32.IsWindowVisible(h):
            return True
        h = user32.GetWindow(h, GW_HWNDNEXT)
    return False


# ---------------------------------------------------------------- cursor
class CURSORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("hCursor", wintypes.HANDLE), ("ptScreenPos", wintypes.POINT)]


class ICONINFO(ctypes.Structure):
    _fields_ = [("fIcon", wintypes.BOOL), ("xHotspot", wintypes.DWORD), ("yHotspot", wintypes.DWORD),
                ("hbmMask", wintypes.HBITMAP), ("hbmColor", wintypes.HBITMAP)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


def cursor_info():
    ci = CURSORINFO()
    ci.cbSize = ctypes.sizeof(ci)
    if not user32.GetCursorInfo(ctypes.byref(ci)):
        return None, 0, 0, False
    return ci.hCursor, ci.ptScreenPos.x, ci.ptScreenPos.y, bool(ci.flags & 1)


class Dib:
    """A 32-bit top-down GDI bitmap we can draw into and read as numpy."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(bmi)
        bmi.biWidth, bmi.biHeight, bmi.biPlanes, bmi.biBitCount = w, -h, 1, 32
        self.bits = ctypes.c_void_p()
        self.dc = gdi32.CreateCompatibleDC(None)
        self.bmp = gdi32.CreateDIBSection(self.dc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        self.old = gdi32.SelectObject(self.dc, self.bmp)

    def array(self):
        buf = (ctypes.c_ubyte * (self.w * self.h * 4)).from_address(self.bits.value)
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.h, self.w, 4).copy()

    def fill(self, value):
        ctypes.memset(self.bits, value, self.w * self.h * 4)

    def close(self):
        gdi32.SelectObject(self.dc, self.old)
        gdi32.DeleteObject(self.bmp)
        gdi32.DeleteDC(self.dc)


def cursor_image(hcursor, size=48):
    """Render a cursor to RGBA (black/white trick recovers alpha, also for inverting I-beams).
    Returns (rgba uint8 HxWx4, hotspot_x, hotspot_y)."""
    ii = ICONINFO()
    hx = hy = 0
    if user32.GetIconInfo(hcursor, ctypes.byref(ii)):
        hx, hy = ii.xHotspot, ii.yHotspot
        if ii.hbmMask:
            gdi32.DeleteObject(ii.hbmMask)
        if ii.hbmColor:
            gdi32.DeleteObject(ii.hbmColor)
    dib = Dib(size, size)
    DI_NORMAL = 3
    dib.fill(0)
    user32.DrawIconEx(dib.dc, 0, 0, hcursor, 0, 0, 0, None, DI_NORMAL)
    on_black = dib.array()[..., :3].astype(np.float32) / 255.0
    dib.fill(255)
    user32.DrawIconEx(dib.dc, 0, 0, hcursor, 0, 0, 0, None, DI_NORMAL)
    on_white = dib.array()[..., :3].astype(np.float32) / 255.0
    dib.close()
    alpha = np.clip(1.0 - (on_white - on_black).mean(axis=2), 0.0, 1.0)
    inverted = (on_white.mean(axis=2) < on_black.mean(axis=2) - 0.5)
    color = np.where(alpha[..., None] > 1e-3, on_black / np.maximum(alpha[..., None], 1e-3), 0.0)
    color = np.clip(color, 0, 1)
    # inverting pixels (text I-beam): draw black with a white halo so it shows on any background
    if inverted.any():
        color[inverted] = 0.0
        alpha[inverted] = 1.0
        halo = np.zeros_like(inverted)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                halo |= np.roll(np.roll(inverted, dy, 0), dx, 1)
        halo &= ~inverted & (alpha < 0.5)
        color[halo] = 1.0
        alpha[halo] = 0.9
    rgba = np.dstack([color[..., ::-1], alpha])  # BGR -> RGB
    return (rgba * 255).astype(np.uint8), hx, hy


class Magnifier:
    """Hide/show the real system cursor (covers custom app cursors too)."""

    def __init__(self):
        self.mag = ctypes.windll.Magnification
        self.ok = bool(self.mag.MagInitialize())
        self.hidden = False

    def hide(self):
        if self.ok and not self.hidden:
            self.mag.MagShowSystemCursor(False)
            self.hidden = True

    def show(self):
        if self.ok and self.hidden:
            self.mag.MagShowSystemCursor(True)
            self.hidden = False

    def close(self):
        self.show()
        if self.ok:
            self.mag.MagUninitialize()


def restore_cursor_everywhere():
    """Used by the launcher after the app exits for any reason."""
    try:
        mag = ctypes.windll.Magnification
        if mag.MagInitialize():
            mag.MagShowSystemCursor(True)
            mag.MagUninitialize()
    except OSError:
        pass
    SPI_SETCURSORS = 0x57
    user32.SystemParametersInfoW(SPI_SETCURSORS, 0, None, 0)


# ---------------------------------------------------------------- windows
EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
SKIP_CLASSES = {"Progman", "WorkerW", "Windows.UI.Core.CoreWindow", "ApplicationFrameTitleBarWindow",
                "EdgeUiInputTopWndClass", "NarratorHelperWindow"}


def _class(hwnd):
    buf = ctypes.create_unicode_buffer(128)
    user32.GetClassNameW(hwnd, buf, 128)
    return buf.value


def _cloaked(hwnd):
    v = wintypes.DWORD()
    dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(v), ctypes.sizeof(v))
    return v.value != 0


def _rect(hwnd):
    r = wintypes.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def visible_windows(exclude=()):
    """Top-level visible windows, top of the stack first: [(hwnd, (l, t, r, b), class)]."""
    out = []

    def cb(hwnd, _):
        if hwnd in exclude or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        cls = _class(hwnd)
        if cls in SKIP_CLASSES or _cloaked(hwnd):
            return True
        ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if ex & WS_EX_TRANSPARENT and ex & WS_EX_LAYERED:
            return True  # other click-through overlays
        l, t, r, b = _rect(hwnd)
        if r - l < 8 or b - t < 8:
            return True
        out.append((hwnd, (l, t, r, b), cls))
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    return out


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def last_input_tick():
    li = LASTINPUTINFO()
    li.cbSize = ctypes.sizeof(li)
    user32.GetLastInputInfo(ctypes.byref(li))
    return li.dwTime


def idle_ms_between(tick, last):
    """Idle time from two 32-bit tick counts. Input arriving between the two reads makes `last`
    the newer one: that is 0 idle, not 49.7 days (the counter's wrap)."""
    d = (tick - last) & 0xFFFFFFFF
    return 0 if d >= 0x80000000 else d


def idle_seconds():
    """Seconds since the last mouse / keyboard input."""
    last = last_input_tick()
    return idle_ms_between(ctypes.windll.kernel32.GetTickCount(), last) / 1000.0


def foreground_root():
    h = user32.GetForegroundWindow()
    return user32.GetAncestor(h, GA_ROOT) if h else None


def root_of(hwnd):
    """Top-level window that a window (or child window) belongs to."""
    return user32.GetAncestor(hwnd, GA_ROOT) if hwnd else None
