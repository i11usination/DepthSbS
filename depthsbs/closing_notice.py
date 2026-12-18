"""A small "Closing DepthSbS..." box in the middle of the screen while the app shuts down.

Shutting down waits a few seconds for the helper processes, after the 3D picture is already gone,
so without this it looked as if the app had hung. A plain Windows box, drawn by its own thread so
it stays painted while shutdown() blocks; it disappears when the process ends."""
import ctypes
import threading
from ctypes import wintypes

TEXT = "Closing DepthSbS..."
W, H = 360, 90

WS_POPUP, WS_VISIBLE, WS_BORDER = 0x80000000, 0x10000000, 0x00800000
WS_EX_TOPMOST, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x8, 0x80, 0x08000000
SS_CENTER, SS_CENTERIMAGE = 0x1, 0x200
WM_SETFONT = 0x0030


def _run(ready):
    try:
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
        gdi32.CreateFontW.restype = wintypes.HFONT
        user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        hwnd = user32.CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, "STATIC", TEXT,
                                      WS_POPUP | WS_VISIBLE | WS_BORDER | SS_CENTER | SS_CENTERIMAGE,
                                      (sw - W) // 2, (sh - H) // 2, W, H, None, None, None, None)
        if hwnd:
            font = gdi32.CreateFontW(-26, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI")
            if font:
                user32.SendMessageW(hwnd, WM_SETFONT, font, 1)
            user32.UpdateWindow(hwnd)
        ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
    except Exception:
        ready.set()


def show():
    """Show the box (returns once it is on screen, at most 0.5 s). Never raises."""
    try:
        ready = threading.Event()
        threading.Thread(target=_run, args=(ready,), daemon=True, name="closing_notice").start()
        ready.wait(0.5)
    except Exception:
        pass
