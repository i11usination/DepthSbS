"""Self-capture guard (no window is shown): main's check_capture asks Windows once a second whether
the overlay is still hidden from screen capture and hides it again if not. This checks those two
calls on an invisible window: hidden -> seen as hidden; un-hidden -> noticed; hidden again -> hidden.
(The old guard guessed from the pixels and paused the overlay during dark film scenes; removed.)"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from depthsbs import winapi  # noqa: E402
import glfw  # noqa: E402


def main():
    glfw.init()
    glfw.window_hint(glfw.VISIBLE, False)
    win = glfw.create_window(64, 64, "self-capture test", None, None)
    hwnd = glfw.get_win32_window(win)
    fails = 0

    def check(what, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print("%s %s: %s" % ("ok  " if ok else "FAIL", what, got))

    check("hide_from_capture accepted", winapi.hide_from_capture(hwnd), True)
    check("seen as hidden", winapi.hidden_from_capture(hwnd), True)
    winapi.user32.SetWindowDisplayAffinity(hwnd, 0)            # what the guard must notice
    check("un-hidden window noticed", winapi.hidden_from_capture(hwnd), False)
    check("hidden again", winapi.hide_from_capture(hwnd) and winapi.hidden_from_capture(hwnd), True)
    glfw.destroy_window(win)
    glfw.terminate()
    print("ALL PASSED" if not fails else "%d FAIL" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
