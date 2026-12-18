"""The app's stall guard (main.App.watchdog), checked without the app: no window, nothing on screen.

  healthy  the loop beats for 8 s: no exit, nothing in the log
  stall    the loop stops in a call that lets other Python threads run: every thread's place is
           written, then the hard exit (as before, after 3 s)
  frozen   the loop stops in a call that holds Python's lock, so no Python thread can run: the
           second timer writes every thread's place and ends the process

Run: .venv/Scripts/python.exe tools/test_watchdog.py     (about 25 s)
"""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def child(case, log_path):
    import threading
    from depthsbs import main as M

    M.LOG = log_path
    M.STALL_DUMP_S = 3.0

    def fake_exit(reason):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("hard exit: %s\n" % reason)
        os._exit(3)

    M.hard_exit = fake_exit

    class Fake:
        closing = False
        started = time.perf_counter() - 100.0      # past the start-up grace
        heartbeat = time.perf_counter()

    app = Fake()
    threading.Thread(target=M.App.watchdog, args=(app,), daemon=True, name="watchdog").start()
    t_end = time.perf_counter() + (8.0 if case == "healthy" else 1.0)
    while time.perf_counter() < t_end:
        app.heartbeat = time.perf_counter()
        time.sleep(0.01)
    if case == "healthy":
        app.closing = True
        time.sleep(1.0)
        time.sleep(4.0)                            # the second timer must be off by now
        os._exit(0)
    if case == "stall":
        time.sleep(30.0)                           # other threads run
    else:
        sum(range(4 * 10 ** 9))                    # one long call that keeps Python's lock
    os._exit(9)                                    # nothing stopped it


def main():
    if len(sys.argv) > 2:
        return child(sys.argv[1], sys.argv[2])
    bad = 0

    def check(name, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, info), flush=True)

    for case, want in (("healthy", 0), ("stall", 3), ("frozen", 1)):
        fd, log_path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        t0 = time.perf_counter()
        try:
            code = subprocess.run([sys.executable, os.path.abspath(__file__), case, log_path], timeout=60).returncode
        except subprocess.TimeoutExpired:
            code = "none in 60 s"
        took = time.perf_counter() - t0
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
        os.remove(log_path)
        if case == "healthy":
            check("healthy: runs on, nothing written", code == want and text == "", "exit %s, %d chars" % (code, len(text)))
        elif case == "stall":
            check("stall: hard exit after 3 s, as before", code == want and "hard exit: drawing loop stalled for 3 s" in text
                  and took < 12, "exit %s after %.1f s" % (code, took))
            check("stall: every thread's place is in the log first",
                  "drawing loop stalled: every thread's place follows" in text and "test_watchdog.py" in text
                  and text.index("place follows") < text.index("hard exit"), text.count("File "))
        else:
            check("frozen: the second timer ends the process", code == want and took < 15, "exit %s after %.1f s" % (code, took))
            check("frozen: every thread's place is in the log", "Timeout" in text and "test_watchdog.py" in text,
                  text.count("File "))
    print("RESULT:", "all passed" if not bad else "%d FAILED" % bad, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
