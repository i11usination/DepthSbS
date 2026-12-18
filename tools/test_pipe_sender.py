"""The drawing thread must never wait for a helper process (main.PipeSender). No window, ~10 s.

The stall: the layout process was sending its 1 MB map while the drawing thread was
sending it "media" notes; the pipe holds 8 KB, so each waited for the other to read, for good.

  1. the old way (sending straight from the "drawing" thread) gets stuck in that situation
  2. with PipeSender the drawing side goes on, reads the big message, and the helper then gets
     the newest note with a key, every message without a key in order, and "stop" last

Run: .venv/Scripts/python.exe tools/test_pipe_sender.py
"""
import multiprocessing as mp
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def helper(conn, quiet_s):
    """Like the layout process at its worst: does not read for a while, then sends 1 MB, then reads."""
    time.sleep(quiet_s)
    conn.send(("layout", np.zeros((540, 960), np.float16)))       # waits until the other side reads it
    got = []
    while True:
        m = conn.recv()
        if m == "stop":
            break
        got.append(m if not isinstance(m, tuple) or m[0] != "media" else ("media", int(m[1][0, 0])))
    conn.send(("got", got))


def note(i):
    a = np.zeros((34, 60), np.int32)                              # ~8 KB each, like a few "media" notes
    a[0, 0] = i
    return ("media", a)


def main():
    from depthsbs import main as M
    bad = 0

    def check(name, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, info), flush=True)

    # 1. the old way
    a, b = mp.Pipe()
    p = mp.Process(target=helper, args=(b, 1.0), daemon=True)
    p.start()
    sent = [0]

    def old_way():
        try:
            for i in range(12):
                a.send(note(i))
                sent[0] += 1
        except OSError:                 # (the helper is ended below, after the check)
            pass

    t = threading.Thread(target=old_way, daemon=True)
    t.start()
    t.join(4.0)
    check("the old way gets stuck (sender still waiting after 4 s)", t.is_alive(), "%d of 12 notes went out" % sent[0])
    p.terminate()

    # 2. with PipeSender
    a, b = mp.Pipe()
    p = mp.Process(target=helper, args=(b, 1.0), daemon=True)
    p.start()
    snd = M.PipeSender(a, "to helper")
    worst, big, t_end, i = 0.0, None, time.perf_counter() + 2.5, 0
    snd.send({"setting": 1})
    while time.perf_counter() < t_end:                            # the "drawing loop"
        t0 = time.perf_counter()
        snd.send(note(i), key="media")
        if i == 5:
            snd.send(("paused", True))
        if i == 9:
            snd.send(("paused", False))
        i += 1
        if a.poll():
            big = a.recv()
        worst = max(worst, time.perf_counter() - t0)
        time.sleep(0.01)
    last = i - 1
    check("with PipeSender the drawing side never waits", worst < 0.2, "longest pass %.0f ms, %d notes given" % (worst * 1000, i))
    check("the helper's big message arrives", big is not None and big[0] == "layout" and big[1].shape == (540, 960))
    snd.send("stop")
    check("everything goes out before the end", snd.flush(3.0))
    got = a.recv()[1] if a.poll(3.0) else None
    medias = [m[1] for m in got if isinstance(m, tuple) and m[0] == "media"] if got else []
    others = [m for m in got if not (isinstance(m, tuple) and m[0] == "media")] if got else []
    check("the helper gets the newest note", bool(medias) and medias[-1] == last and medias == sorted(medias),
          "%d of %d notes arrived, last %s (newest %d)" % (len(medias), i, medias[-1:] or None, last))
    check("messages without a key all arrive, in order", others == [{"setting": 1}, ("paused", True), ("paused", False)], others)
    p.join(2.0)
    check("the helper ends after \"stop\"", not p.is_alive())

    # 3. a helper that is gone
    a, b = mp.Pipe()
    b.close()
    snd = M.PipeSender(a, "to nobody")
    for i in range(20):
        snd.send(note(i))
    check("a helper that is gone: nothing waits, nothing raises", snd.flush(2.0) and snd.dead)
    print("RESULT:", "all passed" if not bad else "%d FAILED" % bad, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
