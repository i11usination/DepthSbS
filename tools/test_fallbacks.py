"""The quick ways of doing things need a certain Windows part, library or driver. Without it the plain way must
take over by itself, with the same results. Everything is made up here: no window, no graphics card needed."""
import multiprocessing as mp
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from depthsbs import analysis, motion, renderer, typing_lens, workers
from depthsbs.config import Settings

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


# 1. the copy out of the graphics chip's memory
rng = np.random.default_rng(1)
keep = renderer._CHIP_COPY
for label, func in (("Windows' copy", keep), ("not there", None), ("refused", lambda *a: -1)):
    renderer._CHIP_COPY = func
    ok = True
    for n in (0, 1, 2879, 2880, 2881, 3 * 683 * 384, 3 * 960 * 540, 3 * 1720 * 720, 3 * 1920 * 1080):
        src, out = rng.integers(0, 256, n, np.uint8), np.zeros(n, np.uint8)
        renderer.chip_copy(out, src)
        ok &= np.array_equal(out, src)
    check("half-size copy, %s: same bytes" % label, ok)
renderer._CHIP_COPY = keep

# 2. numpy's matrix library: found or not, the same depth map
a, b = rng.random((182, 322), np.float32), rng.random((322, 182), np.float32)
want = a @ b
keep_find, motion._BLAS[0] = motion._blas, None
motion._blas = lambda: None
motion.one_thread()
with motion.all_threads():
    got = a @ b
check("matrix library not found: works as it is", np.allclose(got, want, rtol=1e-6))
motion._blas = keep_find
motion.one_thread()
check("one thread: same product", np.allclose(a @ b, want, rtol=1e-6), "found" if motion._BLAS[0] else "not found")

# 3. "is a message waiting?" on the pipes between the processes
keep_api = workers._winapi
for label, api in (("quick look", keep_api), ("poll()", None)):
    workers._winapi = api
    p, q = mp.Pipe()
    empty = not workers.has_data(q)
    p.send({"parallel": False})
    full = workers.has_data(q)
    q.recv()
    empty &= not workers.has_data(q)
    p.close()
    try:
        workers.has_data(q) and q.recv()
        closed = False
    except (EOFError, OSError):
        closed = True
    check("pipe, %s" % label, empty and full and closed, (empty, full, closed))
workers._winapi = keep_api


# 4. the depth AI: the job handed over, or a plain run() when the driver can't
class Binding:
    def __init__(self, s):
        self.s = s

    def bind_cpu_input(self, name, x):
        self.x = x

    def bind_output(self, *a):
        if self.s.fail == "bind":
            raise RuntimeError("not supported")

    def copy_outputs_to_cpu(self):
        if self.s.fail == "copy":
            raise RuntimeError("not supported")
        return [self.x * 2]


class Session:
    def __init__(self, provider, fail=""):
        self.provider, self.fail, self.plain = provider, fail, 0
        self.io_binding = lambda: Binding(self)

    def get_providers(self):
        return [self.provider, "CPUExecutionProvider"]

    def get_outputs(self):
        return [type("O", (), {"name": "depth"})]

    def run_with_iobinding(self, io):
        pass

    def run(self, names, feed):
        self.plain += 1
        return [feed["x"] * 2]


an = analysis.Analyzer.__new__(analysis.Analyzer)
an._ai_times = analysis.weakref.WeakKeyDictionary()
x = rng.random((1, 3, 14, 14), np.float32)
for label, s, plain in (("graphics card", Session("DmlExecutionProvider"), 0),
                        ("graphics card that refuses the job", Session("DmlExecutionProvider", "bind"), 5),
                        ("graphics card that refuses the result", Session("DmlExecutionProvider", "copy"), 5),
                        ("processor", Session("CPUExecutionProvider"), 5)):
    ok = all(np.array_equal(an._run_model(s, "x", x), x * 2) for _ in range(5))
    check("depth AI, %s" % label, ok and s.plain == plain, "%d of 5 plain runs" % s.plain)

# 5. Windows doesn't say when the last input was: the keys are asked every time
tw = typing_lens.TypingWatcher.__new__(typing_lens.TypingWatcher)
tw._quiet = None
asked = [0]
tw._look_at_keys = lambda: asked.__setitem__(0, asked[0] + 1) or 0
keep_api = typing_lens.winapi
typing_lens.winapi = type("W", (), {"last_input_tick": staticmethod(lambda: None)})
for _ in range(4):
    tw._typed()
typing_lens.winapi = keep_api
check("no time of the last input: keys asked every time", asked[0] == 4, asked[0])
check("depth AI rate, step and range as before", (Settings().ai_max_rate, Settings().ai_range_px) == (8.0, 6.0))
sys.exit(1 if bad else 0)
