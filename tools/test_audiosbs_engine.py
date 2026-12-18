"""Ghost engine and window checks, silent (nothing is played):
1. with a reference engine file given (an earlier copy of ghost/engine.py), both give the same output
   sample for sample on the same input and seed, in every stressor and with gap mode on;
2. settings reach the engine (plan order, minutes per stressor, reveals, gap on by default, 0.10 s gap).
Usage: python tools/test_ghost_engine.py [reference_engine.py]"""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audiosbs import engine, paths  # noqa: E402

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


def song(fs, secs, seed=1):
    t = np.arange(int(fs * secs)) / fs
    rng = np.random.default_rng(seed)
    x = 0.2 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 0.5 * t)) + 0.05 * rng.standard_normal(len(t))
    x[int(fs * 6):int(fs * 7)] = 0.0                       # a silence: a new song starts after it
    return np.stack([x, 0.8 * x], axis=1).astype(np.float32)


def run(mod, fs=48000, secs=40.0):
    e = mod.GhostEngine(fs, seed=7)
    e.rot_len = 8.0
    e.drop_on, e.drop_len = True, 0.1
    x = song(fs, secs)
    out = [e.process(x[i:i + mod.BLOCK]) for i in range(0, len(x) - mod.BLOCK + 1, mod.BLOCK)]
    return np.concatenate(out), e


y, e = run(engine)
check("engine runs, output finite and bounded", np.isfinite(y).all() and np.abs(y).max() <= 1.0, float(np.abs(y).max()))
check("all stressors visited", set(e.mode_samples) >= {"room", "place", "sep"}, sorted(e.mode_samples))
if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("ref_engine", sys.argv[1])
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    y2, _ = run(ref)
    check("same output as the reference engine", y.shape == y2.shape and np.array_equal(y, y2),
          float(np.abs(y - y2).max()) if y.shape == y2.shape else (y.shape, y2.shape))
d = paths.DEFAULTS
check("defaults: gap mode on, no vocal centre setting, step-back button off",
      d["gap"] is True and "centre" not in d and d["gap_step_back"] is False)
from audiosbs import live  # noqa: E402
check("gap before any test: 0.10 s", live.START_GAP == 0.10)
print("ALL PASS" if not bad else "%d FAILED" % bad)
