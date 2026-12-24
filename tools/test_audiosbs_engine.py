"""Ghost engine checks, silent (nothing is played):
1. with a reference engine file given (an earlier copy of audiosbs/engine.py), both give the same output
   sample for sample on the same input and seed, in every stressor and with gap mode on;
2. the Windows volume and mute act on the finished sound: the real song keeps its loudness against the ghost;
3. Separation: bass and melody sit on opposite sides, equally far out, at every size;
4. defaults (gap mode on, 0.10 s gap).
Saving, damaged files, lost earphones and the tests are in tools/test_audiosbs_safety.py.
Usage: python tools/test_audiosbs_engine.py [reference_engine.py]"""
import importlib.util
import math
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


def level_db(y, fs, a, b):
    return 10 * math.log10(float(np.mean(y[int(a * fs):int(b * fs)] ** 2)) + 1e-20)


def steady(slider_db, mute_at=None, fs=48000, secs=20.0):
    """A steady tone chord through plain ghost at one position of the Windows slider."""
    e = engine.GhostEngine(fs, seed=7)
    e.rot_modes, e.reveal_start = [], 5.0
    t = np.arange(int(fs * secs)) / fs
    x = sum(0.12 * np.sin(2 * np.pi * f * t) for f in (220, 331, 442, 663, 990))
    x = np.stack([x, x], axis=1).astype(np.float32)
    out = []
    for i in range(0, len(x) - engine.BLOCK + 1, engine.BLOCK):
        off = mute_at is not None and i / fs >= mute_at
        e.win_gain = 0.0 if off else 10 ** (slider_db / 20)
        out.append(e.process(x[i:i + engine.BLOCK]))
    return np.concatenate(out)


full, low = steady(0.0), steady(-24.0)
gap = [level_db(y, 48000, 2, 4.5) - level_db(y, 48000, 8, 19) for y in (full, low)]
check("real song against ghost: the same at a low Windows volume", abs(gap[0] - gap[1]) < 0.1, "%.2f and %.2f dB" % tuple(gap))
check("the slider lowers the sound by its own amount", abs(level_db(full, 48000, 8, 19) - level_db(low, 48000, 8, 19) - 24) < 0.1)
check("mute is silent at once, also during the real song", level_db(steady(0.0, mute_at=2.0), 48000, 2.5, 4.5) < -150)

e = engine.GhostEngine(48000, seed=7)
e.rot_modes, e.rot_len = ["sep"], 1e9
for size in (engine.SEP_MAX, 0.7 * math.pi, engine.SEP_MIN):
    e.sep_d, e.state, e.mode = size, "ghost", "sep"
    a, b = e._targets()[1:3]
    check("Separation %.2f pi: opposite sides, equally far out" % (size / math.pi), abs(a + b) < 1e-9 and abs(abs(a - b) - size) < 1e-9)

d = paths.DEFAULTS
check("defaults: gap mode on, no vocal centre setting, step-back button off",
      d["gap"] is True and "centre" not in d and d["gap_step_back"] is False)
from audiosbs import live  # noqa: E402
check("gap before any test: 0.10 s", live.START_GAP == 0.10)
print("ALL PASS" if not bad else "%d FAILED" % bad)
