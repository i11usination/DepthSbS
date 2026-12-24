"""Ghost stressor levels: listening minutes, test results, and the stressor sizes they give.

Rule:
  - Each stressor has a limit from the calibration test (calib.py): the size at which you are
    right ~79% of the time. With no test yet, standard starting values are used.
  - Level = whole hours of listening with that stressor, 0..8.
  - The size starts easy at level 0 and reaches the limit at level 8:
      room  x (1 - coherence)   = limit * (0.5 + 0.5 u)        (bigger = harder)
      place gap                 = limit * (2 - u), at most D_MAX (smaller = harder)
      sep   gap                 = limit * (2 - u), at most SEP_MAX (far out on both sides), at least SEP_MIN
    with u = level / 8. The room's slow "breathing" shrinks too: ratio 3.0 -> 1.5.
  - Per stressor, the limit is the median of the newest 3 tests (either device) that measured it, so a
    single tired or lucky test can't swing it.
  - Separation tests carry "way": 2 (bass and melody both move). As soon as there is one, tests without
    it, from versions where only the bass moved, no longer count for Separation.
"""
import datetime as _dt
import math
import os

from . import paths
from .engine import D_MAX, SEP_MAX, SEP_MIN

PROGRESS = os.path.join(paths.STATE, "ghost_progress.json")
TESTS = os.path.join(paths.STATE, "ghost_tests.json")
STRESSORS = ("room", "place", "sep")             # Speed was removed
TITLES = {"room": "Room (space around you)", "place": "Place (where the tune is)",
          "sep": "Separation (two ghosts)"}
UNITS = {"room": "1 - coherence", "place": "gap, pi", "sep": "gap, pi"}
# used until a calibration test measures that stressor (the values of a measured listener)
DEFAULT_LIMITS = {"room": 0.15, "place": 0.24 * math.pi, "sep": 0.62 * math.pi}
SEP_WAY = 2                        # how Separation places its two ghosts, see above
MEDIAN_OF = 3                      # a limit = median of the newest 3 tests of that stressor
MINUTES_PER_LEVEL = 60.0
MAX_LEVEL = 8


def now():
    return _dt.datetime.now().isoformat(timespec="seconds")


def own_minutes():
    return dict((paths.load_json(PROGRESS, {}) or {}).get("minutes", {}))


def add_minutes(mins):
    with paths.lock:
        prog = paths.load_json(PROGRESS, {}) or {}
        m = prog.setdefault("minutes", {})
        for k, v in mins.items():
            m[k] = round(m.get(k, 0.0) + v, 4)
        prog["updated"] = now()
        paths.save_json(PROGRESS, prog)


def own_tests():
    return list(paths.load_json(TESTS, []) or [])


def remove_test(index):
    """Undo one saved test (a test taken wrongly). Returns the removed record, or None."""
    with paths.lock:
        tests = own_tests()
        if not 0 <= index < len(tests):
            return None
        rec = tests.pop(index)
        paths.save_json(TESTS, tests)
        return rec


def add_test(rec):
    """Save a finished test; a record with the same date (the same sitting) is replaced."""
    with paths.lock:
        tests = own_tests()
        if tests and tests[-1].get("date") == rec["date"]:
            tests[-1] = rec
        else:
            tests.append(rec)
        paths.save_json(TESTS, tests[-60:])


def total_minutes(remote):
    out = own_minutes()
    for k, v in (remote or {}).items():
        out[k] = out.get(k, 0.0) + v
    return out


def limits(remote_tests):
    """Per stressor, the median of the newest MEDIAN_OF tests (any device) that measured it, so one bad
    test can't swing the level; with 2 tests their geometric mean; with none the standard starting value."""
    lim = dict(DEFAULT_LIMITS)
    src = {k: "starting value (no test yet)" for k in STRESSORS}
    seen = {k: [] for k in STRESSORS}
    for t in own_tests() + list(remote_tests or []):
        for k, v in (t.get("results") or {}).items():
            if k in seen and v.get("threshold"):
                seen[k].append((t.get("date", ""), float(v["threshold"]), t.get("device", "?"), v.get("way") == SEP_WAY))
    for k, rows in seen.items():
        if not rows:
            continue
        if k == "sep":
            rows = [r for r in rows if r[3]] or rows
        rows = sorted(set(rows))[-MEDIAN_OF:]
        vals = sorted(r[1] for r in rows)
        lim[k] = vals[len(vals) // 2] if len(vals) % 2 else math.sqrt(vals[0] * vals[-1])
        src[k] = "median of %d test%s, newest %s (%s)" % (len(rows), "" if len(rows) == 1 else "s",
                                                         rows[-1][0][:10], rows[-1][2])
    return lim, src


def level(minutes, key):
    return int(min(MAX_LEVEL, math.floor(minutes.get(key, 0.0) / MINUTES_PER_LEVEL)))


def params(lim, minutes):
    """Stressor sizes for the engine."""
    u = {k: level(minutes, k) / MAX_LEVEL for k in STRESSORS}
    return dict(
        room_x=min(0.95, lim["room"] * (0.5 + 0.5 * u["room"])),
        room_r=3.0 - 1.5 * u["room"],
        place_d=min(D_MAX, lim["place"] * (2.0 - u["place"])),
        sep_d=max(SEP_MIN, min(SEP_MAX, lim["sep"] * (2.0 - u["sep"]))),
        speed_r=0.0,                                       # Speed stressor removed: no wobble
    )


def apply(engine, p):
    for k, v in p.items():
        setattr(engine, k, v)
