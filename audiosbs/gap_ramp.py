"""Gap ramp: the gap length climbs by itself while you listen with gap mode on; you step it back when breaks show.

  climb       +CLIMB (5%) per hour of gap-mode listening (Room and Separation time with gap mode on)
  step back   the Breaks showing button, then type "Confirm": length x (1 - BACK), at most once per
              BACK_GAP_MIN minutes; never below the floor
  floor       starts at the tested edge. After LOCK_H hours of gap mode with no step back, the floor rises to
              the length at the start of those hours (proven, so it never falls again). A gap test result
              also lifts the floor, and sets the length to the result (never below the floor).

State (audiosbs_data/gap_ramp.json):
  {"len": s, "floor": s, "clean_h": h, "clean_start": s, "last_back": iso or "", "updated": iso}
"""
import datetime as dt
import math

CLIMB = 0.05             # share of the length added per hour of gap-mode listening (compounding)
BACK = 0.15              # share taken off by one step back
BACK_GAP_MIN = 10.0      # minutes before another step back counts
LOCK_H = 2.0             # hours of gap mode with no step back that lock the floor
MAX_LEN = 2.0            # seconds, longest gap


def _now():
    return dt.datetime.now().isoformat(timespec="seconds")


def fresh(edge):
    return dict(len=edge, floor=edge, clean_h=0.0, clean_start=edge, last_back="", updated=_now())


def fix(st, edge):
    """Fill gaps in a stored state and apply the tested edge as a floor (it only lifts)."""
    if not st or not st.get("len"):
        return fresh(edge)
    st = dict(st)
    st.setdefault("clean_h", 0.0)
    st.setdefault("last_back", "")
    st["floor"] = max(float(st.get("floor", 0.0)), edge)
    st["len"] = min(MAX_LEN, max(float(st["len"]), st["floor"]))
    st["clean_start"] = max(float(st.get("clean_start", st["len"])), st["floor"])
    return st


def advance(st, hours):
    """Gap-mode listening time passed: climb, and lock the floor after LOCK_H clean hours."""
    if hours <= 0 or st["len"] <= 0:
        return st
    st = dict(st)
    while hours > 1e-9:
        step = min(hours, LOCK_H - st["clean_h"])
        st["len"] = min(MAX_LEN, st["len"] * math.exp(math.log(1 + CLIMB) * step))
        st["clean_h"] += step
        hours -= step
        if st["clean_h"] >= LOCK_H - 1e-9:
            st["floor"] = max(st["floor"], st["clean_start"])
            st["clean_start"] = st["len"]
            st["clean_h"] = 0.0
    st["updated"] = _now()
    return st


def back_ok(st, now=None):
    if not st.get("last_back"):
        return True
    now = now or dt.datetime.now()
    try:
        last = dt.datetime.fromisoformat(st["last_back"])
    except ValueError:
        return True
    return (now - last).total_seconds() >= BACK_GAP_MIN * 60


def step_back(st, now=None):
    """Breaks showing: take BACK off (not below the floor); the clean hours start again."""
    st = dict(st)
    st["len"] = max(st["floor"], st["len"] * (1 - BACK))
    st["clean_h"] = 0.0
    st["clean_start"] = st["len"]
    st["last_back"] = (now or dt.datetime.now()).isoformat(timespec="seconds")
    st["updated"] = _now()
    return st


def on_test(st, result):
    """A gap test result lifts the floor and sets the length (never below the floor)."""
    st = dict(st)
    st["floor"] = max(st["floor"], result)
    st["len"] = max(st["floor"], result)
    st["clean_h"] = 0.0
    st["clean_start"] = st["len"]
    st["updated"] = _now()
    return st


def newest(*states):
    """The state to continue from: the most recently updated of this and the other devices'."""
    best = None
    for s in states:
        if s and s.get("len") and (best is None or str(s.get("updated", "")) > str(best.get("updated", ""))):
            best = s
    return best


def describe(st):
    return "gap %.3f s | floor %.3f | %.1f h since last step back" % (st["len"], st["floor"], st["clean_h"])


if __name__ == "__main__":
    s = fresh(0.105)
    for h in range(12):
        s = advance(s, 1.0)
        print("hour %2d: %s" % (h + 1, describe(s)))
    s = step_back(s)
    print("step back: " + describe(s))
    s2 = step_back(s)
    print("back again at once: allowed %s" % back_ok(s))
    for _ in range(3):
        s = step_back(dict(s, last_back=""))
    print("3 more steps back: " + describe(s) + "  (floor holds)")
    print("test 0.20: " + describe(on_test(s, 0.20)))
