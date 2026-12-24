"""Gap test: finds the longest ghost gap you don't notice (your "edge").

Gap mode (a baseline under every stressor) stops the ghost briefly every 4-8 s; the length is your edge.
This test measures that edge.

  first test   starts near 0 (STEP_BIG) and climbs in big steps until the first "heard", then small steps
               (STEP) bounce around the edge; floor STEP
  later tests  start AT your saved edge and only go up: the edge never drops below what you have
  rule         3 gaps in a row not noticed -> one step longer; noticed -> one step shorter (not below the
               floor). This settles where a gap is noticed about 1 time in 5: mostly seamless.
  ends         after REVERSALS turning points (small steps only); edge = their mean (never below the floor);
               a later test also ends once FLOOR_STOP gaps at the floor were noticed (edge unchanged)
  catch        about 1 moment in 5 has no gap at all; tapping on more than FALSE_MAX of them voids the test
"""
import random

STEP_BIG = 0.06          # seconds per step until the first "heard" (first test only)
STEP = 0.03              # seconds per step after that
UP_AFTER = 3             # unnoticed gaps in a row before one step longer
REVERSALS = 6            # turning points that end the test
CATCH = 0.2              # share of moments with no gap
FALSE_MAX = 0.3          # most taps on no-gap moments allowed (share of them)
MIN_CATCH = 4            # catch moments needed before FALSE_MAX is judged (and 2+ false taps)
FLOOR_STOP = 6           # gaps noticed AT the floor that end a later test early: no change today
MAX_LEN = 2.0            # longest gap the test will try
MAX_GAPS = 90            # safety stop
TAP_WINDOW = 1.5         # seconds after a moment in which a tap counts as "heard"
SPACING = (4.0, 8.0)     # seconds between moments


class GapStair:
    def __init__(self, level=0.0, seed=None):
        self.floor = float(level or 0.0)
        self.first = self.floor <= 0.0
        self.big = self.first
        self.x = STEP_BIG if self.first else self.floor
        if self.first:
            self.floor = STEP
        self.rng = random.Random(seed)
        self.run = 0
        self.dir = 0
        self.revs = []
        self.catches = self.false = self.gaps = self.at_floor = 0
        self.pending = None
        self.history = []

    def next(self):
        """The next moment: the gap length in seconds, or 0.0 for a catch moment (no gap)."""
        if self.gaps > 0 and self.rng.random() < CATCH:
            self.pending = 0.0
        else:
            self.pending = self.x
        return self.pending

    def respond(self, heard):
        """Record the answer to the last moment (heard = tapped within TAP_WINDOW)."""
        x0 = self.pending
        self.pending = None
        if x0 is None:
            return
        self.history.append((round(x0, 3), bool(heard)))
        if x0 == 0.0:
            self.catches += 1
            self.false += bool(heard)
            return
        self.gaps += 1
        new_dir = 0
        if heard:
            self.run = 0
            if not self.first and x0 <= self.floor + 1e-9:
                self.at_floor += 1
            if self.big:
                self.big = False             # first "heard": switch to small steps, start counting
                self.dir = 0
            else:
                new_dir = -1
            self.x = max(self.floor, self.x - (STEP if not self.big else STEP_BIG))
        else:
            self.run += 1
            if self.run >= UP_AFTER:
                self.run = 0
                new_dir = 1 if not self.big else 0
                self.x = min(MAX_LEN, self.x + (STEP_BIG if self.big else STEP))
        if new_dir:
            if self.dir and new_dir != self.dir:
                self.revs.append(x0)
            self.dir = new_dir

    def skip(self):
        """The music was silent during the last moment: it doesn't count."""
        self.pending = None

    def done(self):
        return (len(self.revs) >= REVERSALS or self.gaps >= MAX_GAPS
                or (not self.first and self.at_floor >= FLOOR_STOP))

    def voided(self):
        return self.catches >= MIN_CATCH and self.false >= 2 and self.false > FALSE_MAX * self.catches

    def result(self):
        """The new edge in seconds, or None when the test is void (too many taps on no-gap moments)."""
        if self.voided():
            return None
        if len(self.revs) >= 2:
            edge = sum(self.revs[-REVERSALS:]) / len(self.revs[-REVERSALS:])
        else:
            edge = self.x
        base = 0.0 if self.first else self.floor
        return round(max(base, edge), 3)


def level(tests):
    """The saved edge: the best gap result from any device (it only ever goes up), 0 when none."""
    best = 0.0
    for t in tests or []:
        v = (t.get("results") or {}).get("gap") or {}
        if v.get("threshold"):
            best = max(best, float(v["threshold"]))
    return best


if __name__ == "__main__":
    # simulated listener: notices a gap with a smooth chance around a true edge
    import math
    for true_edge, start in ((0.35, 0.0), (0.60, 0.0), (0.35, 0.30), (0.20, 0.30)):
        res = []
        for s in range(200):
            st = GapStair(start, seed=s)
            r = random.Random(1000 + s)
            while not st.done():
                g = st.next()
                p = 0.03 if g == 0 else 1 / (1 + math.exp(-(g - true_edge) / 0.04))
                st.respond(r.random() < p)
            res.append(st.result())
        ok = [x for x in res if x is not None]
        print("true edge %.2f, saved %.2f: result mean %.3f (min %.3f max %.3f), void %d/200, gaps ~%d"
              % (true_edge, start, sum(ok) / len(ok), min(ok), max(ok), len(res) - len(ok), st.gaps))
