"""Drifting page parts (setting `drift`).

While auto mode runs, one page part at a time (a paragraph, box, button, picture or small
window, from the same element scan that builds the window/element depth) slowly comes forward
or goes back, holds, and settles again; then a pause, then another part. Depth that keeps
changing makes the brain detect it again each time; a fixed layout gets tuned out, and the
mouse lift only happens where the mouse is.

- Size: drawn at random (log-uniform) from the running block's range, in arcseconds, so the
  same block always means the same kind of work. FINE (and the dots block) sit around the
  sharpness limit; every CLEAR_EVERY-th of those is a clear one, so the brain keeps looking.
- Place: mostly near where you work (text cursor while typing, else the mouse), where depth
  is seen sharpest; the rest anywhere. HEAVY's big drifts never take the part you're on.
- Timing: fade in FADE s (smootherstep), hold, fade out, pause; all random. The slow fade keeps a tiny drift
  invisible to one eye alone (only stereo sees it).
- During the dots block only the text of a part drifts, never the plain areas the dots sit in
  (a drifting box would carry its dots and look like a hidden shape). That masking is drawn by
  the shader (renderer.set_drift text_only).
- Sides (setting `drift_sides`: as constant as in the
  middle area): a second PageDrift(sides=True) runs at the same time with the same sizes, fades,
  holds and pauses, but only on parts lying wholly more than NEAR_PX from where you work (and never
  the part the middle drift has), so
  side vision keeps meeting depth changes while the middle drift goes on exactly as before.
- Quick shifts (setting `quick_shifts`) and picture / word shifts (hunt_extra.py) use hunt=True: same parts
  and sizes as FINE, but fast: fade HUNT_FADE s,
  hold HUNT_HOLD, pause HUNT_GAP, so a FINE-sized change keeps jumping around the page.
- Shared beat (setting `shared_beat`): every shift takes its steps at the same moments, 30 a second,
  instead of each on its own, so one redraw serves them all. Parts, sizes, starts, ends and random
  numbers are as without it; a step lands up to 33 ms earlier or later.
- Locked: no keys, no settings beyond on/off. Changing it = edit the tables below.
"""
import math
import random

# block -> (smallest, largest) drift in arcseconds
SIZES = {"fine": (8.0, 40.0), "dots": (8.0, 40.0), "sparse": (30.0, 150.0),
         "ai_all": (30.0, 150.0), "heavy": (100.0, 600.0)}
CLEAR = {"fine": (60.0, 120.0), "dots": (60.0, 120.0)}     # the occasional clear one
CLEAR_EVERY = 4
FADE = 2.0               # 2 s fades are smoother than 1 s (same sizes)
HOLD = (3.0, 8.0)
GAP = (2.0, 6.0)
HUNT_FADE = 0.4         # quick shifts: fast, but not a jump (fine depth needs ~0.5 s to be seen)
HUNT_HOLD = (1.0, 2.0)
HUNT_GAP = (0.0, 0.3)
NEAR_SHARE = 0.7          # share of drifts placed near where you work
NEAR_PX = 350             # "near": part centre within this many screen px
MIN_W, MIN_H = 24, 12     # smallest part, screen px
MAX_AREA = 0.35           # largest part, share of the screen (a whole screen drifting shows nothing)
AVOID_PAD = 24            # HEAVY: parts within this of the point you're on are left alone
STEP_S = 1.0 / 30         # depth is redrawn at most 30 times a second while a drift fades


def beat_no(now):
    """Number of the shared beat (30 a second) that `now` falls in."""
    return math.floor(now * 30.0)


def beat(now):
    """The moment the current shared beat started."""
    return beat_no(now) / 30.0


def _smooth(t):
    """Smootherstep: starts and ends with no jolt (speed and acceleration both 0)."""
    t = min(1.0, max(0.0, t))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


class PageDrift:
    def __init__(self, arcmin_per_px, screen_wh, rng=None, sides=False, hunt=False):
        self.arcmin_per_px = arcmin_per_px
        self.W, self.H = screen_wh
        self.rng = rng or random.Random()
        self.scale = 1.0          # quick_shift_scale / word_shift_scale: sizes times this (1 = as set)
        self.sides = sides        # True: only parts away from where you work (drift_sides)
        self.fade, self.hold, self.gap = (HUNT_FADE, HUNT_HOLD, HUNT_GAP) if hunt else (FADE, HOLD, GAP)
        self.cur = None           # dict: rect, px, born, hold, block, arcsec
        self.next_at = None
        self.shown = 0            # drifts started (log)
        self.fine_count = 0
        self.shared = False       # shared_beat: steps at the moments all shifts share

    def reset(self, now):
        self.cur = None
        self.next_at = now + self.rng.uniform(*self.gap)

    def _usable(self, parts):
        out = []
        big = MAX_AREA * self.W * self.H
        for l, t, r, b in parts:
            w, h = r - l, b - t
            if w >= MIN_W and h >= MIN_H and w * h <= big:
                out.append((l, t, r, b))
        return out

    def _pick(self, block, parts, focus):
        parts = self._usable(parts)
        fx, fy = focus
        if block == "heavy":
            p = AVOID_PAD
            parts = [q for q in parts if not (q[0] - p <= fx <= q[2] + p and q[1] - p <= fy <= q[3] + p)]
        if not parts:
            return None
        if self.sides:              # the whole part lies beyond NEAR_PX (a big part reaching in is not "the sides")
            far = [q for q in parts
                   if math.hypot(max(q[0] - fx, 0, fx - q[2]), max(q[1] - fy, 0, fy - q[3])) > NEAR_PX]
            return far[self.rng.randrange(len(far))] if far else None
        near = [q for q in parts
                if math.hypot((q[0] + q[2]) / 2 - fx, (q[1] + q[3]) / 2 - fy) <= NEAR_PX]
        pool = near if near and self.rng.random() < NEAR_SHARE else parts
        return pool[self.rng.randrange(len(pool))]

    def _size(self, block):
        lo, hi = SIZES[block]
        if block in CLEAR:
            self.fine_count += 1
            if self.fine_count % CLEAR_EVERY == 0:
                lo, hi = CLEAR[block]
        arcsec = math.exp(self.rng.uniform(math.log(lo), math.log(hi)))
        return arcsec * self.rng.choice((-1.0, 1.0)) * self.scale

    def update(self, now, block, parts, focus):
        """Returns (rect in screen px or None, extra disparity in screen px now)."""
        if block not in SIZES:
            self.cur = None
            return None, 0.0
        if self.next_at is None:
            self.next_at = now + self.rng.uniform(*self.gap)
        c = self.cur
        if c is not None and now - c["born"] >= 2 * self.fade + c["hold"]:
            self.cur = c = None
            self.next_at = now + self.rng.uniform(*self.gap)
        if c is None:
            if now < self.next_at or not parts:
                return None, 0.0
            rect = self._pick(block, parts, focus)
            if rect is None:
                self.next_at = now + 1.0
                return None, 0.0
            arcsec = self._size(block)
            c = self.cur = {"rect": rect, "arcsec": arcsec, "px": arcsec / 60.0 / self.arcmin_per_px,
                            "born": now, "hold": self.rng.uniform(*self.hold), "block": block}
            self.shown += 1
        if self.shared:
            t = max(0.0, beat(now) - c["born"])                 # the same 30 moments a second for every shift
        else:
            t = math.floor((now - c["born"]) / STEP_S) * STEP_S     # 30 steps a second: fewer depth redraws
        f = self.fade
        a = _smooth(t / f) * _smooth((2 * f + c["hold"] - t) / f)
        return c["rect"], c["px"] * a
