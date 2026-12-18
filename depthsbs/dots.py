"""Hidden shapes for the stereo-dot layer.

Every few seconds a shape (square, circle, ring or diamond) is placed in a plain area.
Inside it, the dots get a little extra depth, so the shape floats in front of or behind
the dots. Neither eye's picture shows it; only stereo matching does (like a random-dot
stereogram). Depth fades in and out over a second, so no outline ever appears in one eye.

How hard it is = LEVELS, changed only by you (Ctrl+Alt+F easier, Ctrl+Alt+G harder); the
program never adjusts it. Each shape's depth is drawn at random (log-uniform) from the level's
range. From level 2 on, every 3rd shape is a clear one, so you keep knowing what to look for.
"""
import math
import random

import numpy as np

# (shallowest, deepest shape in arcsec; dot strength 0..1). On this screen 62" = 1 px.
LEVELS = (
    (250.0, 500.0, 0.50),
    (120.0, 400.0, 0.45),
    (60.0, 250.0, 0.40),
    (30.0, 150.0, 0.30),
    (10.0, 120.0, 0.20),
)
CLEAR = (300.0, 500.0)      # depth range of the clear shapes, arcsec
CLEAR_EVERY = 3
CUE_S = 0.8                 # length of the soft edge flash when a new shape starts
CUE_THICK = 3.0             # its line width, output px
CUE_RGB = (0.35, 0.62, 1.0)


def level_values(level):
    """(min arcsec, max arcsec, opacity) of level 1..len(LEVELS)."""
    return LEVELS[min(len(LEVELS), max(1, int(level))) - 1]


KINDS = ("square", "circle", "ring", "diamond")
FADE = 1.0          # s to fade depth in / out
HOLD = (8.0, 12.0)  # s at full depth
GAP = (2.0, 4.0)    # s between shapes
SIZES = (170, 140, 110, 80, 60)   # radius px; the largest that fits anywhere is used


class HiddenShapes:
    def __init__(self, arcmin_per_px):
        self.arcmin_per_px = arcmin_per_px
        self.shape = None          # dict while a shape is up
        self.next_at = 0.0
        self.shown = 0
        self.last = None           # the shape before the current one, for answer()
        self.last_end = 0.0

    def reset(self, now):
        self.shape = self.last = None
        self.next_at = now + random.uniform(*GAP)

    def cue(self, now):
        """0..1: strength of the "new shape" flash (one soft pulse as the shape starts)."""
        if self.shape is None:
            return 0.0
        t = (now - self.shape["t0"]) / CUE_S
        return math.sin(math.pi * t) if 0.0 < t < 1.0 else 0.0

    def _covered(self, plain, scale_px):
        """The empty area under the shape is gone (scrolled, another window): nothing left to see."""
        s = self.shape
        r0, r1 = int((s["y"] - s["r"]) / scale_px), int((s["y"] + s["r"]) / scale_px) + 1
        c0, c1 = int((s["x"] - s["r"]) / scale_px), int((s["x"] + s["r"]) / scale_px) + 1
        return (plain[r0:r1, c0:c1] > 0.5).mean() < 0.7

    def answer(self, now, w, h):
        """(title, detail) for the answer key: which shape is up now, or was up last, and where."""
        s = self.shape or self.last
        if s is None:
            return "No shape yet", "one needs an empty area; wait a few seconds"
        col = ("left", "middle", "right")[min(2, int(s["x"] * 3 / w))]
        row = ("top", "centre", "bottom")[min(2, int(s["y"] * 3 / h))]
        when = "showing now" if self.shape else "ended %.0f s ago" % (now - self.last_end)
        return KINDS[s["kind"]].upper(), "%s, %s %s, %s the dots, %.0f\" deep" % (
            when, row, col, "in front of" if s["px"] > 0 else "behind", s["arcsec"])

    def _place(self, plain, scale_px):
        """Pick a spot whose whole square of plain blocks fits the shape.
        plain: block grid (0..1); scale_px: screen px per block."""
        rows, cols = plain.shape
        total = np.zeros((rows + 1, cols + 1), np.int32)
        total[1:, 1:] = (plain > 0.7).cumsum(0).cumsum(1)
        for rad in SIZES:
            n = 2 * (int(math.ceil(rad / scale_px)) + 1) + 1      # blocks the shape needs, with a margin
            if n > rows or n > cols:
                continue
            filled = total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n]
            spots = np.argwhere(filled == n * n)
            if len(spots):
                r, c = spots[random.randrange(len(spots))]
                return ((int(c) + n / 2.0) * scale_px, (int(r) + n / 2.0) * scale_px, rad)
        return None

    def update(self, now, plain, scale_px, level):
        """Returns (shape uniform (x, y, radius, disparity px), kind index) or (None, 0)."""
        if self.shape is None:
            if now < self.next_at or plain is None:
                return None, 0
            spot = self._place(plain, scale_px)
            if spot is None:
                self.next_at = now + 1.0
                return None, 0
            lo, hi = CLEAR if self.shown % CLEAR_EVERY == 0 else level_values(level)[:2]   # first one is clear
            arcsec = math.exp(random.uniform(math.log(lo), math.log(hi)))
            px = arcsec / 60.0 / self.arcmin_per_px
            self.shape = {"x": spot[0], "y": spot[1], "r": spot[2], "px": px * random.choice((-1, 1)),
                          "kind": random.randrange(len(KINDS)), "t0": now,
                          "hold": random.uniform(*HOLD), "arcsec": arcsec}
            self.shown += 1
        if plain is not None and self._covered(plain, scale_px):
            self.reset(now)            # a new shape (and flash) comes soon, in an area that is empty now
            return None, 0
        s = self.shape
        t = now - s["t0"]
        total = 2 * FADE + s["hold"]
        if t >= total:
            self.reset(now)
            self.last, self.last_end = s, now
            return None, 0
        k = min(1.0, t / FADE, (total - t) / FADE)
        return (s["x"], s["y"], s["r"], s["px"] * k), s["kind"]
