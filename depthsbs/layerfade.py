"""Layer fade bookkeeping for the drawing process (setting layer_fade_s).

The fade itself runs on the graphics chip (renderer.step_layout), every drawn frame. The app
also needs the depth of single points while a fade runs (the mouse pointer sits at the depth of
what is under it), and reading that back from the graphics chip would stall drawing. FadeTrack
keeps the last few layout maps with their arrival times and works out the same two-stage easing
for one point when asked (a handful of multiplications)."""
import math

RATE = 4.7        # same as Renderer.FADE_RATE
KEEP = 3.0        # history kept, in fade lengths (what is older has landed)


def merge_snaps(a, b):
    """Boxes that land at once, from two layout maps in a row. None = everything."""
    if a is None or b is None:
        return None
    return list(a) + list(b)


class FadeTrack:
    def __init__(self):
        self.hist = []      # [(time, map, snaps)], oldest first; the oldest counts as landed

    def push(self, m, now, fade, snaps):
        if fade <= 0.0 or snaps is None or not self.hist or self.hist[-1][1].shape != m.shape:
            self.hist = [(now, m, None)]
            return
        self.hist.append((now, m, snaps))
        while len(self.hist) > 2 and (self.hist[1][0] < now - KEEP * fade or len(self.hist) > 40):
            self.hist.pop(0)

    def active(self, now, fade):
        return len(self.hist) > 1 and now - self.hist[-1][0] < KEEP * fade

    def at(self, row, col, now, fade):
        """Depth shown at map cell (row, col) at time now."""
        h = self.hist
        if not h:
            return 0.0
        if len(h) == 1 or fade <= 0.0:
            return float(h[-1][1][row, col])
        a = RATE / fade
        shown = mid = float(h[0][1][row, col])
        for i in range(1, len(h)):
            t, m, snaps = h[i]
            g = float(m[row, col])
            if snaps:
                for l, tp, r, b in snaps:
                    if l <= col < r and tp <= row < b:
                        shown = mid = g
                        break
            T = max(0.0, (h[i + 1][0] if i + 1 < len(h) else now) - t)
            e = math.exp(-a * T)
            shown = g + (shown - g) * e + a * T * (mid - g) * e
            mid = g + (mid - g) * e
        return shown
