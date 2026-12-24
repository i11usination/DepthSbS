"""Picture and word shifts (setting `hunt_extra`: "pictures", "words" or "auto"), on top of the quick shifts.

A third drift with the quick-shift timing (drift.HUNT_*) and FINE sizes, whatever block runs:
- "pictures": inside a photo or video, the parts at one depth (a band of the AI depth map: a person,
  a tree, the background) come forward or go back a little, then another band. The shader limits the
  change to the band (renderer drift_band3), so it follows the real shapes, never a strip.
- "words": a single word of a text part comes forward or goes back a little. Words are found in the
  screen picture (ink rows, then gaps between ink wider than a letter gap), so any program works.
"""
import random

import numpy as np

import math

from .drift import CLEAR, PageDrift

BAND = 0.07            # half width of a depth band (AI depth 0 far .. 1 near)
INK = 40               # grey levels from the background that count as ink
LINE_H = (4, 40)       # text line height, half-size px
WORD_GAP = 0.35        # a gap wider than this share of the line height splits words
WORD_PAD = 2           # full px around a word


def find_words(small, rect):
    """Word boxes (l, t, r, b, full screen px) inside rect, from the half-size RGB screen copy."""
    if small is None:
        return []
    H2, W2 = small.shape[:2]
    l, t, r, b = (int(rect[0]) // 2, int(rect[1]) // 2, -(-int(rect[2]) // 2), -(-int(rect[3]) // 2))
    l, t, r, b = max(0, l), max(0, t), min(W2, r), min(H2, b)
    if r - l < 4 or b - t < 4:
        return []
    g = small[t:b, l:r, :3].astype(np.int16).mean(axis=2)
    bg = np.median(g)
    ink = np.abs(g - bg) > INK
    rows = ink.any(axis=1)
    words = []
    y = 0
    while y < len(rows):
        if not rows[y]:
            y += 1
            continue
        y0 = y
        while y < len(rows) and rows[y]:
            y += 1
        h = y - y0
        if not (LINE_H[0] <= h <= LINE_H[1]) or y0 == 0 or y == len(rows):
            continue                  # (a line cut by the box edge is not a whole line)
        cols = ink[y0:y].any(axis=0)
        gap = max(2, int(round(WORD_GAP * h)))
        x, n = 0, len(cols)
        while x < n:
            if not cols[x]:
                x += 1
                continue
            x0, last = x, x
            while x < n and (cols[x] or x - last <= gap):
                if cols[x]:
                    last = x
                x += 1
            if last - x0 + 1 >= 3 and x0 > 0 and last < n - 1:     # cut by the box edge: not a whole word
                words.append(((l + x0) * 2 - WORD_PAD, (t + y0) * 2 - WORD_PAD,
                              (l + last + 1) * 2 + WORD_PAD, (t + y) * 2 + WORD_PAD))
    return words



def _pic_size(rng):
    lo, hi = PIC_SIZES
    return math.exp(rng.uniform(math.log(lo), math.log(hi))) * rng.choice((-1.0, 1.0))



SPACE_SHARE = 0.24     # full size: a gap of this share of the line height or more is a word space
                       # ( on real text, 22-23 px lines: letters 1-3 px apart,
                       # words 7-9 px apart, almost nothing between)
GROUP = (1, 4)         # words per word shift, drawn at random each time


_MEANS = np.arange(766) / 3.0       # the mean of r, g, b for each possible sum


def _ink(img):
    """Where the picture is clearly darker or lighter than its usual brightness: |mean of r, g, b -
    the median of those means| > INK. The sums are whole numbers, so the test is done once per
    possible sum and looked up (a third of the time; the same answers)."""
    s = img[:, :, 0].astype(np.uint16)
    s += img[:, :, 1]
    s += img[:, :, 2]
    f = s.flatten()
    n = f.size
    f.partition(((n - 1) // 2, n // 2))
    lo, hi = _MEANS[f[(n - 1) // 2]], _MEANS[f[n // 2]]
    med = lo if n % 2 else np.mean([lo, hi])            # (as np.median does it)
    return (np.abs(_MEANS - med) > INK)[s]


def find_lines(img, rect):
    """Lines of word boxes (full screen px) in a full-size RGB copy of rect; each line is a list
    of (l, t, r, b), left to right. Lines and words cut by the copy's edge are left out."""
    if img is None or img.shape[0] < 8 or img.shape[1] < 8:
        return []
    ink = _ink(img)
    rows = ink.any(axis=1)
    out = []
    y, n_rows = 0, len(rows)
    while y < n_rows:
        if not rows[y]:
            y += 1
            continue
        y0 = y
        while y < n_rows and rows[y]:
            y += 1
        h = y - y0
        if not (2 * LINE_H[0] <= h <= 2 * LINE_H[1]) or y0 == 0 or y == n_rows:
            continue
        xs = np.nonzero(ink[y0:y].any(axis=0))[0]
        if len(xs) < 3:
            continue
        space = max(3, int(round(SPACE_SHARE * h)))
        cut = np.nonzero(np.diff(xs) - 1 >= space)[0]
        starts = np.concatenate(([xs[0]], xs[cut + 1]))
        ends = np.concatenate((xs[cut], [xs[-1]]))
        words = []
        for a, c in zip(starts, ends):
            if c - a + 1 >= 3 and a > 0 and c < img.shape[1] - 1:
                words.append((rect[0] + int(a) - WORD_PAD, rect[1] + y0 - WORD_PAD,
                              rect[0] + int(c) + 1 + WORD_PAD, rect[1] + y + WORD_PAD))
        if words:
            out.append(words)
    return out


def pick_group(lines, rng, ok=lambda box: True):
    """A run of 1-4 neighbouring words on one line (count drawn at random), as one box."""
    cands = [ln for ln in lines if ln]
    rng.shuffle(cands)
    for ln in cands:
        k = min(len(ln), rng.randint(*GROUP))
        i = rng.randrange(len(ln) - k + 1)
        ws = ln[i:i + k]
        box = (min(w[0] for w in ws), min(w[1] for w in ws), max(w[2] for w in ws), max(w[3] for w in ws))
        if ok(box):
            return box
    return None


class WordDrift(PageDrift):
    """Shift on words: picks a text part as the page drift does, then 1 to 4 neighbouring words in it."""

    def __init__(self, arcmin_per_px, screen_wh, get_small, rng=None):
        super().__init__(arcmin_per_px, screen_wh, rng=rng, hunt=True)
        self.get_small = get_small
        self.band = None
        self.get_full = None    # rect -> full-size RGB copy, or None while it is being fetched
        self.waiting = None     # the part whose full-size copy is on its way
        self.clear = False      # word_clear: every word at the clear size (drift.CLEAR), not the small FINE ones
        self.pic_big = False    # picture_bigger (spread shifts on a photo/video): PIC_SIZES

    def _size(self, block):
        if self.band is not None:       # a photo/video patch (spread): word_shift_scale is for words
            if self.pic_big and block in CLEAR:
                return _pic_size(self.rng)
            return super()._size(block) / max(1e-6, self.scale)
        if self.clear and block in CLEAR:
            # (a word is a tiny area, so the small FINE sizes can sit below what can be seen
            # there. Photo/video patches keep their own sizes.)
            lo, hi = CLEAR[block]
            arcsec = math.exp(self.rng.uniform(math.log(lo), math.log(hi)))
            return arcsec * self.rng.choice((-1.0, 1.0)) * self.scale
        return super()._size(block)

    def _pick(self, block, parts, focus):
        if self.get_full is not None and self.get_full(None) is not False:
            part = self.waiting if self.waiting in parts else super()._pick(block, parts, focus)
            if part is None:
                return None
            img = self.get_full(part)
            if img is None:
                self.waiting = part             # comes back in a frame or two
                return None
            self.waiting = None
            return pick_group(find_lines(img, part), self.rng)
        part = super()._pick(block, parts, focus)
        if part is None:
            return None
        words = find_words(self.get_small(), part)
        return words[self.rng.randrange(len(words))] if words else None

    def update(self, now, block, parts, focus):
        out = super().update(now, block, parts, focus)
        if self.cur is None and self.waiting is not None:
            self.next_at = min(self.next_at, now + 0.03)     # the copy arrives within a few frames
        return out


class PictureDrift(PageDrift):
    """Shift on one depth band of a photo/video. parts = [the media box]; get_ai() gives
    (ai map, ai_rect normalized, media mask or None); the band is in self.band while it runs."""

    def __init__(self, arcmin_per_px, screen_wh, get_ai, rng=None):
        super().__init__(arcmin_per_px, screen_wh, rng=rng, hunt=True)
        self.get_ai = get_ai
        self.band = None
        self.pic_big = False    # picture_bigger: PIC_SIZES instead of FINE

    def _size(self, block):
        if self.pic_big and block in CLEAR:
            return _pic_size(self.rng)
        return super()._size(block)

    def _pick(self, block, parts, focus):
        if not parts:
            return None
        ai, ai_rect, mask = self.get_ai()
        if ai is None:
            return None
        l, t, r, b = parts[0]
        x0, y0, x1, y1 = ai_rect
        h, w = ai.shape[:2]
        vals = []
        for _ in range(40):          # depth values at random points of the picture
            x, y = self.rng.uniform(l, r), self.rng.uniform(t, b)
            u, v = (x / self.W - x0) / max(1e-6, x1 - x0), (y / self.H - y0) / max(1e-6, y1 - y0)
            if 0.0 <= u < 1.0 and 0.0 <= v < 1.0:
                if mask is not None:
                    my = min(mask.shape[0] - 1, int(y / self.H * mask.shape[0]))
                    mx = min(mask.shape[1] - 1, int(x / self.W * mask.shape[1]))
                    if mask[my, mx] <= 0.5:
                        continue
                vals.append(float(ai[min(h - 1, int(v * h)), min(w - 1, int(u * w))]))
        if not vals:
            return None
        c = vals[self.rng.randrange(len(vals))]
        self.band = (max(0.0, c - BAND), min(1.0, c + BAND))
        return parts[0]


_box = [None, None, None]     # media_box: the mask last looked at (kept, so no other can pass for it), view, box


def media_box(mask, screen_wh, min_share=0.01):
    """The box (full px) around the photo/video area of the media mask, or None. Worked out once per
    mask: while a video covers the page, every waiting shift asks for it each frame, up to 7 times,
    2-2.6 ms each (tools/test_media_box.py checks the answers). A new mask is always a new array,
    never an old one changed."""
    if mask is None:
        return None
    whole = mask.base if isinstance(mask.base, np.ndarray) else mask
    view = (mask.shape, mask.ctypes.data, tuple(screen_wh), min_share)
    if whole is not _box[0] or view != _box[1]:
        _box[:] = whole, view, _media_box(mask, screen_wh, min_share)
    return _box[2]


def _media_box(mask, screen_wh, min_share):
    m = mask > 0.5
    if np.count_nonzero(m) / m.size < min_share:
        return None
    ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    W, H = screen_wh
    sy, sx = H / mask.shape[0], W / mask.shape[1]
    return (xs[0] * sx, ys[0] * sy, (xs[-1] + 1) * sx, (ys[-1] + 1) * sy)

PIC_SIZES = (25.0, 80.0)   # picture_bigger: photo/video shifts, arcsec (FINE is 8-40, words clear 60-120)
SPREAD_SEP = 300       # spread shifts: px between the centres of two that run at once
SPREAD_MAX = 8         # shader slots (renderer spread_rect[8])


class SpreadWordDrift(WordDrift):
    """shift_spread: words anywhere in view, not near the mouse.
    The part is drawn by its area (so the page, not toolbar buttons), away from the other spread
    shifts running; then one word in it. Same sizes and timing as the word shifts."""

    def __init__(self, arcmin_per_px, screen_wh, get_small, others, get_ai=None, rng=None):
        super().__init__(arcmin_per_px, screen_wh, get_small, rng=rng)
        self.others = others            # () -> rects of the other spread shifts running now
        self.blocked = []               # rects other changes hold this frame (main sets it): a picture
                                        # patch must not overlap them, or it gives way the next frame
        self.get_ai = get_ai            # () -> (AI map, its rect normalized, media mask) as PictureDrift

    def _pick_picture(self, box, busy):
        """A patch of the photo/video (about a quarter of it each way, 160 px or more) around a
        random point, and the depth band at that point: one object or area there moves."""
        ai, ai_rect, mask = self.get_ai()
        if ai is None:
            return None
        l, t, r, b = box
        x0, y0, x1, y1 = ai_rect
        h, w = ai.shape[:2]
        for _ in range(20):
            x, y = self.rng.uniform(l, r), self.rng.uniform(t, b)
            if not all(abs(x - cx) + abs(y - cy) > SPREAD_SEP for cx, cy in busy):
                continue
            if mask is not None:
                my = min(mask.shape[0] - 1, int(y / self.H * mask.shape[0]))
                mx = min(mask.shape[1] - 1, int(x / self.W * mask.shape[1]))
                if mask[my, mx] <= 0.5:
                    continue
            u, v = (x / self.W - x0) / max(1e-6, x1 - x0), (y / self.H - y0) / max(1e-6, y1 - y0)
            if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
                continue
            c = float(ai[min(h - 1, int(v * h)), min(w - 1, int(u * w))])
            hw, hh = max(80.0, (r - l) / 8), max(80.0, (b - t) / 8)
            got = (max(l, x - hw), max(t, y - hh), min(r, x + hw), min(b, y + hh))
            gx, gy = (got[0] + got[2]) / 2, (got[1] + got[3]) / 2    # (cut at the photo's edge: its own middle)
            if not all(abs(gx - cx) + abs(gy - cy) > SPREAD_SEP for cx, cy in busy):
                continue
            if any(not (got[2] <= m[0] or got[0] >= m[2] or got[3] <= m[1] or got[1] >= m[3])
                   for m in self.blocked):
                continue
            self.band = (max(0.0, c - BAND), min(1.0, c + BAND))
            return got
        return None

    def _pick(self, block, parts, focus):
        self.band = None
        busy = [((m[0] + m[2]) / 2, (m[1] + m[3]) / 2) for m in self.others()]
        box = media_box(self.get_ai()[2], (self.W, self.H)) if self.get_ai is not None else None
        if box is not None:             # a photo/video on screen: its share of the screen, at least 30%
            share = (box[2] - box[0]) * (box[3] - box[1]) / float(self.W * self.H)
            if self.rng.random() < max(0.3, share):
                got = self._pick_picture(box, busy)
                if got is not None:
                    return got
                self.band = None
        parts = self._usable(parts)
        if block == "heavy":            # (as the page drift: the point you're on is left alone)
            fx, fy = focus
            p = 24
            parts = [q for q in parts if not (q[0] - p <= fx <= q[2] + p and q[1] - p <= fy <= q[3] + p)]
        far = lambda x: all(abs((x[0] + x[2]) / 2 - cx) + abs((x[1] + x[3]) / 2 - cy) > SPREAD_SEP for cx, cy in busy)
        if self.get_full is not None and self.get_full(None) is not False:
            if self.waiting in parts:
                q = self.waiting
            elif parts:
                q = self.rng.choices(parts, weights=[(p_[2] - p_[0]) * (p_[3] - p_[1]) for p_ in parts])[0]
            else:
                return None
            img = self.get_full(q)
            if img is None:
                self.waiting = q
                return None
            self.waiting = None
            return pick_group(find_lines(img, q), self.rng, far)
        for _ in range(4):              # a few tries: a part may hold no whole word
            if not parts:
                return None
            w = [(q[2] - q[0]) * (q[3] - q[1]) for q in parts]
            q = self.rng.choices(parts, weights=w)[0]
            words = [x for x in find_words(self.get_small(), q)
                     if all(abs((x[0] + x[2]) / 2 - cx) + abs((x[1] + x[3]) / 2 - cy) > SPREAD_SEP
                            for cx, cy in busy)]
            if words:
                return words[self.rng.randrange(len(words))]
            parts = [p_ for p_ in parts if p_ != q]
        return None

    def update(self, now, block, parts, focus):
        if self.next_at is None:        # spread out the first starts, so they don't all pulse together
            self.next_at = now + self.rng.uniform(0.0, 2.5)
        if not parts and self.cur is None and self.get_ai is not None:
            box = media_box(self.get_ai()[2], (self.W, self.H))
            if box is not None and not any(     # a full-screen video has no page parts: the video
                    not (box[2] <= m[0] or box[0] >= m[2] or box[3] <= m[1] or box[1] >= m[3])
                    for m in self.blocked):       # itself, unless another change holds it now
                parts = [box]
        return super().update(now, block, parts, focus)
