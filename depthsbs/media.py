"""Finds the photos and videos on the screen (they get AI depth; text and interface don't).

Many colours alone is not enough: the soft edges of letters have many shades too, and earlier versions
made 20-40% of a page of text count as a photo, in 32 px blocks whose borders ran
through letters. What sets a page apart is its background: exactly one colour, pixel for pixel,
between and around the letters. In a photo or video neighbouring pixels are seldom exactly equal.

1. Blocks that have many different colours and no page background are photo-like.
2. Around each group of them the area is cut along rows and columns of plain background. What is
   left are exact rectangles: photos, and lines of text (dropped). The depth step then lies on the
   picture's own border, not in the text next to it.
3. Dark or soft film scenes have few colours. They are found by movement: an area that has kept
   changing for ~2 s without being text is a video, as large as the part that changes."""
import numpy as np

B = 8             # block size on the quarter-size picture (= 32 screen px)
COLOURS = 14      # different colours among a block's 64 samples: can be a photo
SAME = 18         # of the 64 samples exactly one colour: the block has a page background
PLAIN = 0.96      # a row or column is background if this share of it equals its neighbour pixel
FLAT = 0.5        # a photo has fewer pixels than this that exactly equal their neighbour
SMALL = 28        # half-size px: smaller pictures (icons, emoji) are left flat
KEEP_S = 5.0      # an area stays this long when a plain scene hides (part of) it
TEXT_RANGE = 60   # brightness range (0-255) in a block with a page background: letters, not a dark scene
LIVE = 0.6        # share of recent looks (~3.5 a second, 85% memory) in which a block changed: playing
LIVE_BLOCKS = 20  # smallest playing area (in 32 px blocks)
DETAIL = 24       # media_guard: brightness range (0-255) a block needs to count as visible picture detail


def dilate(m, it=1):
    for _ in range(it):
        p = np.pad(m, 1)
        m = (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] |
             p[1:-1, 2:] | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])
    return m


_COMPONENTS = {}


def components(m):
    """Connected areas (4 neighbours) of a small bool grid: list of boxes (r0, c0, r1, c1).
    The answers for the last few grids are kept (a page's grid is mostly the same look after look,
    and walking it block by block in Python took ~3 ms)."""
    key = (m.dtype.str, m.shape, m.tobytes())
    got = _COMPONENTS.get(key)
    if got is None:
        if len(_COMPONENTS) >= 8:
            _COMPONENTS.clear()
        got = _COMPONENTS[key] = tuple(_components(m))
    return list(got)


def _components(m):
    if m.mean() > 0.5:            # mostly one big video: one box (walking every block took ~10 ms)
        r, c = np.nonzero(m.any(axis=1))[0], np.nonzero(m.any(axis=0))[0]
        return [(int(r[0]), int(c[0]), int(r[-1]) + 1, int(c[-1]) + 1)]
    left = set(zip(*(v.tolist() for v in np.nonzero(m))))
    out = []
    while left:
        stack = [left.pop()]
        r0, c0 = r1, c1 = stack[0]
        while stack:
            r, c = stack.pop()
            r0, r1, c0, c1 = min(r0, r), max(r1, r), min(c0, c), max(c1, c)
            for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if q in left:
                    left.remove(q)
                    stack.append(q)
        out.append((r0, c0, r1 + 1, c1 + 1))
    return out


def merge(boxes):
    """Join boxes that overlap until none do."""
    boxes = list(boxes)
    again = True
    while again:
        again = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    del boxes[j]
                    again = True
                    break
            if again:
                break
    return boxes


def runs(keep, least):
    """Stretches of True in a 1-D bool array, at least `least` long: [(start, end)]."""
    d = np.diff(np.concatenate(([0], keep.astype(np.int8), [0])))
    return [(int(a), int(b)) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if b - a >= least]


class MediaFinder:
    def __init__(self, fast=False):
        self.kept = []            # [(rect, last time seen)]
        self.rects = []           # (l, t, r, b) found last time, half-size px
        self.picture = None       # bool block grid (32 screen px): picture content (media_guard)
        self.prev = None          # last quarter-size picture (colour codes)
        self.act = self.act_px = None   # how often each block / pixel changed lately, 0..1
        # fast (setting fast_finder): the same result in about half the time: fewer
        # copies and wide number types, and the exact-colour counts only where pictures are,
        # not over the whole screen. tools/test_media.py checks both give identical areas.
        self.fast = fast
        self.ox = self.oy = 0     # where self.h / self.v start (fast: only the pictures' region)
        # still screen: a look at exactly the same picture as the look before reuses
        # what depends on the picture alone; what moves with time (act, kept) is still advanced
        self._blocks_last = None  # (photo, text) of the last _blocks_fast, belongs to self.prev
        self._unchanged = False   # this look's quarter-size picture is exactly the last look's
        self._seen = None         # (boxes, region, private copy of the picture there, pieces cut)

    def blocks(self, small):
        if self.fast:
            return self._blocks_fast(small)
        return self._blocks(small)

    def _blocks_fast(self, small):
        """Same as _blocks, but every per-block step works on each block's 64 samples side by side
        (block order). act_px is kept in block order too (_playing turns its region back)."""
        H, W, _ = small.shape
        rows, cols = -(-H // B), -(-W // B)
        c4 = np.zeros((rows * B, cols * B, 4), np.uint8)
        for i in range(3):                                    # colour by colour: quicker than 3-byte pixels
            c4[:H, :W, i] = small[..., i]
        if rows * B != H:
            c4[H:, :W, :3] = small[H - 1:H]                   # edge padding, as np.pad(mode="edge")
        if cols * B != W:
            c4[:, W:] = c4[:, W - 1:W]
        code = c4.view(np.uint32)[..., 0]                     # little-endian: r | g << 8 | b << 16
        tr = code.reshape(rows, B, cols, B).transpose(0, 2, 1, 3).reshape(rows, cols, B * B)
        first = self.prev is None or self.prev.shape != tr.shape
        ch = None if first else tr != self.prev
        self._unchanged = ch is not None and self._blocks_last is not None and not ch.any()
        if self._unchanged:
            # every sample equals the last look's: the same blocks are photo-like and text-like,
            # self.paper and self.span stay as they are; only the "how often changed" memory moves on
            res = self._blocks_last
        else:
            s = np.sort(tr, axis=2)
            page = (s[..., SAME - 1:] == s[..., :-(SAME - 1)]).any(axis=2)
            n = 1 + np.count_nonzero(s[..., 1:] != s[..., :-1], axis=2)
            g = tr & 255                                      # (r + 2 g + b) >> 2, in two work arrays
            u = tr >> 7
            u &= 510
            g += u
            np.right_shift(tr, 16, out=u)
            g += u
            g >>= 2
            g = g.astype(np.uint8)
            gmax = g.max(axis=2).astype(np.int32)
            span = gmax - g.min(axis=2)
            self.paper = (n == 1) & (gmax > 24)
            self.span = span
            res = self._blocks_last = ((n >= COLOURS) & ~page, page & (n >= 2) & (span >= TEXT_RANGE))
        if first:
            self.act, self.act_px = np.zeros((rows, cols), np.float32), np.zeros(tr.shape, np.float32)
        else:
            cb = ch.view(np.uint8).sum(axis=2, dtype=np.uint8)    # changed samples per block (0..64)
            # act_px += 0.15 * (ch - act_px), only in the blocks where that can alter a number: where
            # something changed, or a value is above the 3 smallest float steps. A step without change
            # leaves 0 and those 3 values exactly as they are (0.15 * 3 steps rounds to nothing), and
            # every faded value ends there after ~10 minutes: a still page costs nothing here, and
            # the slow arithmetic on such tiny numbers is avoided.
            need = (cb > 0) | (self.act_px.view(np.uint32).max(axis=2) > 3)
            n_need = int(np.count_nonzero(need))
            if n_need * 4 > need.size * 3:                        # most of the screen: all at once
                self.act_px += 0.15 * (ch - self.act_px)
            elif n_need:
                a = self.act_px[need]
                a += 0.15 * (ch[need] - a)
                self.act_px[need] = a
            self.act += 0.15 * ((cb > 0.1 * B * B) - self.act)
        self.prev = tr
        return res

    def _blocks(self, small):
        """small: quarter-size RGB. Returns two block grids: photo-like, text-like."""
        H, W, _ = small.shape
        self._blocks_last, self._unchanged = None, False
        rows, cols = -(-H // B), -(-W // B)
        img = np.pad(small, ((0, rows * B - H), (0, cols * B - W), (0, 0)), mode="edge").astype(np.int32)
        code = (img[..., 0] << 16) | (img[..., 1] << 8) | img[..., 2]
        s = np.sort(code.reshape(rows, B, cols, B).transpose(0, 2, 1, 3).reshape(rows, cols, B * B), axis=2)
        page = (s[..., SAME - 1:] == s[..., :-(SAME - 1)]).any(axis=2)
        n = 1 + (np.diff(s, axis=2) != 0).sum(axis=2)
        g = (img[..., 0] + 2 * img[..., 1] + img[..., 2]) >> 2
        g = g.reshape(rows, B, cols, B)
        span = g.max(axis=(1, 3)) - g.min(axis=(1, 3))
        if self.prev is None or self.prev.shape != code.shape:
            self.act, self.act_px = np.zeros((rows, cols), np.float32), np.zeros(code.shape, np.float32)
        else:
            ch = code != self.prev
            self.act_px += 0.15 * (ch - self.act_px)
            self.act += 0.15 * ((ch.reshape(rows, B, cols, B).mean(axis=(1, 3)) > 0.1) - self.act)
        self.prev = code
        self.paper = (n == 1) & (g.max(axis=(1, 3)) > 24)        # one exact colour, not black: an empty bit of page
        self.span = span
        return (n >= COLOURS) & ~page, page & (n >= 2) & (span >= TEXT_RANGE)

    def _playing(self, text, size):
        """Areas that keep changing and aren't text, as rectangles (half-size px)."""
        H, W = size
        live = (self.act >= LIVE) & ~text
        out = []
        if live.sum() < LIVE_BLOCKS:
            return out
        for r0, c0, r1, c1 in merge(components(dilate(live))):
            if live[r0:r1, c0:c1].sum() < LIVE_BLOCKS or text[r0:r1, c0:c1].mean() > 0.2 \
                    or self.paper[r0:r1, c0:c1].mean() > 0.1:     # a page being scrolled
                continue
            if self.fast:
                a = self.act_px[r0:r1, c0:c1].reshape(r1 - r0, c1 - c0, B, B).transpose(0, 2, 1, 3) \
                    .reshape((r1 - r0) * B, (c1 - c0) * B) > 0.1
            else:
                a = self.act_px[r0 * B:r1 * B, c0 * B:c1 * B] > 0.1
            xs, ys = np.nonzero(a.mean(axis=0) > 0.12)[0], np.nonzero(a.mean(axis=1) > 0.12)[0]
            if len(xs) and len(ys):
                out.append((int(c0 * B + xs[0]) * 2, int(r0 * B + ys[0]) * 2,
                            min(W, int(c0 * B + xs[-1] + 1) * 2), min(H, int(r0 * B + ys[-1] + 1) * 2)))
        return out

    def _cut(self, box, depth=0):
        """Split box (l, t, r, b) along plain rows and columns; returns the pieces that are photos."""
        l, t, r, b = box
        if r - l < SMALL or b - t < SMALL:
            return []
        n_rows, n_cols = b - t, r - l
        L, R, T, Bo = l - self.ox, r - self.ox, t - self.oy, b - self.oy     # into the count maps
        if self.fast:
            col_eq = count_true(self.eq_c[T:Bo, L:R], 0)
            row_eq = count_true(self.eq_r[T:Bo, L:R], 1)
        else:
            col_eq = self.v[Bo, L:R] - self.v[T, L:R]
            row_eq = self.h[T:Bo, R] - self.h[T:Bo, L]
        col_plain = col_eq >= PLAIN * n_rows       # equal to the pixel below
        xs = runs(~col_plain, SMALL)
        row_plain = row_eq >= PLAIN * n_cols       # equal to the pixel beside
        ys = runs(~row_plain, SMALL)
        if not xs or not ys:
            return []
        if depth < 6 and not (xs == [(0, n_cols)] and ys == [(0, n_rows)]):
            out = []
            if ys != [(0, n_rows)]:
                for y0, y1 in ys:
                    out += self._cut((l, t + y0, r, t + y1), depth + 1)
            else:
                for x0, x1 in xs:
                    out += self._cut((l + x0, t, l + x1, b), depth + 1)
            return out
        flat = float(row_eq.sum(dtype=np.int64)) / (n_rows * n_cols)
        return [(l, t, r, b)] if flat < FLAT else []

    def _counts_fast(self, half, boxes):
        """Which pixels equal the one beside / below them, only over the region the boxes cover (plus
        the row and column past it that _cut compares with). _cut counts these directly; the same
        numbers as the running sums of the old way."""
        H, W = half.shape[:2]
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        xe, ye = min(W, x1 + 1), min(H, y1 + 1)
        c = np.zeros((ye - y0, xe - x0, 4), np.uint8)
        reg = half[y0:ye, x0:xe]
        if reg.shape[2] == 3:
            for i in range(3):                                # colour by colour: quicker than 3-byte pixels
                c[..., i] = reg[..., i]
        else:
            c[..., :3] = reg
        c = c.view(np.uint32)[..., 0]
        self.ox, self.oy = x0, y0
        self.eq_r = c[:, 1:] == c[:, :-1]
        self.eq_c = c[1:] == c[:-1]
        return x0, y0, xe, ye

    def find(self, half, now):
        """half: half-size RGB screen copy. Returns a bool map of the same size: photo/video."""
        H, W = half.shape[:2]
        k = 2 * B                                                # half-size px per block
        photo, text = self.blocks(half[::2, ::2])
        near = dilate(photo)
        lone = photo & ~dilate(photo & (dilate_count(photo) >= 3))
        # media_guard (layout): the 32 px blocks that show picture content - photo-like, or video
        # that keeps changing (dark film scenes have few colours). Lone blocks (icons) left out,
        # and smooth blocks (span < DETAIL): a soft glow or blur (YouTube's ambient light around
        # the player) shows no shift, and counting it joined the video to the thumbnails beside it.
        self.picture = ((photo & ~lone) | ((self.act >= LIVE) & ~text)) & (self.span >= DETAIL)
        boxes = components(dilate(photo & ~lone)) if (near & ~lone).any() else []
        self.rects = []
        if boxes:
            merged = [(c0 * k, r0 * k, min(W, c1 * k), min(H, r1 * k)) for r0, c0, r1, c1 in merge(boxes)]
            if self.fast:
                # still screen: the same boxes on exactly the same pixels (checked against a private
                # copy) are cut into the same pieces; the copy is only kept while the screen is still
                seen, self._seen = self._seen, None
                if self._unchanged and seen is not None and seen[0] == (H, W, merged):
                    x0, y0, xe, ye = seen[1]
                    if same_pixels(half[y0:ye, x0:xe], seen[2]):
                        self._seen = seen
                        self.rects = list(seen[3])
                        merged = []
                if merged:
                    reg = self._counts_fast(half, merged)
                    for box in merged:
                        self.rects += self._cut(box)
                    if self._unchanged:
                        self._seen = ((H, W, merged), reg, half[reg[1]:reg[3], reg[0]:reg[2]].copy(), tuple(self.rects))
                    merged = []
            else:
                self.ox = self.oy = 0
                c = np.zeros((H, W, 4), np.uint8)
                c[..., :3] = half
                c = c.view(np.uint32)[..., 0]                        # one number per colour
                self.h = np.zeros((H, W + 1), np.int16)              # running count along each row
                np.cumsum(c[:, 1:] == c[:, :-1], axis=1, dtype=np.int16, out=self.h[:, 1:W])
                self.h[:, W] = self.h[:, W - 1]
                self.v = np.zeros((H + 1, W), np.int16)              # running count down each column
                np.cumsum(c[1:] == c[:-1], axis=0, dtype=np.int16, out=self.v[1:H])
                self.v[H] = self.v[H - 1]
            for box in merged:
                self.rects += self._cut(box)
        for v in self._playing(text, (H, W)):
            if any(overlap(v, p) >= 0.9 * area(v) for p in self.rects):
                continue                                         # inside a picture already found
            self.rects = [p for p in self.rects if overlap(v, p) < 0.7 * area(p)] + [v]
        self._keep(text, now, k)
        out = np.zeros((H, W), bool)
        for l, t, r, b in self.rects:
            out[t:b, l:r] = True
        return out

    def _keep(self, text, now, k):
        """A dark or plain scene can hide a video or part of it: an area found before stays as it
        was while the new finds lie inside it (for KEEP_S if there are none and something changed),
        unless text has appeared in it."""
        new = [(r, now) for r in self.rects]
        for o, at in self.kept:
            p = text[o[1] // k:-(-o[3] // k), o[0] // k:-(-o[2] // k)]
            if p.size and p.mean() > 0.12:
                continue
            hit = [n for n, _ in new if overlap(n, o) > 0]
            if not all(overlap(n, o) >= 0.95 * area(n) for n in hit):
                continue                                         # something larger or beside it: the new one counts
            found = sum(area(n) for n in hit)
            if found >= 0.97 * area(o):
                continue
            still = self.act[o[1] // k:-(-o[3] // k), o[0] // k:-(-o[2] // k)].mean() < 0.02    # paused
            if found >= 0.1 * area(o) or still:
                at = now
            if now - at < KEEP_S:
                new = [(n, s) for n, s in new if n not in hit] + [(o, at)]
        self.kept = new
        self.rects = [r for r, _ in new]


def count_true(m, axis):
    """np.count_nonzero(m, axis=axis) of a 2-D bool array: the same counts, added up as bytes in
    runs of at most 255 rows / columns (cannot overflow), several times quicker."""
    if m.dtype != np.bool_ or m.ndim != 2:
        return np.count_nonzero(m, axis=axis)
    v = m.view(np.uint8)
    n = v.shape[axis]
    if n <= 255:
        return v.sum(axis=axis, dtype=np.uint8)
    out = np.zeros(v.shape[1 - axis], np.intp)
    for a in range(0, n, 255):
        out += (v[a:a + 255] if axis == 0 else v[:, a:a + 255]).sum(axis=axis, dtype=np.uint8)
    return out


def same_pixels(a, b):
    """Exactly equal, every byte."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.flags.c_contiguous and b.flags.c_contiguous and a.nbytes and a.nbytes % 8 == 0:
        return bool((a.reshape(-1).view(np.uint8).view(np.uint64) == b.reshape(-1).view(np.uint8).view(np.uint64)).all())
    return bool(np.array_equal(a, b))


def area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def overlap(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def dilate_count(m):
    """How many of the 3x3 blocks around each block (itself included) are True."""
    p = np.pad(m.astype(np.int8), 1)
    return sum(p[1 + y:p.shape[0] - 1 + y, 1 + x:p.shape[1] - 1 + x] for y in (-1, 0, 1) for x in (-1, 0, 1))
