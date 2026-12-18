"""Page reader: depth parts for windows that report nothing inside a big area (PDF
readers like SumatraPDF, Chrome's PDF view, e-books, remote desktops). The element scanner gives
web pages their layers; here the same kind of parts are read from the half-size screen picture:

  tinted boxes       an area whose background differs a little from the page    level 1
  paragraphs         ink lines close together                                   level 1 (+1 in a box)
  headings           lines clearly taller or heavier than body text             level 2 (+1 in a box)
  pictures           ink that isn't text lines (figures, photos, drawings)      level 2

How: page colour = median of the area; ink = pixels far from it. Boxes come from a coarse grid of
cells whose median non-ink colour is slightly off the page colour. The rest is split by blank rows
and columns (an XY cut): row gaps wider than a normal line gap end a paragraph, column gaps wider
than ~2 text heights split columns, figures from text. A leaf whose ink rows look like text lines
is text, otherwise a picture. Mostly-picture areas (a photo, a video frame) give nothing: there the
AI does the depth. Pure numpy; ~5-20 ms for a full page at half size."""
import numpy as np

INK = 45            # a pixel this far from the page colour (max over R, G, B) is ink
TINT = (5, 45)      # a cell whose median non-ink pixel is this far off the page colour is a box
CELL = 6            # box grid cell, half px
LINE_H = (3, 40)    # text line heights, half px
MIN_TEXT = 3        # fewer text parts than this: not a page, give nothing
MAX_PICTURE = 0.6   # pictures covering more of the area than this: not a page (photo, video)
PAD = 4             # half px of blank margin around each part: past the faint letter edges too
                    # (InkGuide counts brightness steps of 8% within 2 px of a cut; INK is darker)
SIDE = 40           # parts narrower than this against a side edge are the viewer's controls


def _runs(b):
    """(start, end) of the True runs of a 1-d bool array."""
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _line_stats(ink):
    """Typical text height and gap between lines, from 100 px wide strips (columns can differ)."""
    hs, gaps = [], []
    w = ink.shape[1]
    for x in range(0, max(1, w - 20), 50):
        rr = _runs(ink[:, x:x + 100].any(1))
        rr = [r for r in rr if LINE_H[0] <= r[1] - r[0] <= LINE_H[1]]
        hs += [r[1] - r[0] for r in rr]
        gaps += [b[0] - a[1] for a, b in zip(rr, rr[1:]) if 0 < b[0] - a[1] < 3 * LINE_H[1]]
    lh = float(np.median(hs)) if hs else 10.0
    lg = float(np.percentile(gaps, 30)) if gaps else lh * 0.5
    return lh, lg


def _long_runs(a, longest):
    """Bool mask of the True runs along each row of a that are at least `longest` long."""
    h, w = a.shape
    flat = np.pad(a, ((0, 0), (1, 1))).ravel().astype(np.int8)    # zero column ends every run
    d = np.diff(flat)
    st, en = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    keep = (en - st) >= longest
    mark = np.zeros(flat.size + 1, np.int32)
    np.add.at(mark, st[keep], 1)
    np.add.at(mark, en[keep], -1)
    return (np.cumsum(mark)[:-1] > 0).reshape(h, w + 2)[:, 1:-1]


def _no_rules(ink, lh):
    """Ink without thin straight lines (a box's side bar, a heading's underline, borders): they
    would join or swallow the text next to them. Long and at most 4 half px thick."""
    long_v = max(3 * lh, 24)
    long_h = max(12 * lh, 80)
    keep = ink.copy()
    for longest, axis in ((long_v, 0), (long_h, 1)):
        a = ink if axis == 0 else ink.T          # runs go down the first axis of a
        line = _long_runs(a.T, longest).T        # (_long_runs works along rows: memory order)
        # thin: across the run, at most 4 of the 9 neighbours are long runs too (else a solid area)
        c = np.cumsum(np.pad(line, ((0, 0), (5, 4))).astype(np.int16), axis=1)
        across = c[:, 9:] - c[:, :-9]
        thin = line & (across <= 4)
        if axis == 0:
            keep &= ~thin
        else:
            keep &= ~thin.T
    return keep


def _split_heading(ink, rect, lh):
    """A text leaf whose first or last line is clearly taller than the rest: split it off (a heading
    right above or below its paragraph, with an ordinary line gap)."""
    x0, y0, x1, y1 = rect
    rr = [r for r in _runs(ink[y0:y1, x0:x1].any(1)) if r[1] - r[0] >= LINE_H[0]]
    if len(rr) < 2:
        return [rect]
    hs = [r[1] - r[0] for r in rr]
    if hs[0] >= 1.25 * float(np.median(hs[1:])):
        cut = (rr[0][1] + rr[1][0]) // 2
        return [(x0, y0, x1, y0 + cut)] + _split_heading(ink, (x0, y0 + cut, x1, y1), lh)
    if hs[-1] >= 1.25 * float(np.median(hs[:-1])):
        cut = (rr[-2][1] + rr[-1][0]) // 2
        return _split_heading(ink, (x0, y0, x1, y0 + cut), lh) + [(x0, y0 + cut, x1, y1)]
    return [rect]


def _cut(ink, x0, y0, x1, y1, gap_h, gap_v, out, depth=0):
    """XY cut: split at wide blank rows, then wide blank columns; leaves go to out."""
    sub = ink[y0:y1, x0:x1]
    rows, cols = sub.any(1), sub.any(0)
    if not rows.any():
        return
    r, c = np.flatnonzero(rows), np.flatnonzero(cols)
    y0, y1, x0, x1 = y0 + int(r[0]), y0 + int(r[-1]) + 1, x0 + int(c[0]), x0 + int(c[-1]) + 1
    sub = ink[y0:y1, x0:x1]
    if depth > 40:
        out.append((x0, y0, x1, y1))
        return
    for axis, gap in ((1, gap_h), (0, gap_v)):
        blank = ~sub.any(axis)
        cuts = [g for g in _runs(blank) if g[1] - g[0] >= gap]
        if cuts:
            start = 0
            for a, b in cuts + [(blank.size, blank.size)]:
                if a > start:
                    if axis == 1:
                        _cut(ink, x0, y0 + start, x1, y0 + a, gap_h, gap_v, out, depth + 1)
                    else:
                        _cut(ink, x0 + start, y0, x0 + a, y1, gap_h, gap_v, out, depth + 1)
                start = b
            return
    out.append((x0, y0, x1, y1))


def _boxes(diff, ink):
    """Tinted boxes (half px, relative): connected cells whose median non-ink pixel is off-page."""
    h, w = diff.shape
    gh, gw = h // CELL, w // CELL
    if gh < 2 or gw < 4:
        return []
    def cells(x):
        return x[:gh * CELL, :gw * CELL].reshape(gh, CELL, gw, CELL).sum(axis=(1, 3))
    d = diff[:gh * CELL, :gw * CELL]
    paper = ~ink[:gh * CELL, :gw * CELL]
    n_paper = cells(paper)
    n_tint = cells(paper & (d >= TINT[0]) & (d < TINT[1]))
    tint = (n_paper >= CELL * CELL // 4) & (n_tint * 2 > n_paper)   # most of the cell's paper is tinted
    seen = np.zeros_like(tint)
    out = []
    for y in range(gh):
        for x in range(gw):
            if not tint[y, x] or seen[y, x]:
                continue
            stack, pts = [(y, x)], []
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < gh and 0 <= nx < gw and tint[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            ys, xs = [p[0] for p in pts], [p[1] for p in pts]
            t, b, l, r = min(ys), max(ys) + 1, min(xs), max(xs) + 1
            if r - l >= 4 and b - t >= 2 and len(pts) >= 0.6 * (r - l) * (b - t):
                out.append((l * CELL, t * CELL, r * CELL, b * CELL))
    return out


def _kind(ink, rect, lh, dens):
    """'text', 'heading' or 'picture' for one leaf; also its line height and ink density."""
    x0, y0, x1, y1 = rect
    sub = ink[y0:y1, x0:x1]
    rr = [r for r in _runs(sub.any(1)) if r[1] - r[0] >= LINE_H[0]]   # thin rules don't count
    if not rr or any(r[1] - r[0] > LINE_H[1] for r in rr):
        return "picture", 0.0, 0.0
    hmax = max(r[1] - r[0] for r in rr)
    cover = sum(sub[a:b].mean() for a, b in rr) / len(rr)               # ink density inside lines
    if (hmax / lh) * (cover / dens if dens > 0 else 1.0) >= 1.4 and len(rr) <= 3:
        return "heading", hmax, cover
    return "text", hmax, cover


def read(frame, region, scale=2):
    """frame: half-size RGB (or BGR) screen picture, uint8 (H, W, 3). region: (l, t, r, b) in screen
    px. Returns [((l, t, r, b) screen px, level)], level 1..3 above the page; [] when it isn't a page."""
    l, t, r, b = (int(v) // scale for v in region)
    l, t = max(0, l), max(0, t)
    r, b = min(frame.shape[1], r), min(frame.shape[0], b)
    if r - l < 60 or b - t < 40:
        return []
    crop = frame[t:b, l:r, :3].astype(np.int16)
    bg = np.median(crop.reshape(-1, 3)[::7], axis=0)
    diff = np.abs(crop - bg).max(axis=2)
    ink = diff > INK
    boxes = [bx for bx in _boxes(diff, ink)                  # tint against a side: the viewer's
             if bx[0] > CELL and bx[2] < (r - l) - CELL]     # background around the page, not a box
    lh, lg = _line_stats(ink)
    ink = _no_rules(ink, lh)
    gap_h = max(lg * 1.6, lg + 3, 4)
    gap_v = max(lh * 1.8, 10)
    leaves = []          # (rect, inside_box)
    outer = ink.copy()
    for bx in boxes:
        outer[bx[1]:bx[3], bx[0]:bx[2]] = False
        inner = []
        _cut(ink, bx[0], bx[1], bx[2], bx[3], gap_h, gap_v, inner)
        leaves += [(q2, True) for q in inner for q2 in _split_heading(ink, q, lh)]
    top = []
    _cut(outer, 0, 0, outer.shape[1], outer.shape[0], gap_h, gap_v, top)
    leaves += [(q2, False) for q in top for q2 in _split_heading(ink, q, lh)]
    # body text density: median over leaves that look like text
    dens_list = []
    for q, _ in leaves:
        k, _h, cov = _kind(ink, q, lh, 0.0)
        if k != "picture":
            dens_list.append(cov)
    dens = float(np.median(dens_list)) if dens_list else 0.0
    rw, rh = r - l, b - t
    parts = []                                   # [rect (half px, relative), level, kind]
    for q, in_box in leaves:
        if q[2] - q[0] < 6 or q[3] - q[1] < 3:
            continue
        if q[2] - q[0] < SIDE and (q[0] <= 1 or q[2] >= rw - 1):   # scrollbar, side tools
            continue
        k, _h, _c = _kind(ink, q, lh, dens)
        lv = 2 if k == "picture" else (2 if k == "heading" else 1) + (1 if in_box else 0)
        parts.append([list(q), lv, k])
    # a caption right under or over a picture (no wider than it, within ~2 text heights) belongs to
    # it: one part, one depth (the live audit: a step between a diagram and its caption)
    for p in parts:
        if p[2] != "picture":
            continue
        for c in parts:
            if c is p or c[2] == "picture" or c[2] == "gone":
                continue
            (cl, ct, cr, cb), (pl, pt, pr, pb) = c[0], p[0]
            beside = cl >= pl - 2 * lh and cr <= pr + 2 * lh
            near = 0 <= ct - pb <= 2 * lh or 0 <= pt - cb <= 2 * lh
            if beside and near:
                p[0] = [min(pl, cl), min(pt, ct), max(pr, cr), max(pb, cb)]
                c[2] = "gone"
    parts = [p for p in parts if p[2] != "gone"]
    parts += [[list(bx), 1, "box"] for bx in boxes]
    out, n_text, pic_area = [], 0, 0
    for (x0, y0, x1, y1), lv, k in parts:
        pad = PAD + (2 if k == "box" else 0)     # a box's side bar / border stays inside it
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        # within a margin of the area's edge: reach the edge (a part cut off by the window must not
        # end one row short of it, through the half-shown text)
        x0, y0 = (0 if x0 <= pad else x0), (0 if y0 <= pad else y0)
        x1, y1 = (rw if x1 >= rw - pad else x1), (rh if y1 >= rh - pad else y1)
        if k == "picture":
            pic_area += (x1 - x0) * (y1 - y0)
        elif k != "box":
            n_text += 1
        out.append((((x0 + l) * scale, (y0 + t) * scale, (x1 + l) * scale, (y1 + t) * scale), lv, k))
    if n_text < MIN_TEXT or pic_area > MAX_PICTURE * rw * rh:
        return []
    return [(rect, lv) for rect, lv, _k in out] if not _KINDS else out


_KINDS = False    # tests: also return the kind of each part
