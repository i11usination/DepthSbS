"""Moving a depth map along with the picture between AI updates.

The AI makes ~7 depth maps a second and each arrives ~100 ms after the picture it was made from,
so in moving video the depth trails what it belongs to. Between AI updates the analysis process
finds how the picture moved since the AI's picture (block matching: a coarse search on a quarter-
size copy, then a 1-pixel refinement at half size) and shifts the last depth map the same way.
The drawing process then lines the shifted map up with the new picture's outlines (ai_line_up),
so this only has to be right to a couple of map pixels. Plain numpy, ~3 ms flow + ~1.5 ms warp at 448x252
(work arrays are reused: fresh multi-MB arrays cost more than the sums; one thread at a time).

flow(cur, ref) -> (fy, fx): for each pixel of the current picture, where it was in the reference
picture, in map pixels; None when the pictures don't match (scene cut).

Flow and warp are reorganised for speed with the very same numbers out (every sum is made of
the same terms in the same order; tools/bench_analysis.py compare checks it bit for bit against
tools/ref/motion_before.py): the differences are laid out so numpy runs over long unbroken rows
instead of thousands of short ones."""
import contextlib
import ctypes
import glob
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

R = 6            # search radius on the quarter-size level (= 24 map pixels)
BLK = 4          # block size on the quarter-size level (= 16 map pixels)
LAM = 1.0        # small preference for no movement (plain areas match anywhere)
CUT = 28.0       # typical block difference (0-255) left after matching above this, and matching
                 # hardly better than no movement: a different scene


def _blas():
    """numpy's own matrix library (already loaded), or None."""
    try:
        p = glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "libscipy_openblas64_*.dll"))
        d = ctypes.CDLL(p[0])
        d.scipy_openblas_get_num_threads64_.restype = ctypes.c_int
        d.scipy_openblas_set_num_threads64_.restype = None
        return d, d.scipy_openblas_get_num_threads64_()
    except Exception:
        return None


_BLAS = [None]


def one_thread():
    """From now on numpy's matrix products run on the calling thread alone. It keeps one helper per
    processor core, and after each of the small products here (_upsample, 30 a second) the helpers
    go round in circles waiting for more: 10-19% of a core on a busy computer. The products come
    out the same (checked for every map size the AI can have). Library not found: nothing changes."""
    if _BLAS[0] is None:
        _BLAS[0] = _blas()
    if _BLAS[0] is not None:
        _BLAS[0][0].scipy_openblas_set_num_threads64_(1)


@contextlib.contextmanager
def all_threads():
    """For the sums whose last bit depends on how they are shared out (the sharper map of a still)."""
    if _BLAS[0] is None:
        yield
        return
    d, n = _BLAS[0]
    d.scipy_openblas_set_num_threads64_(n)
    try:
        yield
    finally:
        d.scipy_openblas_set_num_threads64_(1)


def gray(rgb):
    """(h, w, 3) uint8 -> float32 brightness 0..255."""
    g = rgb[..., 0] * np.float32(0.299)       # r * 0.299 + g * 0.587 + b * 0.114, left to right,
    t = rgb[..., 1] * np.float32(0.587)       # with two work arrays instead of five
    g += t
    np.multiply(rgb[..., 2], np.float32(0.114), out=t)
    g += t
    return g


def down2(g):
    h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
    g = g[:h, :w]
    return (g[0::2, 0::2] + g[1::2, 0::2] + g[0::2, 1::2] + g[1::2, 1::2]) * np.float32(0.25)


_WEIGHTS = {}
_GRIDS = {}


def _grid(h, w):
    """Cached pixel coordinates (Y, X) as float32 and int32 flat index base."""
    if (h, w) not in _GRIDS:
        Y, X = np.mgrid[0:h, 0:w]
        _GRIDS[(h, w)] = (Y.astype(np.float32), X.astype(np.float32), Y.astype(np.intp), X.astype(np.intp))
    return _GRIDS[(h, w)]


def _weights(n_out, n_grid, step):
    """(n_out, n_grid) bilinear weights from block centres to pixels (ends held)."""
    k = (n_out, n_grid, step)
    if k not in _WEIGHTS:
        c = np.arange(n_grid) * step + (step - 1) / 2.0
        xs = np.arange(n_out, dtype=np.float64)
        _WEIGHTS[k] = np.stack([np.interp(xs, c, e) for e in np.eye(n_grid)], axis=1).astype(np.float32)
    return _WEIGHTS[k]


def _upsample(v, step, h, w):
    """Block grid (gh, gw) -> (h, w), bilinear between block centres."""
    gh, gw = v.shape
    return _weights(h, gh, step) @ v.astype(np.float32) @ _weights(w, gw, step).T


_BUF = {}


def _buf(name, shape, dtype=np.float32):
    k = (name, shape, dtype)
    b = _BUF.get(k)
    if b is None:
        if len(_BUF) > 40:
            _BUF.clear()
        b = _BUF[k] = np.empty(shape, dtype)
    return b


def _bsum(x, b, name):
    """Sum of b x b blocks over the last two axes (sizes multiples of b)."""
    sh = x.shape
    s = _buf(name + "r", sh[:-2] + (sh[-2] // b, sh[-1]))
    np.add(x[..., 0::b, :], x[..., 1::b, :], out=s)
    for k in range(2, b):
        s += x[..., k::b, :]
    t = _buf(name + "c", sh[:-2] + (sh[-2] // b, sh[-1] // b))
    np.add(s[..., 0::b], s[..., 1::b], out=t)
    for k in range(2, b):
        t += s[..., k::b]
    return t


def _median3(v):
    """3x3 median of a small grid (edges repeated)."""
    h, w = v.shape
    p = np.empty((h + 2, w + 2), v.dtype)                 # = np.pad(v, 1, mode="edge")
    p[1:-1, 1:-1] = v
    p[0, 1:-1], p[-1, 1:-1] = v[0], v[-1]
    p[:, 0], p[:, -1] = p[:, 1], p[:, -2]
    st = np.empty((9, h, w), v.dtype)
    for y in range(3):
        for x in range(3):
            st[3 * y + x] = p[y:y + h, x:x + w]
    st.partition(4, axis=0)
    return st[4]


_PEN = {}


def _coarse(c2, r2, gh, gw):
    """Summed difference of every block for every shift within +-R on the quarter-size level:
    (n * n, gh, gw), shift (dy, dx) at index dy * n + dx. Each block's sum is rows first, then
    columns, each in order (as _bsum does)."""
    H2, W2 = gh * BLK, gw * BLK
    n = 2 * R + 1
    rp = np.pad(r2, R, mode="edge")
    if (2 * R) % BLK:                                    # the plain way (not used with R 6, BLK 4)
        d = _buf("d", (n, n, H2, W2))
        np.subtract(sliding_window_view(rp, (H2, W2)), c2, out=d)
        np.abs(d, out=d)
        return _bsum(d, BLK, "s").reshape(n * n, gh, gw)
    # The same differences, laid out for long unbroken runs. Row k of every block is handled on its
    # own: e[i] holds the reference rows i, i + BLK, ... (the rows that meet row k of the blocks at
    # shift dy = i - k), each as one flat run in which a shift to the side is a plain offset. The
    # current picture's rows are padded to the same width; the extra columns hold sums of no
    # meaning and are dropped at the end.
    Wp = W2 + 2 * R
    L = gh * Wp
    e = _buf("ce", (n + BLK - 1, L + 2 * R))
    e[:, L:] = 0.0
    e3 = e[:, :L].reshape(n + BLK - 1, gh, Wp)
    for i in range(n + BLK - 1):
        e3[i] = rp[i:i + H2:BLK]
    ev = sliding_window_view(e, L, axis=1)               # [i, dx] = that run, shifted dx to the side
    ck = _buf("ck", (BLK, gh, Wp))
    ck[:, :, W2:] = 0.0
    for k in range(BLK):
        ck[k, :, :W2] = c2[k::BLK]
    ck = ck.reshape(BLK, L)
    d = _buf("cd", (BLK, n, L))
    s = _buf("cs", (n, n, L))
    for dy in range(n):                                  # one shift row at a time: stays in the cache
        for k in range(BLK):
            np.subtract(ev[dy + k], ck[k], out=d[k])
        np.abs(d, out=d)
        np.add(d[0], d[1], out=s[dy])                    # rows of each block, in order
        for k in range(2, BLK):
            s[dy] += d[k]
    sq = s.reshape(n * n * (L // BLK), BLK)              # Wp is a multiple of BLK: columns of each block
    t = _buf("ct", (n * n * (L // BLK),))
    np.add(sq[:, 0], sq[:, 1], out=t)
    for k in range(2, BLK):
        t += sq[:, k]
    return t.reshape(n * n, gh, Wp // BLK)[:, :, :gw]


def _levels(g, keep):
    """Half and quarter size copies of g; kept in the caller's dict `keep` (one dict per picture,
    for a picture that is not changed afterwards) so they are made once."""
    if keep is not None and "l" in keep:
        return keep["l"]
    g1 = down2(g)
    lv = (g1, down2(g1))
    if keep is not None:
        keep["l"] = lv
    return lv


def flow(cur, ref, ref_keep=None, cur_keep=None):
    """cur, ref: float32 brightness maps of the same size (h, w). ref_keep / cur_keep: optional
    dicts, one per picture, in which that picture's smaller copies are kept between calls."""
    h, w = cur.shape
    c1, c2 = _levels(cur, cur_keep)
    r1, r2 = _levels(ref, ref_keep)
    gh, gw = c2.shape[0] // BLK, c2.shape[1] // BLK
    if gh < 3 or gw < 3:
        return None
    H2, W2 = gh * BLK, gw * BLK
    c2, c1, r2 = c2[:H2, :W2], c1[:2 * H2, :2 * W2], r2[:H2, :W2]
    n = 2 * R + 1
    # 1. coarse: every shift within +-R on the quarter-size level, per block
    sad = _coarse(c2, r2, gh, gw)
    if R not in _PEN:
        a = LAM * BLK * BLK * np.abs(np.arange(-R, R + 1, dtype=np.float32))
        _PEN[R] = (a[:, None] + a[None, :]).reshape(n * n, 1, 1)
    sad += _PEN[R]
    k = sad.argmin(axis=0)
    vy, vx = _median3(k // n - R).astype(np.int32), _median3(k % n - R).astype(np.int32)
    # 2. refine on the half-size level: +-1 around twice the coarse vector
    b = 2 * BLK
    hh, ww = r1.shape
    rf = r1.ravel()
    o = np.arange(-1, b + 1)[:, None, None]                             # a (b+2)^2 patch per block,
    py = np.clip((np.arange(gh) * b)[:, None] + 2 * vy + o, 0, hh - 1)  # held as (b+2, gh, gw): the
    px = np.clip((np.arange(gw) * b)[None, :] + 2 * vx + o, 0, ww - 1)  # blocks side by side
    py *= ww
    P = rf[py[:, None] + px[None, :]]                                   # (b+2, b+2, gh, gw)
    cb = np.ascontiguousarray(c1.reshape(gh, b, gw, b).transpose(1, 3, 0, 2))   # (b, b, gh, gw)
    g = _buf("g", (9, b, b, gh, gw))
    for j, (dy, dx) in enumerate((a, c) for a in range(3) for c in range(3)):
        np.subtract(P[dy:dy + b, dx:dx + b], cb, out=g[j])
    np.abs(g, out=g)
    r = _buf("fr", (9, b, gh, gw))                                      # same summing order as _bsum:
    np.add(g[:, 0], g[:, 1], out=r)                                     # the rows of each patch ...
    for q in range(2, b):
        r += g[:, q]
    sad = _buf("fc", (9, gh, gw))
    np.add(r[:, 0], r[:, 1], out=sad)                                   # ... then its columns
    for q in range(2, b):
        sad += r[:, q]
    k = sad.argmin(axis=0)
    best = np.take_along_axis(sad, k[None], 0)[0]
    fy = (2 * vy + k // 3 - 1).astype(np.float32)
    fx = (2 * vx + k % 3 - 1).astype(np.float32)
    med = float(np.median(best))
    if med / (b * b) > CUT:               # (the no-movement differences are only needed in this case)
        z = _buf("z", c1.shape)
        np.subtract(r1[:2 * H2, :2 * W2], c1, out=z)
        np.abs(z, out=z)
        zero = _bsum(z, b, "z")
        if med > 0.6 * float(np.median(zero)):
            return None                   # matching hardly helps and the pictures differ a lot: a cut
    # 3. to every map pixel (half-size px -> map px: x2)
    step = 2 * b
    return _upsample(2 * fy, step, h, w), _upsample(2 * fx, step, h, w)


def warp(m, f):
    """m: (h, w) map of the reference picture; f = (fy, fx) from flow(). Returns m moved onto the
    current picture (bilinear). The returned array is new (callers keep it)."""
    fy, fx = f
    h, w = m.shape
    Y, X, _, _ = _grid(h, w)
    yy = _buf("wy", (h, w))
    np.add(Y, fy, out=yy)
    np.clip(yy, 0, h - 1.001, out=yy)
    xx = _buf("wx", (h, w))
    np.add(X, fx, out=xx)
    np.clip(xx, 0, w - 1.001, out=xx)
    i = _buf("ii", (h, w), np.intp)
    if h * w < (1 << 24):
        # whole parts as float32 (exact: coordinates are >= 0 and far below 2^24); the index
        # y0 * w + x0 is exact in float32 too. Fractions yy - y0 are exact either way.
        y0 = _buf("fy0", (h, w))
        x0 = _buf("fx0", (h, w))
        np.floor(yy, out=y0)
        np.floor(xx, out=x0)
        yy -= y0
        xx -= x0
        y0 *= w
        y0 += x0
        np.copyto(i, y0, casting="unsafe")
    else:
        y0 = _buf("y0", (h, w), np.intp)
        x0 = _buf("x0", (h, w), np.intp)
        np.copyto(y0, yy, casting="unsafe")
        np.copyto(x0, xx, casting="unsafe")
        yy -= y0
        xx -= x0
        np.multiply(y0, w, out=i)
        i += x0
    mf = m.ravel().astype(np.float32, copy=False)
    dm = _buf("dm", (h * w,))                 # each value's step to its right-hand neighbour
    np.subtract(mf[1:], mf[:-1], out=dm[:-1])
    dm[-1] = 0.0                              # never read: x0 <= w - 2 and y0 <= h - 2
    a = mf[i]
    t = dm[i]                                 # = mf[i + 1] - mf[i]
    t *= xx
    a += t
    i += w
    bb = mf[i]
    t = dm[i]
    t *= xx
    bb += t
    bb -= a
    bb *= yy
    a += bb
    return a
