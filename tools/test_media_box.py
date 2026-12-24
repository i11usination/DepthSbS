"""hunt_extra.media_box (kept per mask) gives exactly the results of the plain sum below (made-up masks), and how fast. Shows nothing."""
import sys, time
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from depthsbs import hunt_extra as h
fresh = h.media_box


def plain(mask, screen_wh, min_share=0.01):
    """The box (full px) around the photo/video area of the media mask, or None."""
    if mask is None:
        return None
    m = mask > 0.5
    if m.mean() < min_share:
        return None
    ys, xs = np.nonzero(m)
    W, H = screen_wh
    sy, sx = H / mask.shape[0], W / mask.shape[1]
    return (xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy)


rng = np.random.default_rng(3)
bad = 0
for i in range(3000):
    H_, W_ = [(270, 480), (68, 120), (135, 240), (34, 60)][i % 4]
    m = np.zeros((H_, W_), np.float32)
    k = i % 7
    if k == 1: m[:] = 1
    elif k == 2: m = rng.random((H_, W_)).astype(np.float32)
    elif k == 3: m[rng.integers(H_), rng.integers(W_)] = 1
    elif k > 3:
        y, x = int(rng.integers(H_)), int(rng.integers(W_)); m[y:y + int(rng.integers(1, H_)), x:x + int(rng.integers(1, W_))] = 0.8
    if i % 50 == 0: m[: max(1, H_ // 100)] = 1; 
    for v in (m, m[:], m[:max(1, H_ - 3), :max(1, W_ - 5)], m[:]):      # whole, and cut as the app does; asked again
        bad += plain(v, (1920, 1080)) != fresh(v, (1920, 1080))
print("3000 masks, different results:", bad)
for shape in ((270, 480), (68, 120)):
    m = np.ones(shape, np.float32)
    for name, f in (("plain", plain), ("kept", fresh)):
        t = time.perf_counter()
        for _ in range(200): f(m, (1920, 1080))
        print(shape, name, "%.3f ms a call, x7 = %.1f ms a frame" % ((time.perf_counter() - t) * 5, (time.perf_counter() - t) * 35))
sys.exit(1 if bad else 0)
