"""fast_readback: the half-size copy read through processor-cached mapped buffers must
equal the old read-back exactly, frame by frame. Hidden window, no overlay. Prints the read times."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_edges import H, W, load_photo, make_renderer, photos  # noqa: E402

ctx, r, fbo = make_renderer()
print("mapped buffers:", r.mapped_pbos is not None)
pics = [load_photo(p)[:H, :W] for p in photos(4)]
pics = [np.ascontiguousarray(p) for p in pics if p.shape[:2] == (H, W)]
res, times = {}, {}
for fast in (False, True):
    r.fast_read = fast
    got, t_read, frame = [], [], 0
    for k in range(12):
        img = pics[k % len(pics)]
        img = np.roll(img, 37 * k, 1)
        bgra = np.concatenate([img[..., ::-1], np.full(img.shape[:2] + (1,), 255, np.uint8)], 2)
        r.upload_screen(np.ascontiguousarray(bgra))
        while not r.request_small(frame):
            frame += 1
            r.fetch_small(frame)
        asked = frame
        out = None
        while out is None:
            frame += 1
            ctx.finish()
            t = time.perf_counter()
            out = r.fetch_small(frame)
            t_read.append(time.perf_counter() - t)
            if out is None and fast:
                time.sleep(0.003)
            if out is not None:
                got.append(out.copy())
    res[fast] = got
    times[fast] = sum(t_read) * 1000 / len(got)
same = all(np.array_equal(a, b) for a, b in zip(res[False], res[True]))
print("time the drawing thread spends per copy: old %.2f ms, fast %.2f ms" % (times[False], times[True]))
print("PASS" if same and len(res[True]) == 12 else "FAIL", "fast read-back gives the same pictures (%d)" % len(res[True]))
