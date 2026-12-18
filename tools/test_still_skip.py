"""Off-screen check of the 'skip AI on an unchanged picture' logic (no model, no window).
Prints PASS/FAIL per case."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from depthsbs.analysis import Analyzer  # noqa: E402
from depthsbs.config import Settings  # noqa: E402

an = Analyzer(Settings(), lambda: None)
rng = np.random.default_rng(1)
img = rng.integers(0, 255, (270, 480, 3), np.uint8)
mask = np.zeros((270, 480), bool)
mask[50:200, 100:400] = True


def check(name, got, want):
    print(("PASS" if got == want else "FAIL"), name, "->", got)


check("first look counts as changed", an._media_changed(img, mask), True)
check("same picture: skip", an._media_changed(img, mask), False)
noisy = img.copy()
noisy[0:10, 0:10] = 0           # change outside the media area
check("change outside media: skip", an._media_changed(noisy, mask), False)
pan = img.copy()
hits = []
for step in range(1, 6):        # slow drift, 1 level per step (below the threshold each time)
    pan = np.clip(pan.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    hits.append(an._media_changed(pan, mask))
check("slow drift: 1st step skipped, caught once it adds up", (hits[0], any(hits)), (False, True))
moved = np.roll(img, 7, axis=1)
check("video frame (moved picture): run", an._media_changed(moved, mask), True)
check("media gone: run (clears depth)", an._media_changed(img, np.zeros_like(mask)), True)
check("everything scope, same picture", (an._media_changed(img, None), an._media_changed(img, None)), (True, False))
