"""No window. NoInputLog writes one line when video plays and the 3 h no-input limit is crossed,
only once per stretch, and nothing when no video plays or input returns in time."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs.auto import NO_INPUT_LIMIT_S, NoInputLog, is_active  # noqa: E402

L = NO_INPUT_LIMIT_S
path = os.path.join(tempfile.mkdtemp(), "log.txt")
n = NoInputLog(path)
wall = time.mktime((2026, 12, 15, 4, 10, 0, 0, 0, -1))      # 04:10 local; stretch began 01:10

assert n.update(L - 1, True, wall - 1) is None                # just under: nothing
line = n.update(L, True, wall)                                # crosses while playing: written
assert line and "2026-12-15 01:10  ->  2026-12-15 04:10" in line, line
assert n.update(L + 60, True, wall + 60) is None              # same stretch: once only
assert n.update(5, True) is None                              # input back: resets
assert n.update(L + 1, True, wall) is not None                # next stretch: written again
m = NoInputLog(path)
assert m.update(L - 1, False) is None and m.update(L, False) is None   # no video: clock already stopped
assert open(path, encoding="utf-8").read().count("\n") == 2
assert is_active(L - 1, True) and not is_active(L, True)      # counting itself unchanged
from depthsbs.winapi import idle_ms_between  # noqa: E402
assert idle_ms_between(1000, 1016) == 0                       # input between the two reads: not 49.7 days
assert idle_ms_between(5000, 1000) == 4000
assert idle_ms_between(500, 0xFFFFFFFF - 499) == 1000         # the counter really wrapped
print("ok:", line.strip())
