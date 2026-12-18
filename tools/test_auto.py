"""Check the auto-mode rotation without running the app: block order by content,
depth ramp, idle time not counted, nothing written to auto_state.json."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs.auto import AutoTrainer, RAMP_S  # noqa: E402

t = AutoTrainer(load=False)
print("start:", t.start(1.0, 1.0))           # 1-minute blocks for the test
seq, gains = [t.block], []
for step in range(int(6 * 60 / 0.5)):        # 6 simulated minutes, 0.5 s steps
    media = 0.5 if step * 0.5 < 180 else 0.0  # video for 3 min, then text
    vals, flash = t.update(0.5, True, media, 1.0)
    if step * 0.5 in (1, 30, 59):
        gains.append((step * 0.5, vals["depth_gain"]))
    if flash:
        seq.append(t.block)
        print("%5.0f s  %s | %s" % (step * 0.5, flash[0], flash[1]))
print("blocks:", seq)
print("ramp from x1.0 toward first block (t, gain):", gains, "ramp %.0f s" % RAMP_S)
e = t.elapsed
for _ in range(100):
    t.update(0.5, False, 0.0, 1.0)
print("idle 50 s counted:", round(t.elapsed - e, 1), "s (should be 0)")
print("today's minutes per block:", t.today_minutes())
