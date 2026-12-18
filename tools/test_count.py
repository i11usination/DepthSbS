"""Checks the training-time counter against a temporary state file (the real one is never touched)."""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depthsbs.auto as auto

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


d = tempfile.mkdtemp()
auto.STATE_PATH = os.path.join(d, "auto_state.json")
json.dump({"block": "fine", "elapsed": 0.0, "idx": {"media": 0, "interface": 0},
           "days": {"2026-12-09": {"fine": 100.0}}}, open(auto.STATE_PATH, "w"))

# 1. 144 fps frames add up exactly (no per-frame rounding loss)
a = auto.AutoTrainer(load=True)
today = time.strftime("%Y-%m-%d")
for _ in range(144 * 30):                       # 30 s of frames at 144 fps
    a.update(1.0 / 144, True, 0.0, 20.0)
got = sum(a.days[today].values())
check("30 s of 144 fps frames counted", abs(got - 30.0) < 0.01, "%.3f s" % got)

# 2. idle time is not counted
for _ in range(144 * 10):
    a.update(1.0 / 144, False, 0.0, 20.0)
got2 = sum(a.days[today].values())
check("idle frames not counted", abs(got2 - got) < 1e-9)

# 3. saved within a minute, without a clean exit
a._saved_at -= 61.0
a.update(1.0 / 144, True, 0.0, 20.0)
disk = json.load(open(auto.STATE_PATH))
check("written to disk after a minute (no exit needed)", abs(sum(disk["days"][today].values()) - 30.0) < 0.05,
      "%.2f s on disk" % sum(disk["days"][today].values()))
check("older days kept", disk["days"].get("2026-12-09") == {"fine": 100.0})
check("no temp file left behind", not os.path.exists(auto.STATE_PATH + ".tmp"))

# 4. a damaged file is set aside, not overwritten by an empty history
open(auto.STATE_PATH, "w").write('{"days": {"2026-12-09": {"fine": 10')
b = auto.AutoTrainer(load=True)
aside = [f for f in os.listdir(d) if ".damaged-" in f]
check("damaged file kept aside", len(aside) == 1, str(aside))
check("its history still readable by a person", "2026-12-09" in open(os.path.join(d, aside[0])).read())

# 5. a new process picks up where the last one left off
c = auto.AutoTrainer(load=True)
b.start(1.0, 20.0); b.update(5.0, True, 0.0, 20.0); b.save()
c2 = auto.AutoTrainer(load=True)
check("next start reads the saved time", abs(sum(c2.days[today].values()) - 5.0) < 0.05)

print("ALL PASS" if not bad else "%d FAILED" % bad)
