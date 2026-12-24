"""AudioSbS: saving, damaged and locked files, files from version 1.0, tests, gap test, lost earphones.
Silent and safe: a copy of audiosbs/ runs in a temporary folder with a pretend sound card, so nothing is played
and audiosbs_data is never touched. Takes about half a minute.
Usage: python tools/test_audiosbs_safety.py"""
import json
import math
import os
import shutil
import sys
import tempfile
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="audiosbs_test_")
shutil.copytree(os.path.join(ROOT, "audiosbs"), os.path.join(TMP, "audiosbs"), ignore=shutil.ignore_patterns("__pycache__"))
sys.path.insert(0, TMP)
sys.dont_write_bytecode = True

# ---------- a pretend sound card ----------
EARS = "Headphones (Test)"
CABLE = [dict(name="CABLE Output (VB-Audio Virtual Cable)", hostapi=0, max_input_channels=2, max_output_channels=0,
              default_samplerate=48000.0),
         dict(name="CABLE Input (VB-Audio Virtual Cable)", hostapi=0, max_input_channels=0, max_output_channels=2,
              default_samplerate=48000.0)]
FULL = CABLE + [dict(name=EARS, hostapi=0, max_input_channels=0, max_output_channels=2, default_samplerate=48000.0)]
sd = types.ModuleType("sounddevice")
sd.there = sd.seen = FULL                  # what is connected / what the library saw at its last start
sd.query_hostapis = lambda i=None: (dict(name="Windows WASAPI", default_output_device=1) if i is not None
                                    else [dict(name="Windows WASAPI", default_output_device=1)])
sd.query_devices = lambda i=None: sd.seen if i is None else sd.seen[i]
sd.WasapiSettings = lambda **k: None
sd._terminate = lambda: None
sd._initialize = lambda: setattr(sd, "seen", sd.there)


class Stream:
    def __init__(self, **k):
        self.latency, self.on = 0.02, False

    def start(self):
        self.on = True

    def stop(self):
        self.on = False

    close = stop


sd.InputStream = sd.OutputStream = Stream
sys.modules["sounddevice"] = sd
sys.modules["pycaw"] = sys.modules["pycaw.pycaw"] = None      # no real Windows volume in here

from audiosbs import calib, engine, gap_test, levels, live, paths  # noqa: E402

live.GhostLive.audio_worker = live.GhostLive.ghost_worker      # normal thread priority
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", "", name, info)


def path(name):
    return os.path.join(paths.STATE, name)


def put(name, data):
    with open(path(name), "w", encoding="utf-8") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))


def get(name):
    with open(path(name), encoding="utf-8") as f:
        return json.load(f)


def test(day, **limits):
    return dict(date="2026-01-%02dT09:00:00" % day, device="pc", results={k: dict(threshold=v) for k, v in limits.items()})


def files_from_1_0():
    """The files as version 1.0 writes them: no copies, Separation tests without "way"."""
    for n in os.listdir(paths.STATE):
        if n != "logs":
            os.remove(path(n))
    paths.notes.clear()
    paths._seen.clear()
    paths.unsaved.clear()
    put("settings.json", dict(output=EARS, stressor_minutes=2.0, reveal_start=1.0, volume_db=-4.0, keys={"break": "b"}))
    put("ghost_progress.json", dict(minutes=dict(room=130.0, place=61.0, sep=185.0, gap=300.0), updated="2026-01-04T10:00:00"))
    put("ghost_tests.json", [test(1, room=0.2, place=0.8, sep=1.9), test(2, sep=1.5), test(3, sep=1.7), test(4, gap=0.32)])
    put("gap_ramp.json", dict(len=0.36, floor=0.32, clean_h=1.5, clean_start=0.33, last_back="", updated="2026-01-04T10:00:00"))


def run(app, secs, level=0.1, ears=True):
    """Real time: the pretend card feeds `level` in and takes sound out."""
    t0, n = time.time(), 0
    while time.time() - t0 < secs:
        while n < (time.time() - t0) * app.fs / live.BLOCK:
            n += 1
            if app.istream.on:
                app.in_cb(np.full((live.BLOCK, 2), level, np.float32), live.BLOCK, None, None)
            if app.ostream.on and ears:
                app.out_cb(np.zeros((live.BLOCK, 2), np.float32), live.BLOCK, None, None)
        time.sleep(0.004)


print("-- files from version 1.0")
files_from_1_0()
s, m = paths.settings(), levels.own_minutes()
check("settings and hours load", s["volume_db"] == -4.0 and s["keys"] == {"break": "b"} and s["gap"] is True and m["sep"] == 185.0)
check("old Separation tests count while there is no new one", levels.limits(None)[0]["sep"] == 1.7)
levels.add_test(dict(test(5, room=0.3), results=dict(room=dict(threshold=0.3))))
check("a new Room test changes nothing for Separation", levels.limits(None)[0]["sep"] == 1.7)
levels.add_test(dict(test(6), results=dict(sep=dict(threshold=2.0, way=levels.SEP_WAY))))
check("from the first new Separation test on, only new ones count", levels.limits(None)[0]["sep"] == 2.0)
p = levels.params(levels.limits(None)[0], dict(sep=8 * 60))
check("level 8 sits at the limit", abs(p["sep_d"] - 2.0) < 1e-9)
files_from_1_0()
app = live.GhostLive(say=lambda t: None)
app.log.close()
check("the player starts with them: gap, volume, levels", app.engine.drop_len == 0.36 and app.engine.vol_db == -4.0
      and app.levels == dict(room=2, place=1, sep=3), (app.engine.drop_len, app.levels))
check("each file has its copy after the first start", all(os.path.exists(path(n + ".bak")) for n in paths.KEEP + ("settings.json",)))

print("-- damaged, missing and locked files")
for text, name in (('{"minutes": {"ro', "cut off"), ("", "empty"), (None, "missing")):
    paths.notes.clear()
    if text is None:
        os.remove(path("ghost_progress.json"))
    else:
        put("ghost_progress.json", text)
    check("progress file %s: the copy is used, and it says so" % name, levels.own_minutes().get("room") == 130.0 and len(paths.notes) == 1)
put("ghost_progress.json", "{x")
os.remove(path("ghost_progress.json.bak"))
paths.notes.clear()
check("damaged and no copy: starts at 0, the damaged file is kept", levels.own_minutes() == {}
      and open(path("ghost_progress.json.damaged")).read() == "{x" and "no good copy" in paths.notes[0])
files_from_1_0()
replace, tries, paths.RETRY_S = os.replace, [], 0.3


def held(name, times):
    def f(a, b):
        if str(b).endswith(name) and len(tries) < times:
            tries.append(1)
            raise PermissionError(13, "Access is denied", b)
        return replace(a, b)
    tries.clear()
    os.replace = f


held("ghost_progress.json", 3)
levels.add_minutes(dict(room=1.0))
check("file held for a moment: tried again, saved", get("ghost_progress.json")["minutes"]["room"] == 131.0 and len(tries) == 3)
held("ghost_progress.json", 10 ** 9)
try:
    levels.add_minutes(dict(room=1.0))
    ok = False
except OSError:
    ok = True
check("file held for long: an error, the old file stays whole", ok and get("ghost_progress.json")["minutes"]["room"] == 131.0)
held("settings.json", 10 ** 9)
paths.save_settings(dict(volume_db=-9.0))
paths.save_settings(dict(gap=False))
os.replace = replace
check("settings held: the change is in use at once", paths.settings()["volume_db"] == -9.0 and get("settings.json")["volume_db"] == -4.0)
paths.save_settings(dict(stressor_minutes=5.0))
s = get("settings.json")
check("and is saved with the next one", (s["volume_db"], s["gap"], s["stressor_minutes"], s["output"]) == (-9.0, False, 5.0, EARS))

print("-- calibration test")
st = calib.Staircase("sep")
st.v = st.easy * 0.9
st.update(False)                           # a miss just below the easiest size
check("a miss below the easiest setting is not counted as one at it", st.wrong_at_easy == 0)
st.v, n = st.easy, 0
while not st.done():
    st.update(False)
    n += 1
check("four misses at the easiest setting end the test", n == 4 and st.result()["note"] == "not heard at easiest")
check("new Separation results are marked", st.result()["way"] == levels.SEP_WAY and "way" not in calib.Staircase("place").result())
st = calib.Staircase("sep")
while not st.done():
    st.update(True)
check("sizes never go below the smallest one", min(v for v, _ in st.trials) >= engine.SEP_MIN - 1e-4, "%.2f pi" % (st.v / math.pi))
a, b, right = calib.make_trial("sep", 2.0, 48000, np.random.default_rng(1))
check("a trial: two clips, finite", a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and right in (1, 2))

print("-- gap test")
st = gap_test.GapStair(0.32, seed=1)
for _ in range(20):
    st.next()
    st.skip()
check("moments without music don't count", st.gaps == st.catches == 0 and st.x == 0.32)
files_from_1_0()
said = []
app = live.GhostLive(say=said.append)
app.start()
run(app, 2.0)
app.gap_start()
check("a later test starts at the floor, not at the grown length", app.gt["stair"].x == 0.32 and app.engine.drop_len == 0.36)
run(app, 4.5, level=0.0)
check("no music: the test waits", app.gt["waiting"] and app.gt["stair"].gaps == 0 and any("waits" in t for t in said))
run(app, 1.0)
check("music again: it goes on", not app.gt["waiting"] and app.gt["stair"].gaps == 0)
app.gap_stop()

print("-- volume trim after the update from version 1.0")
kept = paths.settings()
old = {k: v for k, v in kept.items() if k != "windows_volume"}
for trim, said_ in ((-16.0, -16.0), (0.0, None)):
    put("settings.json", dict(old, volume_db=trim))
    check("trim %g: goes to 0 dB" % trim, paths.after_update() == said_ and get("settings.json")["volume_db"] == 0.0)
    check("   the other settings stay", {k: v for k, v in get("settings.json").items() if k not in ("volume_db", "windows_volume")}
          == {k: v for k, v in old.items() if k != "volume_db"})
paths.save_settings(dict(volume_db=-6.0))
check("only once: a trim set later stays", paths.after_update() is None and paths.settings()["volume_db"] == -6.0)
put("settings.json", dict(old, volume_db=-16.0))
held("settings.json", 10 ** 9)
check("file held by another program: nothing lost", paths.after_update() is None)
held("settings.json", 0)
check("   done at the next start", paths.after_update() == -16.0 and paths.settings()["volume_db"] == 0.0)
for n in ("settings.json", "settings.json.bak"):
    os.remove(path(n))
check("first start ever: no file is made", paths.after_update() is None and not os.path.exists(path("settings.json")))
paths.save_settings(kept)

print("-- earphones gone and back")
sd.there = CABLE
run(app, 4.5, ears=False)
t0 = app.engine.gt
check("noticed and said", app.lost and any("Earphones gone" in t for t in said))
run(app, 1.0, ears=False)
check("listening time stands still", app.engine.gt == t0)
sd.there = FULL
run(app, 4.5)
check("goes on by itself", not app.lost and app.primed and app.engine.gt > t0 and "Connected again" in said[-1], said[-1])
check("stop saves the part of a minute", app.stop() is True
      and get("ghost_progress.json")["minutes"]["sep"] + get("ghost_progress.json")["minutes"]["room"] > 315.0)
check("and the gap keeps growing from it", get("gap_ramp.json")["len"] > 0.36)
shutil.rmtree(TMP, ignore_errors=True)
print("ALL PASS" if not bad else "%d FAILED" % bad)
sys.exit(bool(bad))
