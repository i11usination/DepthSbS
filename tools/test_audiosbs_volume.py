"""AudioSbS follows the real Windows volume: read exactly as ghost mode reads it, each time in a new program,
because the order in which the parts load matters. Changes nothing, plays nothing.
  python tools\\test_audiosbs_volume.py"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROL = """
import sys, threading, time, types
sys.path.insert(0, r"%s")
from audiosbs import live
said, log = [], []
e = types.SimpleNamespace(win_gain=None)
o = types.SimpleNamespace(engine=e, endvol=None, endvol_t=0.0, vol_error=None, cable=None, running=True, gt=None, lost=False,
                          say=said.append, write_log=log.append, minute=lambda: None, watch_output=lambda now: None,
                          tapped=False, t_status=0)
o.read_win_volume = lambda: live.GhostLive.read_win_volume(o)
o.volume_unread = lambda ex: live.GhostLive.volume_unread(o, ex)
for turn in (1, 2):                       # ghost mode started, stopped and started again: a new thread each time
    o.running, o.endvol, o.endvol_t, e.win_gain = True, None, 0.0, None
    t = threading.Thread(target=live.GhostLive.control_worker, args=(o,))
    t.start(); time.sleep(1.5); o.running = False; t.join()
    name, db, mute = live.windows_volume()
    want = (0.0 if mute else 10 ** (db / 20)) if "CABLE" in name.upper() else 1.0
    ok = o.vol_error is None and e.win_gain is not None and abs(e.win_gain - want) < 1e-6
    print("PASS" if ok else "FAIL", "start %%d: Windows %%.1f dB%%s, used %%.4f" %% (turn, db, " muted" if mute else "", e.win_gain or 0), log)
    if not ok: sys.exit(1)
""" % ROOT
UNREAD = """
import sys, types
sys.path.insert(0, r"%s")
sys.modules["pycaw"] = sys.modules["pycaw.pycaw"] = None
from audiosbs import live
said, log = [], []
o = types.SimpleNamespace(engine=types.SimpleNamespace(win_gain=None), endvol=None, endvol_t=0.0, vol_error=None, cable=True,
                          say=said.append, write_log=log.append)
o.volume_unread = lambda ex: live.GhostLive.volume_unread(o, ex)
for i in range(3):
    o.endvol_t = 0.0
    live.GhostLive.read_win_volume(o)
ok = o.engine.win_gain == 1.0 and len(said) == len(log) == 1
print("PASS" if ok else "FAIL", "can't be read: full volume, said and logged once", said)
sys.exit(not ok)
""" % ROOT
bad = 0
for code in (CONTROL, UNREAD):
    bad += subprocess.run([sys.executable, "-W", "ignore", "-c", code]).returncode != 0
print("ALL PASS" if not bad else "%d FAILED" % bad)
sys.exit(bool(bad))
