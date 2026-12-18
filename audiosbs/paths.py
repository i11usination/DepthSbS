"""Folder layout, settings and small JSON helpers. Everything is kept in audiosbs_data\\ next to the app
(ghost_data\\ before the tool was named AudioSbS: moved over on first start, nothing is lost)."""
import ctypes
import json
import os
import sys

if getattr(sys, "frozen", False):          # packaged AudioSbS.exe: data next to the exe
    ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "audiosbs_data")
OLD_STATE = os.path.join(ROOT, "ghost_data")      # the folder's name before the rename
LOGS = os.path.join(STATE, "logs")
SETTINGS = os.path.join(STATE, "settings.json")

if os.path.isdir(OLD_STATE) and not os.path.exists(STATE):   # progress from Ghost.exe carries over
    try:
        os.replace(OLD_STATE, STATE)
    except OSError:                        # in use or no rights: copy instead
        import shutil
        try:
            shutil.copytree(OLD_STATE, STATE)
        except OSError:
            pass

for _d in (STATE, LOGS):
    os.makedirs(_d, exist_ok=True)

# Every setting with its default. Extras for personal habits are off by default.
DEFAULTS = {
    "output": "",                 # earphones to play to (asked in the window)
    "plan_order": ["room", "place", "sep"],   # stressors in the order they rotate
    "stressor_minutes": 4.0,      # minutes of ghost time per stressor before the next
    "minutes_per_level": 60.0,    # listening minutes per level step (levels 0..8)
    "reveal_start": 10.0,         # seconds of the real song when a new song starts
    "reveal_short": 3.0,          # seconds of the real song in between
    "reveal_gap_min": 35.0,       # seconds of ghost between two short reveals (random in this range)
    "reveal_gap_max": 45.0,
    "volume_db": 0.0,             # extra trim on top of the Windows volume
    "gap": True,                  # gap mode: the ghost stops briefly every 4-8 s (0.10 s until the gap test)
    "gap_step_back": False,       # the "breaks showing: step back 15%" button
    "keys": {},                   # in-window keys changed in settings: command -> key
    "start_on_open": False,       # start ghost mode as soon as the window opens
}


def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def settings():
    """The saved settings, with defaults for anything missing."""
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (load_json(SETTINGS, {}) or {}).items() if k in DEFAULTS})
    return out


def save_settings(changes):
    s = settings()
    s.update(changes)
    save_json(SETTINGS, s)
    return s


def set_above_normal_priority():
    """Live audio only: run before other programs when the PC is busy (fewer dropouts).
    Uses no more CPU; it only goes first in the queue."""
    try:
        ABOVE_NORMAL = 0x00008000
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(h, ABOVE_NORMAL)
    except Exception:
        pass


def set_low_priority():
    """Below-normal process priority (used by tests and offline checks)."""
    try:
        BELOW_NORMAL = 0x00004000
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(h, BELOW_NORMAL)
    except Exception:
        pass
