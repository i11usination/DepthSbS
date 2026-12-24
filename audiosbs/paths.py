"""Folder layout, settings and small JSON helpers. Everything is kept in audiosbs_data\\ next to the app
(ghost_data\\ before the tool was named AudioSbS: moved over on first start, nothing is lost).

Saving: a file is written next to the old one, flushed to disk, then swapped in, and a second copy (.bak) is kept.
If another program holds the file for a moment, the swap is tried again. A damaged file is never overwritten in
silence: its .bak is used, the damaged one is put aside as .damaged, and a plain message goes into `notes`.
"""
import ctypes
import json
import os
import sys
import threading
import time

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

RETRY_S = 1.0                             # how long to retry a file that Windows refuses
KEEP = ("ghost_progress.json", "ghost_tests.json", "gap_ramp.json")   # progress: never silently start from nothing
notes = []                                # messages for the user about damaged files
lock = threading.RLock()                  # the window and the sound threads share these files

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
    "windows_volume": True,       # not a choice: saved with every save. Missing = saved by version 1.0, see after_update
}


def _read(path):
    """(data, None), or (None, "missing" / "locked" / "damaged")."""
    end = time.monotonic() + RETRY_S
    while True:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f), None
        except FileNotFoundError:
            return None, "missing"
        except ValueError:                 # cut off, empty, or not JSON
            return None, "damaged"
        except OSError:                    # another program has it open: try again
            if time.monotonic() > end:
                return None, "locked"
            time.sleep(0.02)


def load_json(path, default=None):
    """The file's content; its .bak copy when the file is damaged (or, for progress, missing); else the default.
    A file that stays locked raises OSError, so nobody mistakes it for an empty one."""
    with lock:
        data, err = _read(path)
        if err is None:
            return data
        name = os.path.basename(path)
        if err == "locked":
            raise PermissionError(13, "another program has the file open", path)
        if err == "missing" and name not in KEEP:
            return default
        data, bad = _read(path + ".bak")
        if err == "missing" and bad is not None:
            return default                 # first start
        try:
            if err == "damaged":
                _swap(path, path + ".damaged")
            if bad is None:
                _write(path, data)
        except OSError:
            pass
        notes.append("%s was %s. %s" % (name, err, "The copy from the last save is used instead; nothing to do."
                     if bad is None else "There is no good copy. The damaged file is kept as %s.damaged." % name))
        return data if bad is None else default


def _swap(src, dst):
    end = time.monotonic() + RETRY_S
    while True:
        try:
            return os.replace(src, dst)
        except PermissionError:            # a virus scanner, backup or another program has it open
            if time.monotonic() > end:
                raise
            time.sleep(0.02)


def _write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    _swap(tmp, path)


def save_json(path, data):
    """Raises OSError when the file stays locked for longer than RETRY_S; the old file is then untouched."""
    with lock:
        _write(path, data)
        try:
            _write(path + ".bak", data)
        except OSError:
            pass


def keep_copy(path):
    """Make the .bak copy of a file that has none yet (saved by an earlier version)."""
    with lock:
        if not os.path.exists(path + ".bak"):
            data, err = _read(path)
            if err is None:
                try:
                    _write(path + ".bak", data)
                except OSError:
                    pass


def remove(path):
    """Delete a file and its copy (or the copy would bring it back)."""
    with lock:
        for p in (path + ".bak", path):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass


_seen, unsaved = {}, {}                    # the settings as last read; changes that couldn't be saved yet


def settings():
    """The saved settings, with defaults for anything missing."""
    try:
        data = load_json(SETTINGS, {})
        _seen.clear()
        _seen.update(data if isinstance(data, dict) else {})
    except OSError:                        # locked by another program right now: as last read
        pass
    out = dict(DEFAULTS)
    out.update({k: v for k, v in {**_seen, **unsaved}.items() if k in DEFAULTS})
    return out


def save_settings(changes):
    """While another program has the file open the changes stay in `unsaved` and go in with the next save."""
    with lock:
        unsaved.update(changes)
        try:
            load_json(SETTINGS, {})        # readable? Else the other settings would be saved as defaults
            save_json(SETTINGS, settings())
            unsaved.clear()
        except OSError:
            pass
    return settings()


def after_update():
    """Version 1.0 ignored the Windows volume, so the trim may have been turned down in its place; both together
    would be too quiet now. At the first start after the update the trim goes back to 0 dB, once.
    Returns the old trim when it was changed, else None."""
    with lock:
        try:
            data = load_json(SETTINGS, {})
            if not isinstance(data, dict) or not data or "windows_volume" in data:
                return None                # first start ever, or done before
            old = data.get("volume_db", 0.0)
            save_json(SETTINGS, {**data, "volume_db": 0.0, "windows_volume": True})
            return old if old else None
        except OSError:                    # locked right now: at the next start
            return None


def _set_priority(cls):
    """True when Windows accepted it. The handle is 64 bits wide: without the types the call fails silently."""
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        return bool(k.SetPriorityClass(k.GetCurrentProcess(), cls))
    except Exception:
        return False


def set_above_normal_priority():
    """Live audio only: run before other programs when the PC is busy (fewer dropouts).
    Uses no more CPU; it only goes first in the queue."""
    return _set_priority(0x00008000)


def set_low_priority():
    """Below-normal process priority (used by tests and offline checks)."""
    return _set_priority(0x00004000)
