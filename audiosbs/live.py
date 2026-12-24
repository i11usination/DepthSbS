"""Ghost mode, live: everything the PC plays becomes brain-only music, with short reveals.

Each ear gets only a soft hiss. The music is hidden in the phase difference between the ears, so only
the brain's comparison of the two ears carries it. To keep you anchored, the real song switches in
briefly: at each new song (after 0.5 s of silence) and every 35-45 s in between. Every song is brought
to the same loudness first.

Route: Windows output = "CABLE Input" (VB-CABLE); this records the cable and plays to your earphones.
Volume: the normal Windows volume works as usual (read from the cable's slider and applied after the
levelling); the window's trim adds to it.
Used by audiosbs.window; GhostLive runs the sound on its own threads until stop().
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import datetime as dt
import math
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from . import audio_io, gap_ramp, gap_test, paths
from . import levels as ghost_levels
from .engine import GhostEngine, NFFT

BLOCK = 512                    # must equal engine.BLOCK
# Safety buffer: starts at 6 blocks (70 ms) and may grow to 40 blocks (0.46 s) after a dropout, shrinking
# back after calm minutes. This only changes delay, never the sound.
MIN_PRIME, MAX_PRIME = 6 * BLOCK, 40 * BLOCK
CALM_S = 120                   # seconds without trouble before one block of delay is given back
CAREFUL_S = 1200               # the same once there was a real dropout: this PC needs the bigger buffer
LOST_S = 3.0                   # the earphones took no sound for this long: they are gone
QUIET_S = 0.25                 # gap test: silence longer than this during a moment voids that moment
LOTS = 1 << 30
RAMP_FILE = os.path.join(paths.STATE, "gap_ramp.json")
VOL_MIN, VOL_MAX = -60.0, 0.0             # extra trim in dB on top of the Windows volume
START_GAP = 0.10                          # gap mode before any gap test: this length, no ramp

SETUP_HINT = ("VB-CABLE was not found. One-time setup:\n"
              "1. Download VB-CABLE from https://vb-audio.com/Cable/ , unzip, right-click\n"
              "   VBCABLE_Setup_x64.exe > Run as administrator > Install Driver, then restart Windows.\n"
              "2. Windows sound settings > Output: choose \"CABLE Input (VB-Audio Virtual Cable)\".\n"
              "3. Press Start again.")


class SetupError(Exception):
    pass


def com_thread():
    """Get this thread ready for pycaw. Only through comtypes: when it is first imported on a thread that was
    set up in the other COM mode, the import fails, and the Windows volume could never be read."""
    try:
        import comtypes
        comtypes.CoInitialize()
    except Exception:
        pass                                              # read_win_volume tells what is wrong


def windows_volume():
    """(name of the Windows output, its volume in dB, muted), read on a fresh thread as ghost mode does it."""
    res = []

    def read():
        com_thread()
        try:
            from pycaw.pycaw import AudioUtilities
            d = AudioUtilities.GetSpeakers()
            res.extend((d.FriendlyName, float(d.EndpointVolume.GetMasterVolumeLevel()), bool(d.EndpointVolume.GetMute())))
        except Exception as ex:
            res.append(ex)
    t = threading.Thread(target=read)
    t.start()
    t.join()
    if len(res) != 3:
        raise res[0]
    return tuple(res)


class GhostLive:
    """Live plumbing: cable in (WASAPI) -> ghost engine -> earphones, with an adaptive safety buffer and
    one-sample drift control between the two sound-card clocks. say(text) receives messages."""

    def __init__(self, say=print):
        self.say = say
        self.s = paths.settings()
        name = self.s.get("output")
        cab = audio_io.find_cable_input()
        hit = [o for o in audio_io.outputs() if o[1] == name]
        if cab is None or (name and not hit):             # connected since this window opened?
            audio_io.refresh()
            cab = audio_io.find_cable_input()
            hit = [o for o in audio_io.outputs() if o[1] == name]
        if cab is None:
            raise SetupError(SETUP_HINT)
        self.in_idx, self.in_name = cab
        if not hit:
            raise SetupError("Your earphones '%s' are not connected. Connect them and press Start again, or choose "
                             "others in the Sound tab." % name if name else
                             "Choose your earphones in the Sound tab first.")
        self.out_idx, self.out_name, self.fs = hit[0]
        d = sd.query_devices(audio_io.default_output())["name"]
        self.cable_note = "" if "CABLE" in d.upper() else (
            "Windows is playing to '%s', not to 'CABLE Input', so ghost mode hears nothing. "
            "Taskbar speaker icon > choose 'CABLE Input (VB-Audio Virtual Cable)'." % d)
        e = self.engine = GhostEngine(self.fs)
        e.rot_modes = [m for m in self.s["plan_order"] if m in ghost_levels.STRESSORS]
        e.rot_len = max(1.0, float(self.s["stressor_minutes"])) * 60.0
        e.reveal_start, e.reveal_short = float(self.s["reveal_start"]), float(self.s["reveal_short"])
        e.gap_min = float(self.s["reveal_gap_min"])
        e.gap_max = max(e.gap_min, float(self.s["reveal_gap_max"]))
        e.centre = False
        ghost_levels.MINUTES_PER_LEVEL = max(1.0, float(self.s["minutes_per_level"]))
        self.state_lock = threading.RLock()               # the window and the control thread both set the gap ramp
        self.unsaved, self.unsaved_test = {}, None        # listening time / gap test that couldn't be saved yet
        self.ramp_unsaved = False
        for f in (ghost_levels.PROGRESS, ghost_levels.TESTS, RAMP_FILE, paths.SETTINGS):
            paths.keep_copy(f)
        self.apply_levels()
        e.vol_db = min(VOL_MAX, max(VOL_MIN, float(self.s["volume_db"])))
        e.vol = 10 ** (e.vol_db / 20)
        e.drop_on = bool(self.s["gap"])
        self.gt = None                                    # running gap test, if any
        self.ramp = None
        self.apply_gap_level()
        self.endvol = None
        self.endvol_t = 0.0
        self.vol_error = None                             # why the Windows volume can't be read
        self.cable = "CABLE" in d.upper()                 # Windows plays to the cable
        self.ring = audio_io.Ring(BLOCK * 64)
        self.q = queue.Queue(maxsize=96)
        self.prime = MIN_PRIME
        self.ctl_sum = self.ctl_n = 0
        self.ctl_low, self.calm_low = LOTS, LOTS          # lowest fill in the last second / since the last change
        self.calm, self.last_drop = CALM_S, 0.0
        self.primed = False
        self.lost = False                                 # earphones gone: nothing is heard, nothing is counted
        self.back = None                                  # the thread that opens the sound again
        self.frames_open = self.frames_seen = self.in_open = self.in_seen = 0
        self.t_frames = self.t_in = self.t_sound = self.t_watch = time.time()
        self.underruns = self.overflows = self.in_errors = 0
        self.in_frames = self.out_frames = 0
        self.drains = self.grows = 0
        self.last_underrun = time.time()
        self.fill_sum = self.fill_n = 0
        self.adjust = self.adjusted = 0
        self.running = False
        self.tapped = False
        self.mmcss = "-"
        self.log = open(os.path.join(paths.LOGS, "audiosbs_%s.log" % dt.date.today().isoformat()), "a", encoding="utf-8")

    # ---------- audio callbacks ----------
    def in_cb(self, indata, frames, t, status):
        if status:
            self.in_errors += 1
        self.in_frames += frames
        try:
            self.q.put_nowait(indata.copy())
        except queue.Full:
            self.overflows += 1

    def out_cb(self, out, frames, t, status):
        self.out_frames += frames
        if not self.primed:
            if self.ring.fill() >= self.prime:
                self.primed = True
            else:
                out.fill(0)
                return
        f = self.ring.fill()
        self.ctl_sum += f
        self.ctl_n += 1
        self.fill_sum += f
        self.fill_n += 1
        if f < self.ctl_low:
            self.ctl_low = f
        n = self.ring.read(out)
        if n < frames and self.running:
            self.underruns += 1
            self.last_underrun = self.last_drop = time.time()
            self.calm = CAREFUL_S
            self.prime = min(MAX_PRIME, self.prime + BLOCK)   # a dropout: keep more in hand
            self.primed = False

    def latency_ms(self):
        avg_fill = self.fill_sum / max(1, self.fill_n)
        parts = dict(capture=self.istream.latency * 1000, dsp=2 * BLOCK / self.fs * 1000,
                     buffer=avg_fill / self.fs * 1000, playback=self.ostream.latency * 1000)
        note = " + Bluetooth link" if audio_io.is_bluetooth(self.out_name) else ""
        return sum(parts.values()), parts, note

    # ---------- settings changed while running ----------
    def set_volume(self, db):
        e = self.engine
        e.vol_db = min(VOL_MAX, max(VOL_MIN, db))
        paths.save_settings({"volume_db": e.vol_db})
        return e.vol_db

    def set_gap(self, on):
        self.engine.drop_on = bool(on)
        paths.save_settings({"gap": bool(on)})

    # ---------- gap mode ----------
    def apply_gap_level(self):
        """Gap length from the ramp; the best gap test is its lowest floor. No test yet: START_GAP."""
        with self.state_lock:
            try:
                edge = gap_test.level(ghost_levels.own_tests())
                saved = paths.load_json(RAMP_FILE, None)
            except OSError:                               # a file is locked right now: keep the gap as it is
                if self.engine.drop_len <= 0:
                    self.engine.drop_len = START_GAP
                return
            if edge <= 0:
                self.ramp = None
                self.engine.drop_len = START_GAP
                return
            self.set_ramp(gap_ramp.fix(gap_ramp.newest(saved, self.ramp), edge))

    def set_ramp(self, st):
        with self.state_lock:
            self.ramp = st
            self.engine.drop_len = st["len"]
            self.ramp_unsaved = True
            try:
                paths.save_json(RAMP_FILE, st)
                self.ramp_unsaved = False
            except OSError:                               # locked: the next save has it all again
                pass

    def restart_ramp(self):
        """A gap test was removed: the ramp starts again from the best test that is left."""
        with self.state_lock:
            self.ramp, self.ramp_unsaved = None, False
            self.apply_gap_level()

    def step_back(self):
        """Breaks showing: the gap steps back 15% (at most once per BACK_GAP_MIN minutes)."""
        if self.ramp is None:
            return "No gap edge yet: run the gap test first."
        if not gap_ramp.back_ok(self.ramp):
            return "Already stepped back in the last %d min; not stepped again." % gap_ramp.BACK_GAP_MIN
        with self.state_lock:
            old = self.ramp["len"]
            self.set_ramp(gap_ramp.step_back(self.ramp))
        return "Stepped back: gap %.3f s -> %.3f s (floor %.3f s)." % (old, self.ramp["len"], self.ramp["floor"])

    def gap_start(self):
        e = self.engine
        start_at = self.ramp["floor"] if self.ramp else 0.0     # later tests start at the proven floor
        self.gt = dict(stair=gap_test.GapStair(start_at), t_next=time.time() + 3.0, win_end=None,
                       heard=False, void=False, waiting=False, start=dt.datetime.now(), keep_force=e.force)
        e.force = dict(psi=(math.pi, math.pi), x=0.0, mode="gaptest")   # plain ghost, no reveals
        return ("Gap test %s. Keep listening to music and press the break key whenever you hear a break "
                "in the song. Some moments have no break. It ends by itself (4-8 min) and waits while no music plays."
                % ("(first: finds your edge from 0)" if self.gt["stair"].first
                   else "(starts at your floor %.2f s, only goes up)" % start_at))

    def gap_stop(self, msg="Gap test stopped, nothing saved."):
        if self.gt is not None:
            self.engine.force = self.gt["keep_force"]
            self.gt = None
        self.say(msg)

    def tap(self):
        self.tapped = True

    def gap_tick(self, now, tapped):
        g = self.gt
        st = g["stair"]
        quiet = now - self.t_sound                        # seconds without music
        if g["win_end"] is not None:
            if tapped:
                g["heard"] = True
            if quiet > QUIET_S:
                g["void"] = True                          # no music, so no break to hear: this moment doesn't count
            if now >= g["win_end"] and g["void"]:
                st.skip()
                g["win_end"] = None
                g["t_next"] = now + st.rng.uniform(*gap_test.SPACING)
            elif now >= g["win_end"]:
                st.respond(g["heard"])
                g["win_end"] = None
                self.say("Gap test: %d moments, %d of %d turning points%s" % (
                    st.gaps + st.catches, len(st.revs), gap_test.REVERSALS, " (still climbing)" if st.big else ""))
                g["t_next"] = now + st.rng.uniform(*gap_test.SPACING)
                if st.done():
                    self.gap_finish()
            return
        if quiet > QUIET_S:
            g["t_next"] = max(g["t_next"], now + gap_test.SPACING[0])
            if quiet > 3 and not g["waiting"]:
                g["waiting"] = True
                self.say("Gap test: no music, so the test waits. It goes on when the music does.")
            return
        if g["waiting"]:
            g["waiting"] = False
            self.say("Gap test: music is back, the test goes on.")
        if now >= g["t_next"]:
            length = st.next()
            if length > 0:
                self.engine.drop_now(length)
            lat = (self.latency_ms()[0] + NFFT / self.fs * 1000) / 1000.0
            g["win_end"] = now + length + lat + gap_test.TAP_WINDOW
            g["heard"] = g["void"] = False

    def gap_finish(self):
        st = self.gt["stair"]
        r = st.result()
        if r is None:
            self.gap_stop("Gap test void: the key was pressed on %d of %d no-break moments. Edge unchanged."
                          % (st.false, st.catches))
            return
        rec = dict(date=self.gt["start"].isoformat(timespec="seconds"), device="pc", output=self.out_name,
                   fs=self.fs, results=dict(gap=dict(threshold=r, first=st.first, gaps=st.gaps,
                                                     catches=st.catches, false=st.false,
                                                     reversals=[round(x, 3) for x in st.revs])))
        self.unsaved_test = rec
        self.save_test()
        old = self.engine.drop_len
        with self.state_lock:
            self.apply_gap_level()
            self.set_ramp(gap_ramp.on_test(self.ramp or gap_ramp.fresh(r), r))
        self.gap_stop("Gap test done: edge %.2f s (was %.2f s)." % (self.engine.drop_len, old))

    # ---------- volume ----------
    def read_win_volume(self):
        """Follow the Windows volume of the current default output (the cable), looked up every 2 s."""
        now = time.time()
        if now - self.endvol_t > 2.0:
            self.endvol_t = now
            try:
                from pycaw.pycaw import AudioUtilities
                dev = AudioUtilities.GetSpeakers()
                cable = "CABLE" in dev.FriendlyName.upper()
                self.endvol = dev.EndpointVolume if cable else None
                if cable != self.cable:                   # changed while running (Bluetooth earphones do this)
                    self.cable = cable
                    self.say("Windows now plays to 'CABLE Input': ghost mode hears the music." if cable else
                             "Windows now plays to '%s', not to 'CABLE Input', so ghost mode hears nothing. Taskbar "
                             "speaker icon > choose 'CABLE Input (VB-Audio Virtual Cable)'." % dev.FriendlyName)
                self.vol_error = None
            except Exception as ex:
                self.endvol = None
                self.volume_unread(ex)
        if self.endvol is None:
            self.engine.win_gain = 1.0
            return
        try:
            self.engine.win_gain = 0.0 if self.endvol.GetMute() else 10 ** (self.endvol.GetMasterVolumeLevel() / 20)
        except Exception:
            self.endvol = None

    def volume_unread(self, ex):
        """Said and logged once, not every 2 s."""
        if self.vol_error != repr(ex):
            self.vol_error = repr(ex)
            self.write_log("Windows volume not read: " + self.vol_error)
            self.say("The Windows volume can't be read, so its slider does nothing here. Use Volume - and Volume + instead.")

    # ---------- processing ----------
    def audio_worker(self):
        """The processing thread, registered with Windows' audio scheduler (MMCSS "Pro Audio"); falls back
        to a high thread priority if MMCSS is unavailable."""
        import ctypes
        try:
            ctypes.windll.ole32.CoInitializeEx(None, 0)
        except Exception:
            pass
        self.mmcss = "off"
        try:
            idx = ctypes.c_ulong(0)
            avrt = ctypes.windll.avrt
            avrt.AvSetMmThreadCharacteristicsW.restype = ctypes.c_void_p
            h = avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ctypes.byref(idx))
            if h:
                avrt.AvSetMmThreadPriority(ctypes.c_void_p(h), 1)          # AVRT_PRIORITY_HIGH
                self.mmcss = "pro audio"
        except Exception:
            pass
        if self.mmcss == "off":
            try:
                k = ctypes.windll.kernel32                # -2 = this thread (a 64-bit handle)
                if k.SetThreadPriority(ctypes.c_void_p(-2), 2):             # THREAD_PRIORITY_HIGHEST
                    self.mmcss = "high"
            except Exception:
                pass
        self.ghost_worker()

    def ghost_worker(self):
        """A backlog after a stall is kept instead of skipped: a skip is an audible jump in the song. The extra
        delay is given back slowly by one-sample drift nudges. Only a stall longer than the whole buffer
        (MAX_PRIME, ~0.46 s) still skips.
        The safety buffer itself grows only after a real dropout, to a little more than the stall took, and then
        shrinks very slowly. It must not grow on a high fill alone: sound cards, Bluetooth most of all, take sound
        in bursts, and growing on those took the delay to its maximum within an hour, where it skipped."""
        B = BLOCK
        last_check = time.time()
        while self.running:
            try:
                blk = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if self.lost:                                     # nobody hears it: don't play it, don't count it
                continue
            if not np.isfinite(blk).all():                    # a broken sample would silence the ghost for ~50 s
                blk = np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
            y = self.engine.process(blk)
            if self.engine.sound:
                self.t_sound = time.time()
            if self.adjust:
                n = B + self.adjust                           # resample by one sample: inaudible
                xs = np.linspace(0, B - 1, n)
                y = np.stack([np.interp(xs, np.arange(B), y[:, c]) for c in (0, 1)], axis=1).astype(np.float32)
                self.adjusted += 1
            self.ring.write(y)
            fill = self.ring.fill()
            if self.out_frames - self.frames_open < 3 * self.fs:
                if fill > self.prime + 3 * B:
                    self.ring.skip(fill - self.prime)         # first 3 s: Bluetooth waking up, not a stall
            elif fill > MAX_PRIME + 12 * B:                   # extreme stall only (12 blocks = room for bursts)
                self.ring.skip(fill - MAX_PRIME)
                self.prime = MAX_PRIME
                self.last_underrun, self.calm_low = time.time(), LOTS
                self.drains += 1
            now = time.time()
            if now - last_check > 1.0:                        # clock drift control + slow give-back
                last_check = now
                n, sm, low = self.ctl_n, self.ctl_sum, self.ctl_low
                self.ctl_n = self.ctl_sum = 0
                self.ctl_low = LOTS
                if n:
                    self.calm_low = min(self.calm_low, low)
                    if low > self.prime + 3 * B and now - self.last_drop < 5:
                        self.prime = min(MAX_PRIME, (low // B + 4) * B)      # hold a little more than this stall took
                        self.last_underrun, self.calm_low = now, LOTS
                        self.grows += 1
                if now - self.last_underrun > self.calm and self.prime > MIN_PRIME:
                    if self.calm_low >= 2 * B:                # calm for long enough and never nearly empty:
                        self.prime -= B                       # give one block of delay back
                    self.last_underrun, self.calm_low = now, LOTS
                centre = self.prime + B // 2
                avg = sm / n if n else centre
                self.adjust = -1 if avg > centre + 384 else 1 if avg < centre - 384 else 0

    def control_worker(self):
        """Volume, earphones, gap test, status log and minutes, 20 times a second."""
        com_thread()
        t_status = t_minute = self.t_frames = self.t_in = self.t_watch = time.time()
        error = None
        while self.running:
            time.sleep(0.05)
            try:
                self.read_win_volume()
                now = time.time()
                self.watch_output(now)
                tapped, self.tapped = self.tapped, False
                if self.gt is not None:
                    self.gap_tick(now, tapped)
                if now - t_status >= 5 and not self.lost:
                    t_status = now
                    self.write_log(self.status_line())
                    self.fill_sum = self.fill_n = 0
                if now - t_minute >= 60:
                    t_minute = now
                    self.minute()
            except Exception as ex:                       # one failed step must not end the counting
                if repr(ex) != error:
                    error = repr(ex)
                    self.write_log("error: " + error)

    def write_log(self, line):
        try:
            self.log.write(line + "\n")
            self.log.flush()
        except (OSError, ValueError):                     # a full disk must not stop the counting
            pass

    def glitches(self):
        return self.underruns + self.overflows + self.in_errors + self.drains

    def apply_levels(self):
        try:
            mins = ghost_levels.total_minutes(None)
            lim, src = ghost_levels.limits(None)
        except OSError:                                   # a file is locked right now
            if hasattr(self, "levels"):
                return                                    # keep the levels as they are; next minute again
            raise SetupError("Another program keeps your progress files open. Close it and press Start again.")
        ghost_levels.apply(self.engine, ghost_levels.params(lim, mins))
        self.levels = {k: ghost_levels.level(mins, k) for k in ghost_levels.STRESSORS}

    def bank(self):
        """Save the listening time so far and let the gap ramp climb with it. What can't be saved now is kept for
        the next call. True when everything is on disk."""
        with self.state_lock:
            mins = self.engine.take_minutes()
            if self.ramp is not None and mins.get("gap", 0) > 0:
                self.set_ramp(gap_ramp.advance(self.ramp, mins["gap"] / 60.0))
            elif self.ramp_unsaved:
                self.apply_gap_level()                    # what couldn't be saved before, or a newer state on disk
            for k, v in mins.items():
                self.unsaved[k] = self.unsaved.get(k, 0.0) + v
            try:
                if self.unsaved:
                    ghost_levels.add_minutes(self.unsaved)
                    self.unsaved = {}
            except OSError:
                self.say("Could not save your listening time just now: another program has the file open. It is kept "
                         "and saved again in a minute.")
            return self.save_test() and not self.unsaved and not self.ramp_unsaved

    def save_test(self):
        try:
            if self.unsaved_test is not None:
                ghost_levels.add_test(self.unsaved_test)
                self.unsaved_test = None
        except OSError:
            self.say("Could not save the gap test just now: another program has the file open. It is kept and saved "
                     "again in a minute.")
        return self.unsaved_test is None

    def minute(self):
        self.bank()
        self.apply_levels()

    # ---------- earphones gone and back ----------
    def open_streams(self):
        ws = sd.WasapiSettings(auto_convert=True)
        self.istream = sd.InputStream(device=self.in_idx, samplerate=self.fs, channels=2, dtype="float32",
                                      blocksize=BLOCK, latency="low", extra_settings=ws, callback=self.in_cb)
        self.ostream = sd.OutputStream(device=self.out_idx, samplerate=self.fs, channels=2, dtype="float32",
                                       blocksize=BLOCK, latency="low", callback=self.out_cb)

    def close_streams(self):
        for s in (self.istream, self.ostream):
            for f in (s.stop, s.close):
                try:
                    f()
                except Exception:
                    pass

    def watch_output(self, now):
        """The earphones ask for sound about 86 times a second. When they stop asking, they are gone."""
        if now - self.t_watch > 2:                        # the PC slept: give the sound a moment to come back
            self.t_frames = self.t_in = now
        self.t_watch = now
        if self.in_frames != self.in_seen:
            self.in_seen, self.t_in = self.in_frames, now
        if self.out_frames != self.frames_seen:
            self.frames_seen, self.t_frames = self.out_frames, now
        if self.lost:
            return
        no_out = now - self.t_frames > (LOST_S if self.out_frames > self.frames_open else 5 * LOST_S)
        no_in = now - self.t_in > 5 * LOST_S and self.in_frames > self.in_open     # the cable delivers silence too
        if no_out or no_in:
            self.lost = True
            self.say("Earphones gone: '%s' takes no sound any more. Listening time is not counted. Connect them "
                     "again: ghost mode then goes on by itself." % self.out_name if no_out else
                     "No sound from the cable: '%s' stopped. Ghost mode opens it again." % self.in_name)
            self.write_log("%s | %s" % (time.strftime("%H:%M:%S"), "earphones gone" if no_out else "cable stopped"))
            self.bank()
            self.back = threading.Thread(target=self.reconnect, daemon=True, name="ghost-reconnect")
            self.back.start()

    def reconnect(self):
        """Own thread. Windows' device list is read once per start of the sound library, so it is restarted until
        the earphones are there again. Then both streams open afresh with an empty buffer."""
        self.close_streams()
        tries, told = 0, False
        while self.running:
            out = None
            try:
                audio_io.refresh()
                cab = audio_io.find_cable_input()
                out = [o for o in audio_io.outputs() if o[1] == self.out_name]
                if cab and out:
                    self.in_idx, self.out_idx = cab[0], out[0][0]
                    self.ring.skip(self.ring.fill())
                    self.prime, self.primed, self.adjust = MIN_PRIME, False, 0
                    self.ctl_low = self.calm_low = LOTS
                    self.last_underrun, self.calm = time.time(), CALM_S
                    self.engine.silent_run = 10 ** 9      # sound after a silence: the real song first, like at any start
                    self.open_streams()
                    self.frames_open = self.frames_seen = self.out_frames
                    self.in_open = self.in_seen = self.in_frames
                    self.t_frames = self.t_in = time.time()
                    self.lost = False
                    self.istream.start()
                    self.ostream.start()
                    self.say("Connected again, ghost mode goes on.")
                    self.write_log("%s | connected again" % time.strftime("%H:%M:%S"))
                    return
            except Exception:
                self.lost = True                          # not ready yet: try again
                self.close_streams()
                if out and tries >= 10 and not told:
                    told = True
                    self.say("The earphones are listed again but don't open. If this lasts, close AudioSbS and start "
                             "it again; nothing is lost.")
            tries += 1
            for _ in range(30 if tries < 60 else 100):        # every 3 s, after 3 min every 10 s
                if self.running:
                    time.sleep(0.1)

    def status(self):
        """dict for the window: state, stressor and level, next change, volume, latency, load, glitches."""
        s = self.engine.status()
        tot, p, note = self.latency_ms()
        mode = s["mode"] if s["state"] == "ghost" else "-"
        return dict(state=s["state"], mode=mode, level=self.levels.get(mode), next=s["next"], lost=self.lost,
                    windows_db=20 * math.log10(max(self.engine.win_gain, 1e-6)), trim_db=self.engine.vol_db,
                    latency="%.0f ms%s" % (tot + NFFT / self.fs * 1000, note), load=s["cpu"],
                    glitches=self.glitches(), gap=(self.engine.drop_len if self.engine.drop_on else None),
                    gap_test=self.gt is not None)

    def status_line(self):
        d = self.status()
        return "%s | %-6s | %s L%s | %s | windows %.1f dB | trim %+.1f dB | latency %s | load %.1f%% | glitches %d" % (
            time.strftime("%H:%M:%S"), d["state"], d["mode"], d["level"], d["next"], d["windows_db"],
            d["trim_db"], d["latency"], d["load"], d["glitches"])

    def start(self):
        paths.set_above_normal_priority()
        sys.setswitchinterval(0.0005)
        self.open_streams()
        self.running = True
        threading.Thread(target=self.audio_worker, daemon=True, name="ghost-audio").start()
        self.control = threading.Thread(target=self.control_worker, daemon=True, name="ghost-control")
        self.control.start()
        try:
            self.istream.start()
            self.ostream.start()
        except Exception:
            self.running = False                          # not started: leave nothing running
            self.close_streams()
            self.log.close()
            raise

    def stop(self):
        """True when the listening time is on disk; else call bank() again later."""
        if not self.running:
            return True
        self.running = False
        self.control.join(3)
        saved = self.bank()                               # first of all: what was listened to
        if self.lost and self.back is not None:
            self.back.join(3)                             # the reconnect thread may be opening them
        self.close_streams()
        try:
            self.write_log(self.status_line() + "  [stopped]")
            self.log.close()
        except Exception:
            pass
        return saved
