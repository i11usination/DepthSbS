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
# Safety buffer: starts at 6 blocks (70 ms) and may grow to 40 blocks (0.46 s) after a stall, shrinking
# back after calm minutes. This only changes delay, never the sound.
MIN_PRIME, MAX_PRIME = 6 * BLOCK, 40 * BLOCK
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


class GhostLive:
    """Live plumbing: cable in (WASAPI) -> ghost engine -> earphones, with an adaptive safety buffer and
    one-sample drift control between the two sound-card clocks. say(text) receives messages."""

    def __init__(self, say=print):
        self.say = say
        self.s = paths.settings()
        cab = audio_io.find_cable_input()
        if cab is None:
            raise SetupError(SETUP_HINT)
        self.in_idx, self.in_name = cab
        outs = audio_io.outputs()
        hit = [o for o in outs if o[1] == self.s.get("output")]
        if not hit:
            raise SetupError("Choose your earphones in the Sound tab first.")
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
        self.apply_levels()
        e.vol_db = min(VOL_MAX, max(VOL_MIN, float(self.s["volume_db"])))
        e.vol = 10 ** (e.vol_db / 20)
        e.drop_on = bool(self.s["gap"])
        self.gt = None                                    # running gap test, if any
        self.ramp = None
        self.apply_gap_level()
        self.endvol = None
        self.endvol_t = 0.0
        self.ring = audio_io.Ring(BLOCK * 64)
        self.q = queue.Queue(maxsize=96)
        self.prime = MIN_PRIME
        self.ctl_sum = self.ctl_n = 0
        self.primed = False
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
        n = self.ring.read(out)
        if n < frames and self.running:
            self.underruns += 1
            self.last_underrun = time.time()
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
        edge = gap_test.level(ghost_levels.own_tests())
        if edge <= 0:
            self.ramp = None
            self.engine.drop_len = START_GAP
            return
        self.set_ramp(gap_ramp.fix(paths.load_json(RAMP_FILE, None), edge))

    def set_ramp(self, st):
        self.ramp = st
        paths.save_json(RAMP_FILE, st)
        self.engine.drop_len = st["len"]

    def step_back(self):
        """Breaks showing: the gap steps back 15% (at most once per BACK_GAP_MIN minutes)."""
        if self.ramp is None:
            return "No gap edge yet: run the gap test first."
        if not gap_ramp.back_ok(self.ramp):
            return "Already stepped back in the last %d min; not stepped again." % gap_ramp.BACK_GAP_MIN
        old = self.ramp["len"]
        self.set_ramp(gap_ramp.step_back(self.ramp))
        return "Stepped back: gap %.3f s -> %.3f s (floor %.3f s)." % (old, self.ramp["len"], self.ramp["floor"])

    def gap_start(self):
        e = self.engine
        start_at = self.ramp["floor"] if self.ramp else 0.0     # later tests start at the proven floor
        self.gt = dict(stair=gap_test.GapStair(start_at), t_next=time.time() + 3.0, win_end=None,
                       heard=False, start=dt.datetime.now(), keep_force=e.force)
        e.force = dict(psi=(math.pi, math.pi), x=0.0, mode="gaptest")   # plain ghost, no reveals
        return ("Gap test %s. Keep listening to music and press the break key whenever you hear a break "
                "in the song. Some moments have no break. It ends by itself (4-8 min)."
                % ("(first: finds your edge from 0)" if self.gt["stair"].first
                   else "(starts at your edge %.2f s, only goes up)" % e.drop_len))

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
        if g["win_end"] is not None:
            if tapped:
                g["heard"] = True
            if now >= g["win_end"]:
                st.respond(g["heard"])
                g["win_end"] = None
                self.say("Gap test: %d moments, %d of %d turning points%s" % (
                    st.gaps + st.catches, len(st.revs), gap_test.REVERSALS, " (still climbing)" if st.big else ""))
                g["t_next"] = now + st.rng.uniform(*gap_test.SPACING)
                if st.done():
                    self.gap_finish()
            return
        if now >= g["t_next"]:
            length = st.next()
            if length > 0:
                self.engine.drop_now(length)
            lat = (self.latency_ms()[0] + NFFT / self.fs * 1000) / 1000.0
            g["win_end"] = now + length + lat + gap_test.TAP_WINDOW
            g["heard"] = False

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
        ghost_levels.add_test(rec)
        old = self.engine.drop_len
        self.apply_gap_level()
        self.set_ramp(gap_ramp.on_test(self.ramp, r))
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
                self.endvol = dev.EndpointVolume if "CABLE" in dev.FriendlyName.upper() else None
            except Exception:
                self.endvol = None
        if self.endvol is None:
            self.engine.win_gain = 1.0
            return
        try:
            self.engine.win_gain = 0.0 if self.endvol.GetMute() else 10 ** (self.endvol.GetMasterVolumeLevel() / 20)
        except Exception:
            self.endvol = None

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
                k = ctypes.windll.kernel32
                k.SetThreadPriority(k.GetCurrentThread(), 2)                # THREAD_PRIORITY_HIGHEST
                self.mmcss = "high"
            except Exception:
                pass
        self.ghost_worker()

    def ghost_worker(self):
        """A backlog after a stall is kept (the safety buffer grows to hold it) instead of skipped; the
        extra delay is given back slowly by one-sample drift nudges. Only a stall longer than the whole
        buffer (MAX_PRIME, ~0.46 s) still skips."""
        B = BLOCK
        last_check = time.time()
        while self.running:
            try:
                blk = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            y = self.engine.process(blk)
            if self.adjust:
                n = B + self.adjust                           # resample by one sample: inaudible
                xs = np.linspace(0, B - 1, n)
                y = np.stack([np.interp(xs, np.arange(B), y[:, c]) for c in (0, 1)], axis=1).astype(np.float32)
                self.adjusted += 1
            self.ring.write(y)
            fill = self.ring.fill()
            if fill > self.prime + 3 * B:                     # backlog after a stall
                if self.out_frames < 3 * self.fs:
                    self.ring.skip(fill - self.prime)         # first 3 s: Bluetooth waking up, not a stall
                elif fill <= MAX_PRIME + 3 * B:
                    self.prime = min(MAX_PRIME, (fill // B) * B)
                    self.last_underrun = time.time()
                    self.grows += 1
                else:
                    self.ring.skip(fill - MAX_PRIME)
                    self.prime = MAX_PRIME
                    self.drains += 1
            now = time.time()
            if now - last_check > 1.0:                        # clock drift control + slow give-back
                last_check = now
                n, sm = self.ctl_n, self.ctl_sum
                self.ctl_n = self.ctl_sum = 0
                if now - self.last_underrun > 120 and self.prime > MIN_PRIME:
                    self.prime -= B
                    self.last_underrun = now
                centre = self.prime + B // 2
                avg = sm / n if n else centre
                self.adjust = -1 if avg > centre + 384 else 1 if avg < centre - 384 else 0

    def control_worker(self):
        """Volume, gap test, status log and minutes, 20 times a second."""
        try:
            import ctypes
            ctypes.windll.ole32.CoInitializeEx(None, 0)       # pycaw needs COM on this thread
        except Exception:
            pass
        t_status = t_minute = time.time()
        while self.running:
            time.sleep(0.05)
            self.read_win_volume()
            now = time.time()
            tapped, self.tapped = self.tapped, False
            if self.gt is not None:
                self.gap_tick(now, tapped)
            if now - t_status >= 5:
                t_status = now
                self.log.write(self.status_line() + "\n")
                self.log.flush()
                self.fill_sum = self.fill_n = 0
            if now - t_minute >= 60:
                t_minute = now
                self.minute()

    def glitches(self):
        return self.underruns + self.overflows + self.in_errors + self.drains

    def apply_levels(self):
        mins = ghost_levels.total_minutes(None)
        lim, src = ghost_levels.limits(None)
        ghost_levels.apply(self.engine, ghost_levels.params(lim, mins))
        self.levels = {k: ghost_levels.level(mins, k) for k in ghost_levels.STRESSORS}

    def minute(self):
        mins = self.engine.take_minutes()
        if mins:
            ghost_levels.add_minutes(mins)
            if self.ramp is not None and mins.get("gap", 0) > 0:
                self.set_ramp(gap_ramp.advance(self.ramp, mins["gap"] / 60.0))
        self.apply_levels()

    def status(self):
        """dict for the window: state, stressor and level, next change, volume, latency, load, glitches."""
        s = self.engine.status()
        tot, p, note = self.latency_ms()
        mode = s["mode"] if s["state"] == "ghost" else "-"
        return dict(state=s["state"], mode=mode, level=self.levels.get(mode), next=s["next"],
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
        ws = sd.WasapiSettings(auto_convert=True)
        self.istream = sd.InputStream(device=self.in_idx, samplerate=self.fs, channels=2, dtype="float32",
                                      blocksize=BLOCK, latency="low", extra_settings=ws, callback=self.in_cb)
        self.ostream = sd.OutputStream(device=self.out_idx, samplerate=self.fs, channels=2, dtype="float32",
                                       blocksize=BLOCK, latency="low", callback=self.out_cb)
        self.running = True
        threading.Thread(target=self.audio_worker, daemon=True, name="ghost-audio").start()
        threading.Thread(target=self.control_worker, daemon=True, name="ghost-control").start()
        self.istream.start()
        self.ostream.start()

    def stop(self):
        if not self.running:
            return
        self.running = False
        for s in (self.istream, self.ostream):
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        try:
            self.log.write(self.status_line() + "  [stopped]\n")
            self.log.close()
        except Exception:
            pass
        mins = self.engine.take_minutes()
        if mins:
            ghost_levels.add_minutes(mins)
