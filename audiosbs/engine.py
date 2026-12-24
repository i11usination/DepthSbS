"""Ghost engine: music becomes brain-only (each ear hears only hiss), with stressors that push the
brain's two-ear comparison toward its limits. Shared by live.py (ghost mode) and calib.py (the
calibration test).

How the ghost is made
  Both ears get the same shaped hiss. At the song's spectral peaks below 1.8 kHz, the right ear's hiss
  is turned in phase by phi_k = PSI_k * w_k, where w_k (0..1) is how strongly bin k is a peak of the song
  (averaged over 5 frames) and PSI_k is the "ghost angle". Only the comparison of the ears carries this.
  Default PSI = pi (strongest ghost, no clear side).

Stressors (one rotates in at a time during ghost listening; the app sets their sizes from the levels)
  room   the hiss is a mix of a shared part and a private part per ear: interaural coherence
         rho = 1 - x drops (more spacious, the ghost is harder to pull out); x drifts slowly between
         x_base and x_base / room_r (the space "breathes"). The ghost turn applies to the shared part.
  place  the ghost gets a side: PSI = +/-(PSI0 -/+ d/2); it holds a position, glides to the other one
         (d apart), holds, glides back; it changes side every 4 cycles. Small d = hard.
  sep    two ghosts: the bass at -d/2 on one side, everything else at +d/2 on the other. Bass = the bass
         note and its overtones (harmonic sieve) plus all below BASS_LOW. The pair switches sides every
         64 s. Small d = hard (both move toward the middle); never below SEP_MIN, because at 0 the ears
         match and there is no ghost.
  speed  (background, all modes) the ghost wobbles side to side: PSI + SPEED_AMP * sin(2 pi r t), the
         same strength throughout. High rate r = hard (the two-ear system is slow by nature: a fast
         wobble blurs into width).
All stressor clocks run on ghost time (seconds spent in the ghost state), so they are deterministic.

Whole-song clarity, all inside the comparison of the ears, so each ear stays plain hiss:
  (a loudness-shaped score was tried and dropped: it weakened the ghost under the Room stressor, so
   the Room limit would have meant harder training; tools/ghost_compare.py measures this)
  faster score          above FAST_HZ the score averages FAST_N frames instead of 5 (crisper attacks)
  beat channel           a hit (new energy spread evenly over 200-6000 Hz, as drums give and sung or played
                         notes don't) turns every scored band briefly (TR_DEPTH, fading over TR_DECAY s)
  hiss energy            moved into 30-1800 Hz (where the ghost lives); less above 2 kHz
  high texture           at hi-hats, cymbals and "s" sounds the right ear's hiss above 1.8 kHz is
                         partly swapped for an independent hiss (HB_DEPTH): a hint of the top end
  centre (option)        bands where the song's left and right match (vocals are usually centred)
                         weigh more in the score (CENTRE_DEPTH); off by default
"""
import math
import time

import numpy as np

BLOCK = 512
NFFT = 4096
LEVEL = 0.10                   # every song is brought to this loudness (RMS)
HISS = 0.08                    # hiss loudness (RMS) during ghost listening
SILENT_DB = -55.0              # below this the input counts as silence
NEW_SONG_SILENCE = 0.5         # seconds of silence that mean "a new song is coming"
SWITCH = 0.15                  # seconds for a switch between ghost and real
PSI0 = 0.5 * math.pi           # centre of the sided ghost positions (clearly to one side)
PSI_MAX = 0.8 * math.pi        # beyond ~0.8 pi a sided image turns ambiguous, so positions stay inside
D_MAX = 0.6 * math.pi          # place: largest gap between two positions (keeps both in 0.2 pi .. 0.8 pi)
SEP_MAX = math.pi              # sep: largest bass-melody gap (bass at -PSI0, melody at +PSI0)
SEP_MIN = 0.4 * math.pi        # sep: smallest gap (nearer the middle both ghosts get faint)
BASS_TOP = 120.0               # bass note is searched from 40 Hz up to here (higher: chords and voices win)
BASS_LOW = 150.0               # everything up to here always goes with the bass
PSI_RATE = math.pi / 2.0       # ghost angle glides at most this much per second (no jumps at switches)
ROOM_RATE = 0.5                # coherence changes at most this much per second
PLACE_CYCLE = 16.0             # hold 6 s, glide 2 s, hold 6 s, glide 2 s
SEP_SIDE = 64.0                # two-ghost pair changes side every 64 s
ROOM_DRIFT = 20.0              # seconds per room "breath"
SPEED_AMP = 0.3 * math.pi      # speed: how far the ghost swings each way
MODES = ("room", "place", "sep")
FAST_HZ = 300.0                # above this the score reacts faster
FAST_N = 3                     # frames averaged above FAST_HZ (5 below)
TR_DEPTH = 0.5                 # beat channel: share of the full turn at a hit
TR_DECAY = 0.06                # seconds for a hit to fade
TR_LAG = 4                     # beat detector: compare with the spectrum this many frames ago
TR_SMOOTH = 9                  # ... smoothed over this many bins
TR_FLAT = 0.12                 # flatness of the rise above which it counts as a hit (notes stay < 0.11)
TR_RISE = 2.0                  # dB the 200-6000 Hz energy must rise for a hit
TR_SLOW = 0.3                  # seconds: running level for the high texture
HB_DEPTH = 0.7                 # high texture: largest share of independent hiss above 1.8 kHz
HB_DECAY = 0.08
CENTRE_DEPTH = 0.8             # centre option: how much side-panned bands are turned down
DROP_SPACING = (4.0, 8.0)      # gap mode: seconds from one gap's start to the next (random in between)
DROP_FADE = 0.02               # seconds for the ghost to fade out / back in at a gap
DROP_CLEAR = 2.0               # no gap within this many seconds of a reveal (before or after)
DROP_SEED = 0x9E3779B9         # gap timing has its own small generator (xorshift32)


def smooth(x):
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, x)))


class GhostEngine:
    """Block in (BLOCK, 2) -> block out (BLOCK, 2). Delay NFFT - BLOCK samples for both paths."""

    def __init__(self, fs, seed=None):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.reveal_start, self.reveal_short = 10.0, 3.0
        self.gap_min, self.gap_max = 35.0, 45.0
        n = NFFT
        self.win = np.hanning(n + 1)[:n]
        s = np.zeros(n)
        for k in range(0, n, BLOCK):
            s += np.roll(self.win ** 2, k)
        self.norm = 1.0 / s.mean()
        f = np.fft.rfftfreq(n, 1 / fs)
        self.f = f
        self.df = fs / n
        fm = np.maximum(f, 1)
        self.shape = (np.clip((f - 30) / 20, 0, 1) * np.minimum(1, np.sqrt(1000 / fm))
                      * np.minimum(1, 2000 / fm) * np.minimum(1, (4000 / fm) ** 1.5))
        self.band = (f >= 100) & (f <= 1500)
        self.hiss_scale = HISS / math.sqrt(float(np.mean(self.shape ** 2)))
        self.wf = np.clip((f - 40) / 20, 0, 1) * np.clip((1800 - f) / 600, 0, 1)
        self.K = int(np.searchsorted(f, 1800.0)) + 1
        self.KA = min(len(f), self.K + 8)
        self.band_lo = self.band[:self.KA]
        self.wf_lo = self.wf[:self.K]
        # Sep scores bass from 60 Hz: with the full 40 Hz the bass-melody split was twice as easy to hear,
        # with 80 Hz half as easy; 60 Hz gives the old engine's difficulty (tools/ghost_compare.py)
        self.wf_sep_lo = (np.clip((f - 60) / 30, 0, 1) * np.clip((1800 - f) / 600, 0, 1))[:self.K]
        self.fast = f[:self.K] >= FAST_HZ
        self.det = (f >= 200) & (f < 6000)                                 # beat detector bands
        self.ker = np.ones(TR_SMOOTH) / TR_SMOOTH
        self.det_hist = [np.zeros(int(self.det.sum())) for _ in range(TR_LAG)]
        self.reg_hi = (f >= 2000) & (f < 10000)
        self.hw = np.clip((f - 1800) / 400, 0, 1) * (f <= 12000)          # high texture weight per bin
        self.centre = False
        self.tr_b = self.tr_h = 0.0
        self.hi_avg = -100.0
        self.a_slow = 1 - math.exp(-BLOCK / fs / TR_SLOW)
        self.d_tr = math.exp(-BLOCK / fs / TR_DECAY)
        self.d_hb = math.exp(-BLOCK / fs / HB_DECAY)
        # rows: song (mono), shared hiss, private hiss left, private hiss right, high-texture hiss,
        # song side (L - R) / 2
        self.frames = np.zeros((6, n))
        self.music = np.zeros((n, 2))
        self.acc = np.zeros((2, n))
        self.ws = [np.zeros(self.K) for _ in range(5)]
        self.wsum = np.zeros(self.K)
        self.ramp = np.arange(BLOCK, dtype=np.float64) / BLOCK
        self.ramp1 = np.linspace(0.0, 1.0, BLOCK)
        # harmonic sieve for the bass ghost: F0 candidates 40-250 Hz in 2 Hz steps, harmonics 1-6
        self.f0s = np.arange(40.0, BASS_TOP + 1e-9, 2.0)
        self.hbin = np.floor(np.outer(self.f0s, np.arange(1, 7)) / self.df + 0.5).astype(int)   # (F0, h)
        self.hwt = 1.0 / np.sqrt(np.arange(1, 7))
        self.f0_idx = -1
        self.bass = np.zeros(self.K, bool)
        self.k_low = int(BASS_LOW / self.df) + 1
        self.loud = -60.0
        self.p_in = LEVEL ** 2
        self.gain = 1.0
        self.song_start = 0
        self.limit = 1.0
        self.snap = False
        self.t = 0
        self.silent_run = 10 ** 9
        self.state = "quiet"
        self.until = 0.0
        self.next_reveal = 0.0
        self.mix = 1.0
        self.hiss_amp = 0.0
        self.cpu_ns = 0
        self.blocks = 0
        self.nblocks = 0
        # volume: Windows slider and the trim; 1.0 / 0 dB in tests
        self.vol_db = 0.0
        self.win_gain = 1.0
        self.sound = False                 # music in the last block? (the gap test waits while there is none)
        self.win_prev = 1.0
        self.vol = 1.0
        self.wg_last = 1.0
        self.vol_hold = 0
        self.p_hist = []
        # --- stressors (sizes set by the app from the levels; these are mid defaults) ---
        self.rot_modes = list(MODES)
        self.rot_len = 240.0               # seconds of ghost time per mode
        self.room_x = 0.3                  # 1 - coherence at the room's base
        self.room_r = 2.0                  # drift: x goes between room_x and room_x / room_r
        self.place_d = 0.5 * math.pi       # gap between the two ghost positions
        self.sep_d = 0.8 * math.pi         # gap between the bass ghost and the rest
        self.speed_r = 0.0                 # wobble rate in Hz (0 = off)
        self.speed_amp = SPEED_AMP
        self.force = None                  # tests: dict(psi=(a, b), x=..., speed=...) and always ghost
        self.gt = 0                        # ghost time, samples
        self.mode = None
        self.mode_samples = {}             # ghost-time samples per mode, for the minutes
        self.psi_a = self.psi_b = math.pi  # current ghost angles (bass group, rest)
        self.room_cur = 0.0
        # --- gap mode: a baseline under Room and Separation (not Place); the ghost stops briefly, the ears' hiss doesn't ---
        self.drop_on = False               # app toggle
        self.drop_len = 0.0                # gap length in seconds (the edge from the gap test)
        self.drop_g = 1.0                  # ghost share now (1 = on, 0 = in a gap)
        self.drop_left = 0                 # samples left in the current gap
        self.drop_wait = -1                # samples to the next gap start (-1 = draw a new spacing)
        self.drop_req = 0.0                # gap test: a gap of this length asked for now
        self.drop_seed = DROP_SEED
        self.ghost_since = 0.0
        self.drop_was_ghost = False

    # ---------- gap mode ----------
    def drop_now(self, secs):
        """Gap test: one gap of secs seconds at the next block (only while the ghost plays)."""
        self.drop_req = float(secs)

    def _drand(self):
        x = self.drop_seed
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.drop_seed = x
        return x / 4294967296.0

    def _drop_spacing(self):
        return int(self.fs * (DROP_SPACING[0] + (DROP_SPACING[1] - DROP_SPACING[0]) * self._drand()))

    def _drop_ok(self, now, ta, tb):
        """A gap may start now: clear of reveals, and the ghost isn't moving (no glide between
        stressors), so a gap never hides a change the stressor makes."""
        L = self.drop_len
        if now - self.ghost_since < DROP_CLEAR or self.next_reveal - now < L + DROP_CLEAR:
            return False
        if abs(self.psi_a - ta) > 1e-9 or abs(self.psi_b - tb) > 1e-9:
            return False
        return True

    def _drop_step(self, ta, tb, sound):
        B, fs = BLOCK, self.fs
        now = self.t / fs
        ghost = self.state == "ghost"
        if ghost and not self.drop_was_ghost:
            self.ghost_since = now
        self.drop_was_ghost = ghost
        target = 1.0
        # no gaps in Place: its ghost sits to one side, so a gap makes it jump to the middle and back, which
        # is heard as a jump and can't be filled in. Place time doesn't count as gap time either.
        if not ghost or (self.mode == "place" and self.force is None):
            self.drop_left = 0
        else:
            if self.drop_req > 0:
                self.drop_left = int(round(self.drop_req * fs))
                self.drop_req = 0.0
            elif self.drop_on and self.drop_len > 0 and self.force is None and self.drop_left <= 0:
                if self.drop_wait < 0:
                    self.drop_wait = self._drop_spacing()
                self.drop_wait -= B
                if self.drop_wait <= 0:
                    if self._drop_ok(now, ta, tb):
                        self.drop_left = int(round(self.drop_len * fs))
                        self.drop_wait = self._drop_spacing()
                    else:
                        self.drop_wait = 0              # try again next block
            if self.drop_left > 0:
                target = 0.0
                self.drop_left -= B
            if self.drop_on and sound and self.force is None:
                self.mode_samples["gap"] = self.mode_samples.get("gap", 0) + B
        if target != self.drop_g:
            step = B / (DROP_FADE * fs)
            self.drop_g += max(-step, min(step, target - self.drop_g))

    # ---------- reveal logic ----------
    def _gap(self):
        return float(self.rng.uniform(self.gap_min, self.gap_max))

    def _update_state(self, sound):
        now = self.t / self.fs
        if not sound:
            self.silent_run += BLOCK
            if self.silent_run >= NEW_SONG_SILENCE * self.fs:
                self.state = "quiet"
            return
        long_silence = self.silent_run >= NEW_SONG_SILENCE * self.fs
        self.silent_run = 0
        if self.state == "quiet" or long_silence:
            self.state, self.until = "reveal", now + self.reveal_start
            self.song_start = self.t
            self.snap = True
        elif self.state == "reveal" and now >= self.until:
            self.state, self.next_reveal = "ghost", now + self._gap()
        elif self.state == "ghost" and now >= self.next_reveal:
            self.state, self.until = "reveal", now + self.reveal_short

    # ---------- stressor targets ----------
    def _targets(self):
        """(mode, psi_a target, psi_b target, room x target, wobble offset) for this block."""
        ts = self.gt / self.fs
        if self.force is not None:
            fc = self.force
            a, b = fc.get("psi", (math.pi, math.pi))
            r = fc.get("speed", self.speed_r)
            m = self.speed_amp * math.sin(2 * math.pi * r * ts) if r > 0 else 0.0
            return fc.get("mode", "test"), a, b, fc.get("x", 0.0), m
        mode = None
        if self.rot_modes:
            mode = self.rot_modes[int(ts // self.rot_len) % len(self.rot_modes)]
        a = b = math.pi
        x = 0.0
        if mode == "room":
            x = self.room_x * (1.0 - (1.0 - 1.0 / self.room_r) * (0.5 - 0.5 * math.cos(2 * math.pi * ts / ROOM_DRIFT)))
        elif mode == "place":
            d = min(self.place_d, D_MAX)
            c = int(ts // PLACE_CYCLE)
            u = ts - PLACE_CYCLE * c
            s1 = 1.0 if (c // 4) % 2 == 0 else -1.0
            s2 = 1.0 if ((c + 1) // 4) % 2 == 0 else -1.0
            pa1, pb1, pa2 = s1 * (PSI0 - d / 2), s1 * (PSI0 + d / 2), s2 * (PSI0 - d / 2)
            if u < 6.0:
                p = pa1
            elif u < 8.0:
                p = pa1 + (pb1 - pa1) * smooth((u - 6.0) / 2.0)
            elif u < 14.0:
                p = pb1
            else:
                p = pb1 + (pa2 - pb1) * smooth((u - 14.0) / 2.0)
            a = b = p
        elif mode == "sep":
            d = max(SEP_MIN, min(self.sep_d, SEP_MAX))
            c = int(ts // SEP_SIDE)
            u = ts - SEP_SIDE * c
            s1 = 1.0 if c % 2 == 0 else -1.0
            k = smooth((u - (SEP_SIDE - 2.0)) / 2.0) if u > SEP_SIDE - 2.0 else 0.0
            s = s1 * (1.0 - 2.0 * k)                              # glides to the other side at the end
            a, b = -s * d / 2, s * d / 2                         # a = bass, b = the rest
        if mode in ("place", "sep"):
            a = max(-PSI_MAX, min(PSI_MAX, a))
            b = max(-PSI_MAX, min(PSI_MAX, b))
        m = 0.0
        if self.speed_r > 0:
            m = self.speed_amp * math.sin(2 * math.pi * self.speed_r * ts)
        return mode, a, b, x, m

    def _bass_bins(self, peak):
        """Bins of the strongest bass note and its overtones (h = 1..6), by a harmonic sieve, and all low bins."""
        pk = np.concatenate([peak, [0.0]])
        hb = np.minimum(self.hbin, self.K)
        score = (pk[hb] * self.hwt).sum(axis=1)
        best = int(np.argmax(score))
        if score[best] < 0.5:                                     # no clear bass note
            self.f0_idx = -1
        elif self.f0_idx < 0 or score[best] > 1.25 * score[self.f0_idx]:
            self.f0_idx = best                                    # hysteresis: no flicker between candidates
        self.bass[:] = False
        self.bass[:self.k_low] = True
        if self.f0_idx >= 0:
            for kb in self.hbin[self.f0_idx]:
                lo, hi = max(0, kb - 1), min(self.K, kb + 2)
                if lo < hi:
                    self.bass[lo:hi] = True
        return self.bass

    # ---------- processing ----------
    def process(self, blk):
        t0 = time.perf_counter_ns()
        x = np.asarray(blk, dtype=np.float64)
        B, n, fs = BLOCK, NFFT, self.fs
        wg = self.win_gain
        raw = x
        if wg <= 1e-3:                                     # muted. Otherwise the cable carries the song at full
            x = np.zeros_like(x)                           # level whatever the slider says: it is applied at the end
        mono_blk = x.mean(axis=1)
        pw = float(np.mean(mono_blk ** 2))
        muted = wg <= 1e-3
        if abs(20 * math.log10(max(wg, 1e-6) / max(self.wg_last, 1e-6))) > 0.3:
            self.vol_hold = int(0.5 * fs / B)
            if self.p_hist:
                self.p_in = self.p_hist[0]
                self.p_hist.clear()
        self.wg_last = wg
        sound = (not muted) and 10 * math.log10(pw / (wg * wg) + 1e-20) > SILENT_DB
        self.sound = sound
        level_ok = False
        if self.force is not None:
            self.state = "ghost"
            level_ok = sound
        elif self.vol_hold > 0:
            self.vol_hold -= 1
            if sound:
                self._update_state(True)
        elif not muted:
            self._update_state(sound)
            level_ok = sound

        fr = self.frames
        fr[:, :-B] = fr[:, B:]
        fr[0, -B:] = mono_blk
        fr[1, -B:] = self.rng.standard_normal(B)
        fr[2, -B:] = self.rng.standard_normal(B)
        fr[3, -B:] = self.rng.standard_normal(B)
        fr[4, -B:] = self.rng.standard_normal(B)
        fr[5, -B:] = (x[:, 0] - x[:, 1]) / 2
        self.music[:-B] = self.music[B:]
        self.music[-B:] = raw

        # --- stressor state for this block ---
        mode, ta, tb, tx, wob = self._targets()
        if self.state == "ghost":
            step = PSI_RATE * B / fs
            self.psi_a += max(-step, min(step, ta - self.psi_a))
            self.psi_b += max(-step, min(step, tb - self.psi_b))
            rstep = ROOM_RATE * B / fs
            self.room_cur += max(-rstep, min(rstep, tx - self.room_cur))
            if self.force is not None and "psi" in self.force and self.nblocks == 0:
                self.psi_a, self.psi_b = ta, tb                   # tests start in place
                self.room_cur = tx
            if sound and mode is not None:
                self.mode_samples[mode] = self.mode_samples.get(mode, 0) + B
                if self.speed_r > 0:
                    self.mode_samples["speed"] = self.mode_samples.get("speed", 0) + B
            self.gt += B
            self.mode = mode
        self._drop_step(ta, tb, sound)
        pa, pb = self.psi_a + wob, self.psi_b + wob

        # --- analysis ---
        S = np.fft.rfft(fr * self.win, axis=1)
        Ml = S[0, :self.KA]
        Nz = S[1] * self.shape
        p2 = Ml.real ** 2 + Ml.imag ** 2
        mdb = 10 * np.log10(p2 + 1e-18)
        k = 7
        c = np.concatenate([[0.0], np.cumsum(np.pad(mdb, k, mode="edge"))])
        env = (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
        peak = np.clip((mdb[:self.K] - env[:self.K] - 2.0) / 8.0, 0, 1)
        fdb = 10 * math.log10(float(np.mean(p2[self.band_lo])) + 1e-18)
        self.loud = fdb if fdb > self.loud else self.loud - (10.0 / 30.0) * B / fs
        gate = min(1.0, max(0.0, (fdb - (self.loud - 35)) / 15))
        wfl = self.wf_sep_lo if mode == "sep" else self.wf_lo
        new = gate * peak * wfl
        if self.centre:                                    # option: favour what is panned to the centre
            sd = S[5, :self.K]
            ps = sd.real ** 2 + sd.imag ** 2
            cw = p2[:self.K] / (p2[:self.K] + ps + 1e-18)
            new = new * ((1.0 - CENTRE_DEPTH) + CENTRE_DEPTH * cw * cw)
        self.wsum += new - self.ws.pop(0)
        self.ws.append(new)
        if self.nblocks % 4096 == 0:
            self.wsum = sum(self.ws)
        wfast = (self.ws[-1] + self.ws[-2] + self.ws[-3]) / FAST_N
        wmean = np.where(self.fast, wfast, self.wsum / len(self.ws))
        # beat channel: a hit = new energy spread evenly over 200-6000 Hz (a drum); a note's new energy
        # sits in a few harmonics. Evenness = flatness (geometric / arithmetic mean) of the rise in
        # power against TR_LAG frames ago, bands smoothed over TR_SMOOTH bins.
        Pf = S[0].real ** 2 + S[0].imag ** 2
        sp = np.convolve(Pf[self.det], self.ker, mode="same")
        old = self.det_hist.pop(0)
        self.det_hist.append(sp)
        pf = np.maximum(0.0, sp - old)
        m = float(np.mean(pf))
        o = 0.0
        if m > 0:
            eps = 1e-3 * m
            flat = math.exp(float(np.mean(np.log(pf + eps)))) / (m + eps)
            rise = 10 * math.log10((float(np.sum(sp)) + 1e-18) / (float(np.sum(old)) + 1e-18))
            o = (min(1.0, max(0.0, (flat - TR_FLAT) / 0.2)) * min(1.0, max(0.0, (rise - TR_RISE) / 4.0))
                 * gate)
        self.tr_b = max(self.tr_b * self.d_tr, o)
        wmean = np.maximum(wmean, (TR_DEPTH * self.tr_b) * wfl)
        # high texture: the song's energy above 2 kHz jumping above its running level (hats, "s")
        rdb = max(-100.0, 10 * math.log10(float(np.mean(Pf[self.reg_hi])) + 1e-18))
        o = min(1.0, max(0.0, (rdb - self.hi_avg - 2.0) / 8.0)) * gate
        self.tr_h = max(self.tr_h * self.d_hb, o)
        self.hi_avg += self.a_slow * (rdb - self.hi_avg)
        hb = HB_DEPTH * self.tr_h
        if self.drop_g < 1.0:                              # gap mode: the ghost fades out and back
            wmean = wmean * self.drop_g
            hb = hb * self.drop_g
        bass = self._bass_bins(peak)
        psi = np.where(bass, pa, pb)
        theta = psi * wmean

        # --- left / right hiss: shared part (+ ghost turn on the right) and private parts (room) ---
        xr = min(1.0, max(0.0, self.room_cur))
        ca, cb = math.sqrt(1.0 - xr), math.sqrt(xr)
        LR = np.empty((2, Nz.shape[0]), dtype=complex)
        LR[0] = Nz
        LR[1] = Nz
        LR[1, :self.K] *= np.exp(1j * theta)
        if cb > 0:
            LR *= ca
            LR[0] += cb * S[2] * self.shape
            LR[1] += cb * S[3] * self.shape
        if hb > 0:                                         # high texture: right ear's top swapped in part
            hk = hb * self.hw
            LR[1] = np.sqrt(1.0 - hk) * LR[1] + np.sqrt(hk) * (S[4] * self.shape)
        out2 = np.fft.irfft(LR, n, axis=1)
        out2 *= self.win
        self.acc += out2
        ghost = (self.acc[:, :B] * self.norm).T
        self.acc[:, :-B] = self.acc[:, B:]
        self.acc[:, -B:] = 0
        real = self.music[:B]

        # --- loudness levelling of the real song ---
        if level_ok:
            early = self.t - self.song_start < 3 * fs
            tau = 0.5 if early else 3.0
            if early and pw > self.p_in:
                tau = 0.05
            a = 1 - math.exp(-B / fs / tau)
            if self.snap:
                self.p_in, self.snap = pw, False
            else:
                self.p_in += a * (pw - self.p_in)
        self.p_hist.append(self.p_in)
        if len(self.p_hist) > 13:
            self.p_hist.pop(0)
        g_target = min(10.0 / max(wg, 1e-3), max(0.1, LEVEL / math.sqrt(self.p_in + 1e-12)))
        g_new = self.gain + 0.1 * (g_target - self.gain)
        if self.t - self.song_start < B and level_ok:
            g_new = g_target

        # --- switches ---
        want_mix = 0.0 if self.state == "ghost" else 1.0
        want_hiss = 0.0 if self.state == "quiet" else 1.0
        if self.force is not None and self.nblocks == 0:
            self.mix, self.hiss_amp = 0.0, 1.0
        step = B / (SWITCH * fs)
        mix_new = self.mix + max(-step, min(step, want_mix - self.mix))
        hiss_new = self.hiss_amp + max(-step / 3, min(step / 3, want_hiss - self.hiss_amp))
        r = self.ramp[:, None]
        mix = self.mix + (mix_new - self.mix) * r
        hamp = self.hiss_amp + (hiss_new - self.hiss_amp) * r
        gain = self.gain + (g_new - self.gain) * r
        wramp = (self.win_prev + (wg - self.win_prev) * self.ramp1)[:, None]
        y = (np.cos(mix * np.pi / 2) * hamp * self.hiss_scale * ghost * wramp
             + np.sin(mix * np.pi / 2) * gain * real * wramp)
        pk = float(np.max(np.abs(y))) / (wg if (wg > 1e-3 and self.vol_hold == 0) else 1.0)
        lim_target = min(1.0, 0.97 / pk) if pk > 0 else 1.0
        lim_new = lim_target if lim_target < self.limit else self.limit + 0.01 * (1.0 - self.limit)
        lim = np.minimum((self.limit + (lim_new - self.limit) * self.ramp1)[:, None], lim_target)
        y = y * lim
        v_new = 10 ** (self.vol_db / 20)
        y = y * (self.vol + (v_new - self.vol) * self.ramp1)[:, None]
        self.vol, self.win_prev = v_new, wg
        self.mix, self.hiss_amp, self.gain, self.limit = mix_new, hiss_new, g_new, lim_new
        self.t += B
        self.cpu_ns += time.perf_counter_ns() - t0
        self.blocks += 1
        self.nblocks += 1
        return y.astype(np.float32)

    def take_minutes(self):
        """Ghost minutes per mode (and 'speed') since the last call."""
        out = {k: v / self.fs / 60.0 for k, v in self.mode_samples.items() if v}
        self.mode_samples = {}
        return out

    def status(self):
        now = self.t / self.fs
        if self.state == "ghost":
            nxt = "next reveal in %2.0f s" % max(0, self.next_reveal - now)
        elif self.state == "reveal":
            nxt = "real song for %2.0f s" % max(0, self.until - now)
        else:
            nxt = "waiting for sound"
        cpu = self.cpu_ns / max(1, self.blocks) / 1e9 / (BLOCK / self.fs) * 100
        self.cpu_ns = 0
        self.blocks = 0
        return dict(state=self.state, next=nxt, gain_db=20 * math.log10(max(self.gain, 1e-9)), cpu=cpu,
                    mode=self.mode or "-")
