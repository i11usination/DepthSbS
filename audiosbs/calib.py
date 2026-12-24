"""AudioSbS calibration test (a window): finds your limit for each stressor, so ghost mode trains just inside it.

Three tests. Each trial plays two short clips of ghost music (each ear only hiss); you pick the clip that
has the thing asked for. It gets harder while you are right and easier when you miss, and settles where
you are right about 4 times in 5. Fully self-paced: nothing plays until you press Play.
Results go to audiosbs_data/ghost_tests.json.
Close ghost mode first: both would play to the earbuds at once.
  Opened from the AudioSbS window (Calibration test).
"""
import datetime as dt
import math
import os
import sys
import threading
import tkinter as tk
import traceback
from tkinter import ttk

import numpy as np

from . import audio_io, paths  # noqa: E402
from . import levels as ghost_levels  # noqa: E402
from .engine import BLOCK, D_MAX, PSI0, SEP_MAX, SEP_MIN, GhostEngine  # noqa: E402

PI = math.pi
CLIP, WARM, GAP = 1.8, 0.35, 0.7  # seconds heard per clip; seconds rendered first and dropped; pause between
SCALE = [0, 2, 4, 7, 9]           # pentatonic steps
BG, FG, ACC, DIM, OK, WARN = "#16181d", "#e8e8e8", "#7fb3ff", "#aaaaaa", "#78dc8c", "#ff9a80"
ORDER = ("room", "place", "sep")
TESTS = {
    # key: (question, start, easy bound, hard bound, harder when the value goes up?)
    "room": ("Which clip had the TUNE (a melody), not a jumble of random notes?", 0.15, 0.02, 0.95, True),
    "place": ("In which clip was the tune further OUT to the side?", 0.5 * PI, D_MAX, 0.02 * PI, False),
    "sep": ("In which clip were the bass and the melody SPLIT (coming from two different places)?",
            0.7 * PI, SEP_MAX, SEP_MIN, False),
}
EXPLAIN = {
    "room": "What you hear: in both clips each ear gets only hiss; the music lives in the difference "
            "between your ears, as in ghost mode. In ONE clip the hidden sound is a tune: a melody that "
            "steps along with a bass under it. In the OTHER clip it is a jumble: fast random notes.\n\n"
            "What makes it harder: the hiss is made 'roomy' (your two ears get less alike), which buries "
            "the ghost. Each time you are right a few times in a row, it gets roomier.\n\n"
            "Listen for: which clip has something you could hum along to.",
    "place": "What you hear: both clips have the same ghost tune, off to one side (left or right, the "
             "same side in both clips of a trial). In ONE clip it sits further out toward that ear; in the "
             "OTHER it sits closer to the middle.\n\n"
             "What makes it harder: the two positions move closer together as you get it right.\n\n"
             "Listen for: where the tune seems to be inside your head; which one is further out.",
    "sep": "What you hear: both clips have a ghost tune with a bass line; the melody sits off to one side. "
           "In ONE clip the bass sits on the OTHER side of your head, so the tune feels split in two. "
           "In the OTHER clip bass and melody sit together on the same side.\n\n"
           "What makes it harder: bass and melody both move toward the middle as you get it right.\n\n"
           "Listen for: the low notes. Are they with the melody, or somewhere else in your head?",
}
EXAMPLE = {"room": "Clip %d had the tune; the other was the jumble.",
           "place": "Clip %d had the tune further out.",
           "sep": "Clip %d was split (bass and melody in different places)."}


def _log_error(what):
    """This window has no console: failures go to logs/audiosbs_test_errors.log."""
    with open(os.path.join(paths.LOGS, "audiosbs_test_errors.log"), "a", encoding="utf-8") as f:
        f.write("%s  %s\n%s\n" % (dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), what, traceback.format_exc()))


# ---------- sounds ----------
def tone(f0, secs, fs, nh, decay):
    t = np.arange(int(secs * fs)) / fs
    return sum(np.sin(2 * PI * h * f0 * t) / h for h in range(1, nh + 1)) * np.exp(-t / decay)


def song(rng, fs, secs, note_len):
    """Melody (262-784 Hz) with a bass line (65-131 Hz). note_len 0.28 = a tune, 0.06 = random notes."""
    n = int((secs + WARM) * fs)
    mel = np.zeros(n)
    bas = np.zeros(n)
    pos = 0
    while pos < n:
        ln = int(note_len * fs * rng.uniform(0.9, 1.1))
        st = rng.integers(0, 3)
        f0 = 261.6 * 2 ** ((12 * st + SCALE[rng.integers(0, 5)]) / 12) * (1 if st < 2 else 0.75)
        seg = tone(f0, ln / fs, fs, 6, 0.6)[: n - pos]
        mel[pos:pos + len(seg)] += seg
        pos += ln
    pos = 0
    while pos < n:
        ln = int(max(note_len * 2, 0.06) * fs)
        fb = 65.4 * 2 ** (SCALE[rng.integers(0, 5)] / 12)
        seg = tone(fb, ln / fs, fs, 4, 1.0)[: n - pos]
        bas[pos:pos + len(seg)] += seg
        pos += ln
    x = mel + 0.9 * bas
    return x * 0.1 / math.sqrt(np.mean(x ** 2))


def render(fs, x, force, seed, secs=CLIP):
    e = GhostEngine(fs, seed=seed)
    e.force = force
    nb = len(x) // BLOCK
    inp = np.stack([x[: nb * BLOCK]] * 2, axis=1).astype(np.float32)
    out = np.concatenate([e.process(inp[i * BLOCK:(i + 1) * BLOCK]) for i in range(nb)])
    out = out[int(WARM * fs): int(WARM * fs) + int(secs * fs)]
    fade = int(0.03 * fs)
    ramp = np.linspace(0, 1, fade)[:, None]
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out


def make_trial(key, v, fs, rng):
    """(clip 1, clip 2, correct answer 1/2)."""
    seed = int(rng.integers(0, 2 ** 31))
    tune = song(rng, fs, CLIP, 0.28)
    s = 1.0 if rng.random() < 0.5 else -1.0
    if key == "room":
        a = render(fs, tune, dict(psi=(PI, PI), x=v), seed)
        b = render(fs, song(rng, fs, CLIP, 0.06), dict(psi=(PI, PI), x=v), seed + 1)
    elif key == "place":
        a = render(fs, tune, dict(psi=(s * (PSI0 + v / 2),) * 2), seed)
        b = render(fs, tune, dict(psi=(s * (PSI0 - v / 2),) * 2), seed + 1)
    elif key == "sep":
        a = render(fs, tune, dict(psi=(-s * v / 2, s * v / 2), mode="sep"), seed)         # v apart
        b = render(fs, tune, dict(psi=(s * v / 2, s * v / 2), mode="sep"), seed + 1)      # same strength, one place
    if rng.random() < 0.5:
        return a, b, 1
    return b, a, 2


def example_value(key):
    return {"room": 0.03, "place": D_MAX, "sep": SEP_MAX}[key]


# ---------- the staircase (3 right in a row = harder, 1 miss = easier; ~79% correct) ----------
class Staircase:
    def __init__(self, key):
        self.key = key
        _, self.v, self.easy, hard, self.up_harder = TESTS[key]
        self.lo, self.hi = min(self.easy, hard), max(self.easy, hard)
        self.step, self.run, self.last_dir = 1.5, 0, 0
        self.revs, self.trials = [], []
        self.wrong_at_easy = 0
        self.gave_up = False

    def done(self):
        return self.gave_up or len(self.revs) >= 8 or len(self.trials) >= 45

    def update(self, ok):
        self.trials.append((round(self.v, 5), ok))
        at_easy = abs(self.v - self.easy) < 1e-9          # was THIS trial at the easiest setting?
        move = 0
        if ok:
            self.run += 1
            if self.run == 3:
                self.run, move = 0, 1
        else:
            self.run, move = 0, -1
        if move:
            if self.last_dir and move != self.last_dir:
                self.revs.append(self.v)
                if len(self.revs) == 2:
                    self.step = 1.25
            self.last_dir = move
            grow = ((move == 1) == self.up_harder)
            self.v = self.v * self.step if grow else self.v / self.step
            self.v = min(self.hi, max(self.lo, self.v))
        if not ok and at_easy:
            self.wrong_at_easy += 1
            if self.wrong_at_easy >= 4:
                self.gave_up = True

    def result(self):
        k = self.key
        base = dict(unit=ghost_levels.UNITS[k], title=ghost_levels.TITLES[k], trials=len(self.trials),
                    log=[[v, int(ok)] for v, ok in self.trials])      # every trial: size, right/wrong
        if k == "sep":
            base["way"] = ghost_levels.SEP_WAY
        if self.gave_up:
            return dict(base, threshold=self.easy, reversals=[], note="not heard at easiest")
        use = self.revs[-6:] if len(self.revs) >= 4 else [self.v]
        return dict(base, threshold=float(math.exp(np.mean(np.log(use)))),
                    reversals=[round(r, 5) for r in self.revs],
                    note="" if len(self.revs) >= 4 else "few turns; rough")


def describe(key, r):
    thr = r["threshold"]
    if key in ("place", "sep"):
        txt = "smallest gap you can tell apart: %.2f pi between the two ghost positions" % (thr / PI)
        if key == "sep" and thr <= SEP_MIN * 1.0001:
            return "%s: %s, %d trials  (the smallest there is: well done)" % (ghost_levels.TITLES[key], txt, r["trials"])
    else:
        txt = "you still hear the tune with the ears' match down to %.2f" % (1 - thr)
    note = {"not heard at easiest": "  (not heard even at the easiest setting; the easiest size is used)",
            "few turns; rough": "  (few turns; a rough value)"}.get(r.get("note"), "")
    return "%s: %s, %d trials%s" % (ghost_levels.TITLES[key], txt, r["trials"], note)


# ---------- the window ----------
class App:
    def __init__(self, root, on_close=None):
        self.root, self.on_close = root, on_close
        root.title("AudioSbS calibration test")
        root.geometry("900x640")
        root.configure(bg=BG)
        root.report_callback_exception = lambda *e: _log_error("error in window: %r" % (e[1],))
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.bind("<Key>", self._key)
        self.rng = np.random.default_rng()
        self.player = None
        self.keys = {}
        self.busy = False
        self.results = {}
        self.start_screen()

    # ui helpers
    def clear(self):
        for w in self.root.winfo_children():
            w.destroy()
        self.keys = {}

    def label(self, text, size=12, color=FG, pady=6, bold=False, parent=None):
        w = tk.Label(parent or self.root, text=text, bg=BG, fg=color, wraplength=840, justify="left",
                     font=("Segoe UI", size, "bold" if bold else "normal"))
        w.pack(pady=pady, padx=24, anchor="w")
        return w

    def button(self, text, cmd, parent=None, big=False):
        b = tk.Button(parent or self.root, text=text, command=cmd, font=("Segoe UI", 14 if big else 12),
                      bg="#2a2f3a", fg=FG, activebackground="#3a4150", activeforeground=FG,
                      disabledforeground="#555b66", relief="flat", padx=16, pady=8)
        b.pack(side="left", padx=8) if parent else b.pack(pady=8, padx=24, anchor="w")
        return b

    def row(self):
        fr = tk.Frame(self.root, bg=BG)
        fr.pack(padx=16, pady=8, anchor="w")
        return fr

    def _key(self, e):
        k = e.keysym.lower()
        if k in self.keys:
            self.keys[k]()

    def quit(self):
        if self.player:
            self.player.close()
        self.root.destroy()
        if self.on_close:
            self.on_close()

    # screens
    def start_screen(self):
        self.clear()
        self.label("AudioSbS calibration test", 20, ACC, bold=True)
        self.label("This finds how far each of your three ghost-mode stressors can go before you lose it. "
                   "Ghost mode then trains just inside those limits.", 12)
        self.label("How each trial works:\n"
                   "  1. Press Play (or Space). You hear clip 1, a short pause, then clip 2.\n"
                   "  2. Pick 1 or 2 (buttons or keys). Replay as often as you like before answering.\n"
                   "  3. Nothing plays until Play is pressed again.\n\n"
                   "It gets harder while you are right and easier when you miss, so near the end many "
                   "trials will feel like a coin flip. If unsure, guess. "
                   "Each test takes about 25-45 trials (3-5 minutes).", 12)
        self.label("Before you start: close ghost mode if it is running, sit somewhere quiet, both earbuds "
                   "in, volume as for music.", 12, WARN)
        self.outs = audio_io.outputs()
        names = ["%s  (%d Hz)" % (n, fs) for _, n, fs in self.outs]
        self.label("Earphones:", 12)
        self.dev = ttk.Combobox(self.root, values=names, state="readonly", width=70)
        self.dev.pack(padx=24, anchor="w")
        want = paths.settings().get("output")
        idx = next((i for i, (_, n, _) in enumerate(self.outs) if n == want),
                   next((i for i, (_, n, _) in enumerate(self.outs) if audio_io.is_bluetooth(n)), 0))
        if self.outs:
            self.dev.current(idx)
        self.label("Which tests?", 12)
        fr = self.row()
        self.button("All three (about 12 minutes)", lambda: self.begin(list(ORDER)), fr)
        fr2 = self.row()
        for k in ORDER:
            self.button(ghost_levels.TITLES[k].split(" (")[0], lambda k=k: self.begin([k]), fr2)
        try:
            for f in (ghost_levels.TESTS, ghost_levels.PROGRESS):
                paths.load_json(f)                        # a damaged file is replaced by its copy here
                paths.keep_copy(f)
        except OSError:
            pass
        self.msg = self.label("  ".join(paths.notes), 11, WARN)

    def begin(self, keys):
        if not self.outs:
            self.msg.config(text="No earphones found.")
            return
        i, name, fs = self.outs[self.dev.current()]
        try:
            if self.player:
                self.player.close()
            self.player = audio_io.Player(i, fs)
        except Exception as e:
            self.msg.config(text="Could not open that output: %s" % e)
            return
        self.dev_name, self.fs = name, fs
        self.queue = list(keys)
        self.total = len(keys)
        self.t_start = dt.datetime.now()
        self.intro_screen()

    def intro_screen(self):
        self.key = self.queue[0]
        k = self.key
        self.clear()
        self.label("Test %d of %d" % (self.total - len(self.queue) + 1, self.total), 11, DIM)
        self.label(ghost_levels.TITLES[k], 18, ACC, bold=True)
        self.label(EXPLAIN[k], 12)
        self.label("The question in every trial:  " + TESTS[k][0], 12, ACC)
        self.label("First hear an easy example (the answer is shown after). Repeat as needed, "
                   "then start the test.", 11, DIM)
        fr = self.row()
        self.ex_btn = self.button("Play example", self.play_example, fr)
        self.go_btn = self.button("Start the test", self.start_trials, fr)
        self.button("Skip this test", self.skip_test, fr)
        self.status = self.label("", 12, FG)

    def _prepare(self, v, then):
        """Render a trial in the background (about half a second), then call then(c1, c2, ans)."""
        self.busy = True
        self.status.config(text="Preparing the clips ...")
        box = {}

        def work():
            try:
                box["r"] = make_trial(self.key, v, self.fs, self.rng)
            except Exception as e:  # noqa: BLE001
                _log_error("render failed")
                box["e"] = e

        th = threading.Thread(target=work, daemon=True)
        th.start()

        def poll():
            if th.is_alive():
                self.root.after(30, poll)
            elif "e" in box:
                self.busy = False
                self.status.config(text="Could not make the clips: %s" % box["e"], fg=WARN)
            else:
                then(*box["r"])
        poll()

    def _play(self, c1, c2, done):
        """Play clip 1, a pause, clip 2; show which is playing; call done() at the end."""
        gap = np.zeros((int(GAP * self.fs), 2), np.float32)
        self.player.play(np.concatenate([c1, gap, c2]))
        self.busy = True
        t1 = int(len(c1) / self.fs * 1000)
        t2 = t1 + int(GAP * 1000)
        t3 = t2 + int(len(c2) / self.fs * 1000)
        self.status.config(text="Playing clip 1 ...", fg=ACC)
        self.root.after(t1, lambda: self.status.config(text="(pause)", fg=DIM))
        self.root.after(t2, lambda: self.status.config(text="Playing clip 2 ...", fg=ACC))

        def end():
            self.busy = False
            done()
        self.root.after(t3 + 150, end)

    def play_example(self):
        if self.busy:
            return
        self.ex_btn.config(state="disabled")
        self.go_btn.config(state="disabled")

        def ready(c1, c2, ans):
            def done():
                self.status.config(text="Example: " + (EXAMPLE[self.key] % ans), fg=OK)
                self.ex_btn.config(state="normal", text="Play another example")
                self.go_btn.config(state="normal")
            self._play(c1, c2, done)
        self._prepare(example_value(self.key), ready)

    def skip_test(self):
        if self.busy:
            return
        self.queue.pop(0)
        self.after_test()

    def start_trials(self):
        if self.busy:
            return
        self.stair = Staircase(self.key)
        self.trial_screen()

    def trial_screen(self):
        k = self.key
        self.clear()
        self.label(ghost_levels.TITLES[k], 16, ACC, bold=True)
        self.label(TESTS[k][0], 14, FG)
        self.count = self.label("", 11, DIM)
        fr = self.row()
        self.play_btn = self.button("Play  (Space)", self.play_trial, fr, big=True)
        fr2 = self.row()
        self.b1 = self.button("  Clip 1  ", lambda: self.answer(1), fr2, big=True)
        self.b2 = self.button("  Clip 2  ", lambda: self.answer(2), fr2, big=True)
        self.status = self.label("", 12, FG)
        self.label("Esc stops this test (nothing saved for it).", 10, DIM)
        fr3 = self.row()
        self.button("Stop this test", self.stop_test, fr3)
        self.clips = None
        self.new_trial()

    def new_trial(self):
        self.clips = None
        n = len(self.stair.trials) + 1
        self.count.config(text="Trial %d   (this test ends after about 25-45 trials)" % n)
        self.play_btn.config(text="Play  (Space)", state="normal")
        for b in (self.b1, self.b2):
            b.config(state="disabled")
        self.status.config(text="Press Play.", fg=DIM)
        self.keys = {"space": self.play_trial, "escape": self.stop_test}

    def play_trial(self):
        if self.busy:
            return
        self.play_btn.config(state="disabled")
        for b in (self.b1, self.b2):
            b.config(state="disabled")

        def go(c1, c2, ans):
            self.clips = (c1, c2, ans)
            self._play(c1, c2, self.ask)
        if self.clips:
            go(*self.clips)                 # replay the same pair
        else:
            self._prepare(self.stair.v, go)

    def ask(self):
        self.status.config(text="Press 1 or 2 (or replay).", fg=FG)
        self.play_btn.config(text="Replay  (Space)", state="normal")
        for b in (self.b1, self.b2):
            b.config(state="normal")
        self.keys = {"1": lambda: self.answer(1), "2": lambda: self.answer(2),
                     "kp_1": lambda: self.answer(1), "kp_2": lambda: self.answer(2),
                     "space": self.play_trial, "escape": self.stop_test}

    def answer(self, which):
        if self.busy or not self.clips:
            return
        self.stair.update(which == self.clips[2])
        if self.stair.done():
            self.results[self.key] = self.stair.result()
            self.queue.pop(0)
            return self.test_done()
        self.new_trial()

    def stop_test(self):
        if self.busy:
            self.player.stop()
            self.busy = False
        self.queue.pop(0)
        self.after_test(stopped=True)

    def test_done(self):
        k = self.key
        self.clear()
        self.label(ghost_levels.TITLES[k] + " - done", 18, ACC, bold=True)
        self.label(describe(k, self.results[k]), 12)
        self.save_or_retry()

    def save_or_retry(self):
        try:
            self.save()
        except OSError:                                   # another program has the file open
            _log_error("could not save")
            self.label("Could not save this result yet: another program has the file open. Close it, then press "
                       "the button. Your result is still here.", 12, WARN)
            fr = self.row()

            def again():
                self.clear()
                self.save_or_retry()
            self.button("Save again", again, fr)
            return
        self.label("Saved.", 11, DIM)
        self.next_or_finish()

    def after_test(self, stopped=False):
        self.clear()
        if stopped:
            self.label("Stopped. Nothing was saved for that test.", 12, WARN)
        self.next_or_finish()

    def next_or_finish(self):
        if self.queue:
            self.label("Next: %s." % ghost_levels.TITLES[self.queue[0]], 12)
            self.keys = {}
            self.button("Go to the next test", self.intro_screen)
            self.button("Finish here", self.finish)
        else:
            self.finish()

    def save(self):
        """Saves after each finished test, so a later stop loses nothing."""
        rec = dict(date=self.t_start.isoformat(timespec="seconds"), device="pc", output=self.dev_name,
                   fs=self.fs, results=dict(self.results))
        ghost_levels.add_test(rec)

    def finish(self):
        self.clear()
        self.label("All done", 20, ACC, bold=True)
        if self.results:
            for k in ORDER:
                if k in self.results:
                    self.label(describe(k, self.results[k]), 12)
            self.label("Saved. Ghost mode uses these from its next start; each limit is the middle of your "
                       "newest 3 tests, so one off day does not move it much.", 11, DIM)
        else:
            self.label("No test was finished, so nothing was saved.", 12)
        self.button("Close", self.quit)


def main():
    paths.set_above_normal_priority()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
