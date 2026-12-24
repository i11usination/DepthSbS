"""The AudioSbS window: start/stop ghost mode, all settings in plain words, the calibration test, the gap
test and the listening record. Same layout as the DepthSbS window."""
import csv
import ctypes
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import audio_io, paths
from . import levels as ghost_levels

STRESSOR_INFO = [
    ("room", "Room", "the hiss in the two ears becomes partly independent, like a roomy space"),
    ("place", "Place", "the tune sits to one side and glides between two positions"),
    ("sep", "Separation", "the bass sits on one side, the melody on the other"),
]
KEY_INFO = [("break", "Space", "I heard a break (gap test)"),
            ("vol_up", "Up", "Volume trim up 2 dB"),
            ("vol_down", "Down", "Volume trim down 2 dB")]

ROWS = {
    "plan": [
        ("stressor_minutes", ("float", 1, 60, 1), "Minutes per mode",
         "Minutes of ghost listening each mode lasts before the next one."),
        ("gap", "bool", "Gap mode",
         "In Room and Separation the ghost stops briefly every 4-8 s, so your brain learns to fill the break in. "
         "0.10 s until the gap test sets your own length."),
        ("gap_step_back", "bool", "'Breaks showing' button",
         "Adds a button that makes the gaps 15% shorter when you start to notice them (type Confirm to use it)."),
    ],
    "sound": [
        ("volume_db", ("float", -60, 0, 1), "Volume trim (dB)",
         "Added to the normal Windows volume, which keeps working as usual."),
        ("reveal_start", ("float", 0, 60, 1), "Real song at a new song (seconds)",
         "Each new song plays normally this long first, then turns to ghost."),
        ("reveal_short", ("float", 0, 30, 1), "Short real-song moments (seconds)",
         "The real song comes back this long now and then, as a reference."),
        ("reveal_gap_min", ("float", 5, 300, 5), "Ghost between real moments, from (seconds)", ""),
        ("reveal_gap_max", ("float", 5, 300, 5), "... to (seconds)",
         "The short real moments come at a random time in this range."),
    ],
    "difficulty": [
        ("minutes_per_level", ("float", 5, 600, 5), "Minutes per level",
         "Listening minutes in a mode before it gets one level harder (levels 0 to 8; "
         "level 8 = your measured limit)."),
    ],
    "more": [
        ("start_on_open", "bool", "Start ghost mode when this window opens", ""),
    ],
}


class Scroll(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, padding=10)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")


HELP = {
    "calib": (
        "Calibration test",
        "What it is for\n"
        "Each training mode (Room, Place, Separation) has a setting that makes the hidden song harder to follow. "
        "This test finds, for each mode, the hardest setting at which you still pick the right clip about 4 times "
        "in 5. That is your limit.\n\n"
        "How training uses it\n"
        "Each mode starts well inside your limit (easier) and gets one level harder per hour of listening in that "
        "mode, reaching your limit at level 8. Until you take the test, standard starting values are used. "
        "Taking it is advised: training then fits your own ears, and each new test shows how far you have come.\n\n"
        "How it works\n"
        "Each trial plays clip 1, a short pause, then clip 2. Pick the one the question asks for (buttons or the "
        "1 / 2 keys). Replay as often as needed. It gets harder after right answers and easier after wrong ones, "
        "so near the end many trials feel like a guess; answer anyway.\n"
        "Three tests, about 4 minutes each. Ghost mode stops while it runs.\n\n"
        "When\n"
        "Before your first sessions, then every few weeks. Each limit is the middle of your 3 "
        "newest tests, so one tired or lucky test changes little. A test that went wrong can be removed in "
        "the Progress tab.\n"
        "Separation works differently since version 1.1: take its test again. Older Separation tests count only "
        "until the first new one."),
    "gap": (
        "Gap test",
        "What it is for\n"
        "In Room and Separation, gap mode stops the hidden song for a moment every 4 to 8 seconds while the hiss "
        "carries on. Your brain "
        "learns to carry the song through the break. This test finds the longest break you mostly don't notice: "
        "your edge.\n\n"
        "How training uses it\n"
        "Before the test, breaks are 0.10 s. After it, breaks start at your edge and grow 5% per hour of "
        "listening with gap mode on. A later test never lowers your edge. Taking it is advised: it fits the "
        "breaks to you and shows your progress. A test that went wrong can be removed in the Progress tab.\n\n"
        "How it works\n"
        "Start ghost mode and play music you like, then press Gap test. Listen as usual and press Space (or "
        "'I heard a break') whenever you hear a break. The breaks get longer while you miss them and shorter when "
        "you hear them, and settle where you notice about 1 in 5. Some moments have no break at all; pressing on "
        "too many of those cancels the test. While no music plays the test waits. It ends by itself after a few "
        "minutes."),
    "ghost": (
        "Ghost mode",
        "Play your own music as usual (any player, browser or app). AudioSbS turns it into ghost music: each "
        "ear hears only a soft hiss, and the song is hidden in the difference between the ears, so only the "
        "brain's comparison of the two ears hears it. It sounds like a faint tune inside your head, like a "
        "song heard through a wall.\n\n"
        "Each new song starts real for a few seconds, then turns to ghost. Now and then the real song comes "
        "back for a moment, so you know which tune to listen for (times in the Sound tab).\n\n"
        "The training modes (Training plan tab) take turns, a few minutes each, and each gets harder with "
        "your listening hours.\n\n"
        "Nothing heard: the Windows sound output must be 'CABLE Input', and the Sound tab must show your "
        "earphones. Use earphones with both in; speakers mix the two ears and the song is lost."),
    "plan": (
        "Training modes",
        "Each mode makes the hidden song harder to follow in its own way. They take turns, one at a time, "
        "for the minutes set below.\n\n"
        "Room: the hiss in the two ears becomes partly different, like a roomy space, so the song is harder "
        "to pull out.\n"
        "Place: the tune sits to one side and glides between two positions, which move closer together.\n"
        "Separation: the bass sits on one side, the melody on the other; both move toward the middle, so they get "
        "harder to keep apart.\n\n"
        "Each mode has levels 0 to 8. Every hour of listening in that mode moves it up one level; level 8 is "
        "your limit from the calibration test (standard starting values until you take it). Gap mode adds "
        "short breaks in the song during Room and Separation."),
    "numbers": (
        "The numbers",
        "Hours: ghost listening in each mode.\n"
        "Level: 0 (easy) to 8 (at your limit); one level per hour in that mode.\n"
        "Limit: the hardest setting where you are right about 4 times in 5, from the calibration test (or a "
        "starting value). Room: how much of the hiss differs between the ears, 0 to 1; higher is harder. "
        "Place and Separation: the distance between the two positions (a timing difference between the ears); lower "
        "is harder.\n\n"
        "Tests: each line is one test with its result: room, place and sep as above; gap = your edge in "
        "seconds (longer is better).\n\n"
        "Progress shows as a rising Room limit and gap edge, and falling Place and Separation limits."),
    "back": (
        "Breaks showing",
        "After a gap test, the breaks in gap mode grow by themselves: 5% longer for every hour of listening "
        "with gap mode on. If they grow to the point where you start noticing them, press this button: the "
        "breaks become 15% shorter, and from there they slowly grow again.\n\n"
        "To make sure it is meant, type Confirm and press Enter. It works at most once every 10 minutes, "
        "never during the gap test, and never below your floor.\n\n"
        "Your floor: after 2 hours of gap mode without stepping back, the length you had 2 hours earlier "
        "becomes your floor, which never falls. It starts at your gap test edge."),
}

ROW_HELP = {"gap_step_back": "back"}   # settings rows with a "?"


class AudioSbSWindow:
    def __init__(self):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        self.root = tk.Tk()
        if getattr(sys, "frozen", False):          # the window shows the exe's own icon
            try:
                self.root.iconbitmap(sys.executable)
            except tk.TclError:                    # some PCs can't read it: keep the plain icon
                pass
        self.root.title("AudioSbS")
        self.root.geometry("800x640")
        self.live = None
        self.left = []                             # stopped sessions whose last minutes couldn't be saved yet
        self.said = queue.Queue()                  # messages from the sound threads
        paths.after_update()
        self.s = paths.settings()
        self.vars, self.dirty, self.ready = {}, set(), False
        self.order = [m for m in self.s["plan_order"]] + [m for m, _, _ in STRESSOR_INFO if m not in self.s["plan_order"]]
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.tabs = {}
        for key, title in (("start", "Start"), ("plan", "1 Training plan"), ("sound", "2 Sound"),
                           ("difficulty", "3 Difficulty"), ("keys", "4 Keys"), ("progress", "5 Progress"),
                           ("more", "More")):
            t = Scroll(nb)
            nb.add(t, text=title)
            self.tabs[key] = t.inner
        self.build_start()
        self.build_plan()
        self.build_sound()
        self.build_difficulty()
        self.build_keys()
        self.build_progress()
        self.rows("more", ROWS["more"])
        bottom = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Save", command=self.save).pack(side="left")
        ttk.Button(bottom, text="Reset all to default", command=self.reset_all).pack(side="left", padx=6)
        self.status = ttk.Label(bottom, text="")
        self.status.pack(side="left", padx=12)
        self.root.bind("<KeyPress>", self.key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(200, lambda: setattr(self, "ready", True))
        self.root.after(1000, self.tick)
        self.root.after(200, self.show_said)
        if self.s["start_on_open"]:
            self.root.after(400, self.start)

    # ------------------------------------------------------------ rows
    def mark(self, key):
        if self.ready:
            self.dirty.add(key)
            self.status.config(text="Changed: press Save")

    def rows(self, tab, rows, start=0):
        f = self.tabs[tab]
        r = start
        for key, kind, label, help_text in rows:
            v = self.s[key]
            if kind == "bool":
                var = tk.BooleanVar(value=bool(v))
                w = ttk.Checkbutton(f, variable=var)
            else:
                var = tk.StringVar(value="%g" % float(v))
                w = ttk.Spinbox(f, textvariable=var, from_=kind[1], to=kind[2], increment=kind[3], width=8)
            var.trace_add("write", lambda *a, k=key: self.mark(k))
            self.vars[key] = (var, kind)
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=(6, 0))
            w.grid(row=r, column=1, sticky="w", padx=8, pady=(6, 0))
            ttk.Button(f, text="Reset", width=6, command=lambda k=key: self.reset(k)).grid(row=r, column=2, pady=(6, 0))
            if key in ROW_HELP:
                ttk.Button(f, text="?", width=3, command=lambda h=ROW_HELP[key]: self.help(h)).grid(
                    row=r, column=3, sticky="w", padx=2, pady=(6, 0))
            if help_text:
                ttk.Label(f, text=help_text, foreground="#555", wraplength=680).grid(
                    row=r + 1, column=0, columnspan=3, sticky="w")
            r += 2
        return r

    def value(self, key):
        var, kind = self.vars[key]
        if kind == "bool":
            return bool(var.get())
        try:
            return min(kind[2], max(kind[1], float(var.get())))
        except ValueError:
            return self.s[key]

    def reset(self, key):
        var, kind = self.vars[key]
        d = paths.DEFAULTS[key]
        var.set(bool(d) if kind == "bool" else "%g" % float(d))

    def reset_all(self):
        if not messagebox.askyesno("AudioSbS", "Put every setting back to its default?"):
            return
        for k in self.vars:
            self.reset(k)
        self.order = [m for m, _, _ in STRESSOR_INFO]
        for m, v in self.plan_on.items():
            v.set(True)
        self.draw_plan()
        for c, (v, d) in self.key_vars.items():
            v.set(d)
        self.dev.set("")
        self.mark("output")

    # ------------------------------------------------------------ tabs
    def build_start(self):
        f = self.tabs["start"]
        ttk.Label(f, text="AudioSbS", font=("Segoe UI", 16, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(f, text="Turns the music your PC plays into 'ghost' music: each ear hears only a soft hiss, "
                  "and the song is hidden in the difference between your ears, so only your brain's "
                  "comparison of the two ears hears it. Use earphones (both in).", wraplength=700).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(4, 8))
        ttk.Label(f, text="One-time setup: install VB-CABLE (free, vb-audio.com/Cable), restart Windows, then set "
                  "the Windows sound output to 'CABLE Input'. Choose your earphones in the Sound tab.",
                  wraplength=700, foreground="#555").grid(row=2, column=0, columnspan=4, sticky="w", pady=(0, 10))
        sb = ttk.Frame(f)
        sb.grid(row=3, column=0, sticky="w", pady=4)
        self.start_button = ttk.Button(sb, text="Start ghost mode", command=self.toggle)
        self.start_button.pack(side="left")
        ttk.Button(sb, text="?", width=3, command=lambda: self.help("ghost")).pack(side="left", padx=2)
        c = ttk.Frame(f)
        c.grid(row=3, column=1, sticky="w", padx=8)
        ttk.Button(c, text="Calibration test (finds your limits)", command=self.calibrate).pack(side="left")
        ttk.Button(c, text="?", width=3, command=lambda: self.help("calib")).pack(side="left", padx=2)
        self.state_label = ttk.Label(f, text="Ghost mode is off", wraplength=700, justify="left")
        self.state_label.grid(row=4, column=0, columnspan=4, sticky="w", pady=8)
        g = ttk.Frame(f)
        g.grid(row=5, column=0, columnspan=4, sticky="w", pady=4)
        ttk.Button(g, text="Volume -", command=lambda: self.trim(-2)).pack(side="left")
        ttk.Button(g, text="Volume +", command=lambda: self.trim(2)).pack(side="left", padx=4)
        self.gap_test_button = ttk.Button(g, text="Gap test", command=self.gap_test)
        self.gap_test_button.pack(side="left", padx=(12, 0))
        ttk.Button(g, text="?", width=3, command=lambda: self.help("gap")).pack(side="left", padx=(2, 12))
        self.break_button = ttk.Button(g, text="I heard a break", command=self.tap, state="disabled")   # only during a gap test
        self.break_button.pack(side="left")
        self.back_button = ttk.Button(g, text="Breaks showing: shorter gaps", command=self.step_back)
        self.back_help = ttk.Button(g, text="?", width=3, command=lambda: self.help("back"))
        self.show_back()
        self.msg = ttk.Label(f, text="", wraplength=700, justify="left", foreground="#225")
        self.msg.grid(row=6, column=0, columnspan=4, sticky="w", pady=8)
        self.tests_label = ttk.Label(f, text="", wraplength=700, justify="left", foreground="#555")
        self.tests_label.grid(row=7, column=0, columnspan=4, sticky="w", pady=(0, 8))
        self.show_tests()

    def help(self, key):
        title, text = HELP[key]
        messagebox.showinfo(title, text, parent=self.root)

    def show_tests(self):
        """Which tests are taken, and what training uses meanwhile."""
        try:
            from . import gap_test
            tests = ghost_levels.own_tests()
            calib = any(k in (t.get("results") or {}) for t in tests for k in ghost_levels.STRESSORS)
            edge = gap_test.level(tests)
        except Exception:
            return
        self.tests_label.config(text=(
            ("Calibration test: taken. Training uses your limits." if calib else
             "Calibration test: not taken yet. Training uses standard starting values until you take it.") + "\n" +
            ("Gap test: taken. Breaks start at your edge, %.2f s." % edge if edge > 0 else
             "Gap test: not taken yet. Breaks are 0.10 s until you take it.")))

    def build_plan(self):
        f = self.tabs["plan"]
        h = ttk.Frame(f)
        h.grid(row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(h, text="Training modes, in the order they take turns (tick to use):",
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(h, text="?", width=3, command=lambda: self.help("plan")).pack(side="left", padx=6)
        self.plan_frame = ttk.Frame(f)
        self.plan_frame.grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 10))
        self.plan_on = {}
        for m, _, _ in STRESSOR_INFO:
            v = tk.BooleanVar(value=m in self.s["plan_order"])
            v.trace_add("write", lambda *a: self.mark("plan_order"))
            self.plan_on[m] = v
        self.draw_plan()
        self.rows("plan", ROWS["plan"], start=2)

    def draw_plan(self):
        f = self.plan_frame
        for w in f.winfo_children():
            w.destroy()
        info = {m: (lab, why) for m, lab, why in STRESSOR_INFO}
        for i, m in enumerate(self.order):
            ttk.Checkbutton(f, text=info[m][0], variable=self.plan_on[m], width=14).grid(row=2 * i, column=0, sticky="w")
            ttk.Button(f, text="Up", width=4, command=lambda i=i: self.move(i, -1)).grid(row=2 * i, column=1)
            ttk.Button(f, text="Down", width=5, command=lambda i=i: self.move(i, 1)).grid(row=2 * i, column=2)
            ttk.Label(f, text=info[m][1], foreground="#555").grid(row=2 * i + 1, column=0, columnspan=3, sticky="w")

    def move(self, i, d):
        j = i + d
        if 0 <= j < len(self.order):
            self.order[i], self.order[j] = self.order[j], self.order[i]
            self.mark("plan_order")
            self.draw_plan()

    def build_sound(self):
        f = self.tabs["sound"]
        ttk.Label(f, text="Earphones").grid(row=0, column=0, sticky="w")
        self.dev = ttk.Combobox(f, state="readonly", width=50)
        self.list_outputs()
        self.dev.bind("<<ComboboxSelected>>", lambda e: self.mark("output"))
        self.dev.grid(row=0, column=1, columnspan=2, sticky="w", padx=8)
        cable = audio_io.find_cable_input() if self.outs else None
        ttk.Label(f, text="VB-CABLE: " + ("found" if cable else "NOT found (see the Start tab)"),
                  foreground="#555").grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 6))
        self.rows("sound", ROWS["sound"], start=2)

    def list_outputs(self):
        try:
            self.outs = audio_io.outputs()
        except Exception:
            self.outs = []
        self.dev.config(values=[n for _, n, _ in self.outs])
        if "output" not in self.dirty:
            self.dev.set(self.s["output"] if any(n == self.s["output"] for _, n, _ in self.outs) else "")

    def build_difficulty(self):
        f = self.tabs["difficulty"]
        r = self.rows("difficulty", ROWS["difficulty"])
        ttk.Button(f, text="Calibration test", command=self.calibrate).grid(row=r, column=0, sticky="w", pady=10)
        ttk.Label(f, text="The test finds, for each mode, the setting where you are right about 4 times in 5. "
                  "Training then starts easy and reaches that limit at level 8. Each limit is the middle of your "
                  "newest 3 tests.", foreground="#555", wraplength=680).grid(row=r + 1, column=0, columnspan=3, sticky="w")

    def build_keys(self):
        f = self.tabs["keys"]
        ttk.Label(f, text="Keys work while this window is in front. Press Change, then the new key.",
                  foreground="#555").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        self.key_vars = {}
        for r, (cmd, default, label) in enumerate(KEY_INFO, start=1):
            v = tk.StringVar(value=self.s["keys"].get(cmd, default))
            v.trace_add("write", lambda *a: self.mark("keys"))
            self.key_vars[cmd] = (v, default)
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w")
            ttk.Label(f, textvariable=v, width=12).grid(row=r, column=1, sticky="w", padx=8)
            ttk.Button(f, text="Change", command=lambda c=cmd: self.capture_key(c)).grid(row=r, column=2)
            ttk.Button(f, text="Reset", width=6, command=lambda c=cmd: self.key_vars[c][0].set(self.key_vars[c][1])).grid(
                row=r, column=3, padx=4)

    def capture_key(self, cmd):
        top = tk.Toplevel(self.root)
        top.title("New key")
        ttk.Label(top, text="Press the new key now (Esc = cancel).", padding=20).pack()
        top.grab_set()
        top.focus_force()

        def got(e):
            if e.keysym != "Escape":
                self.key_vars[cmd][0].set("Space" if e.keysym == "space" else e.keysym)
            top.destroy()
            return "break"
        top.bind("<KeyPress>", got)

    def build_progress(self):
        f = self.tabs["progress"]
        self.progress = tk.Text(f, width=88, height=12, font=("Consolas", 9))
        self.progress.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="Tests (newest last). A test that went wrong: select it and remove it.").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(8, 2))
        self.test_list = tk.Listbox(f, width=88, height=8, font=("Consolas", 9), exportselection=False)
        self.test_list.grid(row=2, column=0, columnspan=3, sticky="w")
        b = ttk.Frame(f)
        b.grid(row=3, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Button(b, text="Remove selected test", command=self.remove_test).pack(side="left")
        ttk.Button(b, text="Refresh", command=self.fill_progress).pack(side="left", padx=8)
        ttk.Button(b, text="Export tests to a spreadsheet (CSV)", command=self.export).pack(side="left")
        ttk.Button(b, text="?", width=3, command=lambda: self.help("numbers")).pack(side="left", padx=8)
        self.fill_progress()

    def fill_progress(self):
        ghost_levels.MINUTES_PER_LEVEL = max(1.0, float(self.s["minutes_per_level"]))
        try:
            mins = ghost_levels.total_minutes(None)
            lim, src = ghost_levels.limits(None)
            tests = ghost_levels.own_tests()
        except OSError:
            self.write_progress(["Another program has your progress files open. Close it and press Refresh."])
            return
        lines = ["Listening per mode:"]
        for m, lab, _ in STRESSOR_INFO:
            lines.append("  %-11s %6.1f h   level %d of %d   limit %.2f (%s)" % (
                lab, mins.get(m, 0.0) / 60.0, ghost_levels.level(mins, m), ghost_levels.MAX_LEVEL, lim[m], src[m]))
        lines.append("  %-11s %6.1f h" % ("Gap mode", mins.get("gap", 0.0) / 60.0))
        self.test_list.delete(0, "end")
        for t in tests:
            res = ", ".join("%s %.3f" % (k, v.get("threshold") or 0) for k, v in (t.get("results") or {}).items())
            self.test_list.insert("end", "%s  %s" % (t.get("date", "")[:16], res))
        if self.test_list.size() == 0:
            self.test_list.insert("end", "none yet")
        self.write_progress(lines)

    def write_progress(self, lines):
        self.progress.config(state="normal")
        self.progress.delete("1.0", "end")
        self.progress.insert("end", "\n".join(lines))
        self.progress.config(state="disabled")

    def remove_test(self):
        sel = self.test_list.curselection()
        try:
            tests = ghost_levels.own_tests()
        except OSError:
            tests = []
        if not sel or not tests:
            messagebox.showinfo("AudioSbS", "Select a test in the list first.", parent=self.root)
            return
        i = sel[0]
        line = self.test_list.get(i)
        gap = "gap" in (tests[i].get("results") or {})
        if not messagebox.askyesno("AudioSbS", "Remove this test?\n\n%s\n\n%s" % (line, (
                "Breaks go back to your best remaining gap test (0.10 s if none), and the slow growth "
                "starts again from there." if gap else
                "Your limits are worked out again from the remaining tests (starting values if none).")),
                parent=self.root):
            return
        try:
            ghost_levels.remove_test(i)
            if gap:                               # the edge only ever lifts the ramp: start it anew
                from .live import RAMP_FILE
                paths.remove(RAMP_FILE)
        except OSError:
            messagebox.showinfo("AudioSbS", "Another program has your progress files open. Close it and try again.",
                                parent=self.root)
            return
        if self.live is not None:
            try:
                if gap:
                    self.live.restart_ramp()
                self.live.apply_levels()               # limits from the remaining tests
            except Exception:
                pass
        self.fill_progress()
        self.show_tests()
        self.status.config(text="Test removed")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="audiosbs_tests.csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "test", "result", "unit"])
            for t in ghost_levels.own_tests():
                for k, v in (t.get("results") or {}).items():
                    w.writerow([t.get("date", ""), k, v.get("threshold"), v.get("unit", "s" if k == "gap" else "")])
        self.status.config(text="Exported to " + path)

    # ------------------------------------------------------------ save
    def collect(self):
        out = {k: self.value(k) for k in self.dirty if k in self.vars}
        if "plan_order" in self.dirty:
            out["plan_order"] = [m for m in self.order if self.plan_on[m].get()]
        if "keys" in self.dirty:
            out["keys"] = {c: v.get() for c, (v, d) in self.key_vars.items() if v.get() != d}
        if "output" in self.dirty:
            out["output"] = self.dev.get()
        return out

    def save(self):
        ch = self.collect()
        if "plan_order" in ch and not ch["plan_order"]:
            messagebox.showwarning("AudioSbS", "Tick at least one training mode.")
            return False
        running = self.live is not None
        if running and ch:
            self.stop()
        self.s = paths.save_settings(ch)
        self.dirty.clear()
        self.show_back()
        self.status.config(text="Another program has the settings open; saved later" if paths.unsaved else
                           "Saved" + (", ghost mode restarted" if running and ch else ""))
        if running and ch:
            self.start()
        return True

    # ------------------------------------------------------------ ghost mode
    def say(self, text):
        """A message for the user, from any thread. The sound threads never wait for the window."""
        if threading.current_thread() is threading.main_thread():
            self.msg.config(text=text)
        else:
            self.said.put(text)

    def show_said(self):
        while not self.said.empty():
            self.msg.config(text=self.said.get())
        self.root.after(200, self.show_said)

    def show_notes(self):
        """A damaged file was found: say what happened."""
        text = "\n\n".join(paths.notes)
        paths.notes.clear()
        messagebox.showinfo("AudioSbS", text, parent=self.root)
        self.fill_progress()

    def start(self):
        if self.live is not None:
            return
        if self.dirty and not self.save():
            return
        from .live import GhostLive, SetupError
        try:
            self.live = GhostLive(say=self.say)
            self.live.start()
        except SetupError as e:
            self.live = None
            self.list_outputs()                    # the device list may have been read again
            messagebox.showinfo("AudioSbS", str(e))
            return
        except Exception as e:
            self.live = None
            messagebox.showerror("AudioSbS", "Could not start ghost mode:\n%s" % e)
            return
        self.list_outputs()
        self.start_button.config(text="Stop ghost mode")
        if self.live.cable_note:
            self.say(self.live.cable_note)

    def stop(self):
        if self.live is not None:
            if not self.live.stop():
                self.left.append(self.live)        # its last minutes are not on disk yet: tick() tries again
            self.live = None
        self.start_button.config(text="Start ghost mode")
        self.state_label.config(text="Ghost mode is off")
        self.gap_test_button.config(text="Gap test")
        self.break_button.config(state="disabled")
        self.fill_progress()

    def toggle(self):
        self.stop() if self.live is not None else self.start()

    def trim(self, db):
        if self.live is not None:
            v = self.live.set_volume(self.live.engine.vol_db + db)
        else:
            v = min(0.0, max(-60.0, float(paths.settings()["volume_db"]) + db))
            paths.save_settings({"volume_db": v})
        self.s["volume_db"] = v
        self.vars["volume_db"][0].set("%g" % v)
        self.dirty.discard("volume_db")
        self.say("Volume trim %+.0f dB" % v)

    def gap_test(self):
        if self.live is None:
            self.say("Start ghost mode first, play music, then start the gap test.")
            return
        if self.live.gt is None:
            self.say(self.live.gap_start())
        else:
            self.live.gap_stop()

    def tap(self):
        if self.live is not None and self.live.gt is not None:
            self.live.tap()
            self.say("Break noted.")

    def show_back(self):
        """The Breaks showing button and its ? appear only when switched on (Training plan tab)."""
        if self.s["gap_step_back"]:
            self.back_button.pack(side="left", padx=(12, 0))
            self.back_help.pack(side="left", padx=2)
        else:
            self.back_button.pack_forget()
            self.back_help.pack_forget()

    def step_back(self):
        if self.live is None:
            self.say("Start ghost mode first.")
        elif self.live.gt is not None:
            self.say("Not during the gap test.")
        else:
            self.ask_confirm()

    def ask_confirm(self):
        """Shorter gaps undo training: the word Confirm must be typed."""
        d = tk.Toplevel(self.root)
        d.title("AudioSbS")
        d.transient(self.root)
        d.resizable(False, False)
        ttk.Label(d, text="Make the gaps 15% shorter: type Confirm and press Enter. Esc cancels.").pack(
            padx=16, pady=(14, 6))
        word = tk.StringVar()
        e = ttk.Entry(d, textvariable=word, width=20)
        e.pack(pady=(0, 6))
        note = ttk.Label(d, text="", foreground="#a33")
        note.pack(pady=(0, 10))

        def ok(_=None):
            if word.get().strip().lower() != "confirm":
                note.config(text="Type the word Confirm.")
                return
            d.destroy()
            if self.live is not None:
                self.say(self.live.step_back())
        e.bind("<Return>", ok)
        d.bind("<Escape>", lambda _: d.destroy())
        d.grab_set()
        e.focus_set()

    def key(self, e):
        k = "Space" if e.keysym == "space" else e.keysym
        keys = {c: v.get() for c, (v, d) in self.key_vars.items()}
        if isinstance(e.widget, (ttk.Spinbox, ttk.Entry, tk.Text)):
            return
        if k == keys["break"]:
            self.tap()
            return "break"
        if k == keys["vol_up"]:
            self.trim(2)
        elif k == keys["vol_down"]:
            self.trim(-2)

    def tick(self):
        lv = self.live
        if lv is not None:
            try:
                d = lv.status()
                lvl = "" if d["level"] is None else " level %d" % d["level"]
                self.state_label.config(text=(
                    "Ghost mode waits: no sound gets through to '%s'.\nListening time is not counted. It goes on by "
                    "itself when the earphones are back." % lv.out_name if d["lost"] else
                    "Ghost mode is on: %s%s   |   %s\n"
                    "Windows volume %.0f dB, trim %+.0f dB   |   delay %s   |   load %.0f%%   |   glitches %d%s" % (
                        d["state"] if d["mode"] == "-" else "%s, %s" % (d["state"], d["mode"]), lvl, d["next"],
                        d["windows_db"], d["trim_db"], d["latency"], d["load"], d["glitches"],
                        "" if d["gap"] is None else "   |   no gaps in Place" if d["mode"] == "place" else
                        "   |   gap %.2f s" % d["gap"])))
                self.gap_test_button.config(text="Stop gap test" if d["gap_test"] else "Gap test")
                self.break_button.config(state="normal" if d["gap_test"] else "disabled")
            except Exception:
                pass
        self.ticks = getattr(self, "ticks", 0) + 1
        if self.ticks % 5 == 0:
            self.show_tests()
        if self.left and self.ticks % 30 == 0:
            self.left = [s for s in self.left if not s.bank()]
        if paths.notes:
            self.root.after(0, self.show_notes)
        self.root.after(1000, self.tick)

    def calibrate(self):
        if self.live is not None:
            if not messagebox.askyesno("AudioSbS", "Ghost mode stops during the test. Go on?"):
                return
            self.stop()
        from .calib import App
        top = tk.Toplevel(self.root)
        App(top, on_close=self.fill_progress)

    def on_close(self):
        if self.dirty and messagebox.askyesno("AudioSbS", "Save your changes?"):
            self.save()
        self.stop()
        while self.left or paths.unsaved:
            self.left = [s for s in self.left if not s.bank()]
            if paths.unsaved:
                paths.save_settings({})
            if (self.left or paths.unsaved) and not messagebox.askretrycancel(
                    "AudioSbS", "Another program has AudioSbS's files open, so your last listening minutes or settings "
                    "are not saved yet.\n\nClose that program and press Retry. Cancel closes without saving them.",
                    parent=self.root):
                break
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "AudioSbS_window_single_instance")
    if ctypes.windll.kernel32.GetLastError() == 183:
        return 0
    AudioSbSWindow().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
