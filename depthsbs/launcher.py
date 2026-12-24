"""The DepthSbS window: start/stop the 3D view, all settings in plain words, the free-viewing
lessons and the training record. The 3D view itself runs as its own process (depthsbs.main);
this window gives the mouse pointer back whenever that process ends, however it ends."""
import csv
import ctypes
import json
import os
import subprocess
import sys
import time
import tkinter as tk
from dataclasses import asdict
from tkinter import filedialog, messagebox, ttk

from . import keys as keytext
from .config import ROOT, Settings

STOP_PATH = os.path.join(ROOT, "stop.request")      # read by the 3D view (main.STOP_PATH)
AUTO_STATE = os.path.join(ROOT, "auto_state.json")
TILT_STATE = os.path.join(ROOT, "tilt_state.json")

BLOCK_INFO = [   # (key, label, what it trains), as in auto.BLOCKS
    ("heavy", "HEAVY", "large depth: stretches how far you can merge the two pictures"),
    ("sparse", "SPARSE", "depth on edges only: your brain fills in the surfaces"),
    ("ai_all", "AI EVERYWHERE", "AI depth on the whole screen, text and windows too"),
    ("fine", "FINE", "tiny depth steps near the limit of what you can see"),
    ("dots", "STEREO DOTS", "faint dots with hidden shapes only stereo vision can see"),
]
BLOCK_DEPTH = {"heavy": 3.0, "sparse": 1.5, "ai_all": 1.5, "fine": 0.4, "dots": 1.0}

# Plain settings: (key, kind, label, one-line explanation). kind: "bool", ("int", lo, hi),
# ("float", lo, hi, step), ("choice", [(value, label), ...]).
SECTIONS = {
    "plan": [
        ("auto_mode", "bool", "Auto training on", "Runs the training modes below one after another by itself."),
        ("auto_block_minutes", ("float", 1, 240, 1), "Minutes per mode",
         "Active minutes each mode lasts (time away from the PC is not counted)."),
    ],
    "view": [
        ("parallel", ("choice", [(True, "Parallel (eyes look straight ahead)"), (False, "Cross (eyes cross)")]),
         "View", "How the two halves are meant to be merged. Parallel is the usual one."),
        ("auto_views", "bool", "Switch between parallel and cross",
         "Auto training changes the view by itself (needs auto training on)."),
        ("view_switch_minutes", ("float", 0, 120, 1), "Switch every (minutes)",
         "How long each view lasts before it changes. 0 = halfway through each mode."),
        ("tilt_train", "bool", "Tilt",
         "Moves one half up and the other down a little, like tilting your head. Measure your limit first (see ?)."),
        ("view_messages", "bool", "Messages at a view change",
         "Says 'CROSS in 5 s' and which view starts (only with switching on)."),
        ("view_eyes", "bool", "Eye drawing at a view change",
         "A drawing of eyes turning in (cross) or out (parallel), only with switching on."),
        ("view_eyes_s", ("float", 1, 30, 1), "Eye drawing time (seconds)", "How long the eye drawing stays."),
    ],
    "difficulty": [
        ("depth_rise_pct", ("float", 0, 100, 5), "Depth rise (% per 10 hours)",
         "Every mode's depth grows this much for each 10 hours trained, at most double. 0 = stays the same."),
        ("dots_level", ("int", 1, 5), "Stereo dots level", "1 = easiest, 5 = hardest hidden shapes."),
        ("window_step_px", ("float", 0, 5, 0.25), "Window depth (pixels)", "Depth between stacked windows."),
        ("element_step_px", ("float", 0, 3, 0.25), "Element depth (pixels)",
         "Depth between nested parts of a window (panels, buttons, text)."),
        ("max_element_levels", ("int", 0, 12), "Element levels", "How many nested parts get their own depth."),
        ("hover_lift_px", ("float", 0, 3, 0.25), "Lift under the mouse (pixels)",
         "The part under the mouse comes this much forward."),
        ("cursor_lift_px", ("float", 0, 3, 0.1), "Mouse pointer lift (pixels)", "The pointer floats this much in front."),
    ],
    "display": [
        ("keep_ratio", "bool", "Keep the picture's shape",
         "Each half keeps its proportions (black bars above and below). Off = squeezed to fill."),
        ("max_fps", ("int", 0, 240), "Frame rate cap (0 = every screen refresh)",
         "Lower it (e.g. 60) if the picture stutters."),
        ("hud", "bool", "Status text", "Shows short messages when something changes."),
        ("hud_seconds", ("float", 1, 10, 0.5), "Status text time (seconds)", "How long messages stay."),
        ("anchors", "bool", "Anchor marks", "Faint marks in plain areas that help hold the merge."),
        ("typing_lens", "bool", "Typing lens", "While you type, the line you type in is shown flat and readable."),
        ("lens_width_px", ("int", 300, 2000), "Typing lens width (pixels)", "How much of the line is shown."),
        ("hide_pointer", "bool", "3D mouse pointer", "Draws the pointer in 3D and hides the normal one."),
        ("screen_diagonal_in", ("float", 0, 100, 0.1), "Screen size (inches, 0 = ask Windows)",
         "Used for the depth readouts in arc minutes."),
        ("viewing_distance_cm", ("float", 20, 200, 5), "Viewing distance (cm)",
         "Depth sizes are designed for 60 cm; further back is finer (see ?)."),
    ],
    "more": [
        ("no_input_log", "bool", "Note long no-input stretches",
         "Writes a line to no_input_log.txt when time was counted with video playing and no mouse or keys for 3 hours."),
        ("start_3d_on_open", "bool", "Start 3D when this window opens", "Off = press Start yourself."),
        ("drift", "bool", "Slow drifts", "Parts of the page slowly come forward or go back during auto training."),
        ("drift_sides", "bool", "Slow drifts at the sides", "A second slow drift away from where you work."),
        ("quick_shifts", "bool", "Quick shifts", "Tiny depth changes that jump from part to part, in every mode."),
        ("hunt_extra", ("choice", [("auto", "On"), ("", "Off")]), "Picture / word shifts",
         "One depth in a photo or video moves, or 1 to 4 words when no picture is on screen."),
        ("shift_spread", ("int", 0, 8), "Spread shifts (how many)",
         "Extra word shifts anywhere in view, not near the mouse. 0 = off."),
        ("quick_shift_scale", ("float", 0.1, 2.0, 0.05), "Quick shift size",
         "Sizes of the quick shifts times this. Lower = harder to spot, 1 = normal."),
        ("word_shift_scale", ("float", 0.1, 2.0, 0.05), "Word shift size",
         "Sizes of the word shifts (spread words too) times this. Lower = harder to spot, 1 = normal."),
        ("word_clear", "bool", "Larger word shifts", "Word shifts 60-120 arc seconds instead of 8-40."),
        ("picture_bigger", "bool", "Larger picture shifts", "Photo and video shifts 25-80 arc seconds instead of 8-40."),
        ("deep_local", "bool", "Deep page layers near the mouse", "Finds more page layers around the mouse."),
        ("page_read", "bool", "Read flat pages", "PDF readers and other flat pages: paragraphs, headings, boxes "
         "and pictures get layers."),
        ("page_lift", "bool", "Flat pages at web page height", "A read page sits as high as a web page, its parts above it."),
        ("layer_fade_s", ("float", 0, 3, 0.1), "Depth fade (seconds)", "Depth that follows the mouse eases in this long."),
        ("soft_switch", "bool", "Soft mode changes", "Effects fade in and out when a mode changes."),
        ("even_text", "bool", "Even text", "Text keeps its sharpness when its depth changes."),
        ("media_guard", "bool", "Keep pictures whole", "No layer covers only part of a photo or video."),
        ("scroll_follow", "bool", "Layers follow scrolling", "Layers move with the page while it scrolls."),
        ("ai_scope", ("choice", [("media", "Photos and video"), ("everything", "Everything"), ("off", "Off")]),
         "AI depth on", "Outside auto training: where the depth AI works."),
        ("ai_max_rate", ("float", 1, 30, 1), "AI depth maps per second (max)", "Lower = less heat."),
        ("ai_fade_video", "bool", "Fade AI depth when it falls behind",
         "On video, depth fades back when the AI can't keep up (less wobble, less depth)."),
        ("ai_keep_sizes", ("int", 1, 16), "AI sizes kept loaded",
         "More = fewer short pauses on video, more graphics memory (lowered by itself when memory runs out)."),
        ("ai_pipeline", "bool", "AI works ahead", "More depth maps per second."),
        ("clean_edges", "bool", "Clean depth edges", "Front things stay whole where depth jumps."),
        ("snap_edges", "bool", "Keep depth edges out of text", "Depth edges never split letters."),
        ("ai_follow_motion", "bool", "Depth follows motion", "Between AI updates the depth moves with the picture."),
        ("capture_thread", "bool", "Capture on its own thread", "Drawing never waits for the screen capture."),
        ("skip_same", "bool", "Skip unchanged frames", "A frame that looks the same is not drawn again."),
        ("shared_beat", "bool", "Shifts move on one beat", "All shifts and anchor marks step at the same moments: fewer redraws."),
    ],
}


def set_dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def restore_cursor():
    try:
        from .winapi import restore_cursor_everywhere
        restore_cursor_everywhere()
    except Exception:
        pass


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# "?" help: shown where one line under a setting is not enough. {key} = that command's current key.
HELP = {
    "lessons": (
        "Free-viewing",
        "To see the 3D, each eye looks at its own half of the screen, with no glasses. The two halves then "
        "merge into one picture in the middle, and that picture has depth.\n\n"
        "Parallel viewing (the usual one)\n"
        "Look 'through' the screen, as if at something far behind it. The left eye rests on the left half, "
        "the right eye on the right half.\n\n"
        "Cross viewing\n"
        "The eyes cross: the right eye looks at the left half, the left eye at the right half. Only needed with "
        "cross view chosen in the View tab.\n\n"
        "The lesson\n"
        "Two pictures of random dots side by side. Merge them until you see three pictures, keep looking at "
        "the middle one and give it a few seconds: it turns sharp and a shape floats out of the dots. Click "
        "that shape. Each picture alone is only dots, so naming the shape shows the merge worked. Two right "
        "answers in a row move up a level; over six levels the pictures move apart until they are as far apart "
        "as the two halves of your screen.\n\n"
        "The merge takes effort at first and becomes automatic within days."),
    "start": (
        "Start 3D",
        "Your whole screen is shown as two halves side by side, one for each eye. Merge them (see Learn "
        "parallel viewing) and use the PC as usual: windows, text, photos and video all have depth.\n\n"
        "With Auto training on (Training plan tab), the training modes change by themselves. A mode's minutes "
        "count only while the mouse or keyboard is used or a video plays.\n\n"
        "Stop: this button (it reads Stop 3D while 3D runs), {quit}, or the Pause key, which always quits at "
        "once. {pause} pauses and resumes. The keys are listed below and can be changed in the Keys tab."),
    "modes": (
        "Training modes",
        "Auto training runs the ticked modes one after another, each for its minutes, then starts over. Each "
        "mode trains a different part of depth vision.\n\n"
        "HEAVY: large depth (x3). Stretches how far apart the two pictures can be and still merge.\n"
        "SPARSE: depth on edges and outlines only (x1.5). The brain fills in the surfaces.\n"
        "AI EVERYWHERE: depth from the AI on the whole screen, text and windows too (x1.5).\n"
        "FINE: tiny depth steps (x0.4), near the smallest depth you can see. Sharpens precision.\n"
        "STEREO DOTS: faint dots in plain areas with hidden shapes that only both eyes together can see. Not "
        "ticked at first; {dots} also starts it any time.\n\n"
        "Steady stretches of one kind train better than mixing kinds moment to moment, so each mode lasts a "
        "while. Time away from the PC is not counted. At each change the mode's name shows briefly and the "
        "depth glides to the new size over a minute."),
    "depth": (
        "Depth per mode",
        "How much depth each mode uses. 1 = the normal amount; 2 = twice as much; 0.5 = half.\n\n"
        "Starting values: HEAVY 3, SPARSE 1.5, AI EVERYWHERE 1.5, FINE 0.4, STEREO DOTS 1.\n\n"
        "More depth: the two halves differ more, which is harder to merge and stretches range. Less depth: "
        "smaller steps, which are harder to see and train precision. {depth_up} and {depth_down} change the "
        "depth while 3D runs.\n\n"
        "Depth rise below makes every mode's depth grow slowly with training time.\n\n"
        "Distance does the same: the values are designed for about 60 cm from the screen. Sitting further back "
        "makes every step finer (like lower values), sitting closer makes them larger (like higher values). "
        "Moving and changing these values are the same thing; use whichever is practical."),
    "tilt_train": (
        "Tilt",
        "Tilt moves one half up and the other down a little, as if your head were tilted. Your eyes then hold "
        "a small up-and-down difference on top of the normal depth work, a direction eyes almost never "
        "train.\n\n"
        "Measure your limit first\n"
        "With tilt on and auto training running, {cal} starts the tilt test. The tilt grows slowly: press "
        "Space when you see one picture, and again when it splits in two. It runs five times each way, in "
        "each view (about 5 minutes); the average is your limit.\n\n"
        "Training then tilts to 90% of your limit, growing slowly, holding, and returning to level between "
        "directions. Take the test again now and then: a bigger limit means your eyes hold the merge under "
        "more strain. {tilt} turns tilt on and off."),
    "dots_level": (
        "Stereo dots",
        "A block in which faint random dots cover plain areas of the screen (backgrounds, empty panels; never "
        "text, photos or video). Now and then a shape (square, circle, ring or diamond) rises out of the dots "
        "or sinks behind them for 8 to 12 seconds, then another appears elsewhere, about four a minute. "
        "Neither half alone shows any outline: only both eyes together reveal it.\n\n"
        "A thin blue line flashes once around the screen when a new shape starts: it says when to look, not "
        "where.\n\n"
        "Keys: {dots} starts and ends the block, {dots_answer} shows the current shape and where it is, "
        "{dots_harder} harder, {dots_easier} easier.\n\n"
        "Levels 1 to 5: each level makes the shapes shallower. Move up when you find about 8 shapes in 10.\n\n"
        "The shape sizes are designed for 60 cm from the screen (see Viewing distance in the Display tab): "
        "sitting further back makes them finer."),
    "viewing_distance_cm": (
        "Distance from the screen",
        "How far you sit sets how fine the depth is. Every depth size is designed for about 60 cm. Depth is seen "
        "as an angle: the same step on screen is a smaller angle from further away (twice the distance, half "
        "the angle).\n\n"
        "Sit further back: every step is finer and takes more work to notice, which trains precision harder. "
        "Sit closer: every step is larger and easier. Example: from 90 cm, everything is like depth x0.67 at "
        "60 cm; from 120 cm, like x0.5.\n\n"
        "Moving and changing the depth values (Difficulty tab) are the same thing. Moving back a little is the "
        "simplest way to make a session harder; when it would mean sitting far away or right up against the "
        "screen, change the depth values instead. One difference: further back, merging the two halves also "
        "takes less eye turn; the depth values don't change that.\n\n"
        "This setting tells DepthSbS where you sit. It is used for the arc-second readouts, and keeps the "
        "drifts, shifts and stereo dots at their designed angle. Leave it at 60 cm when you move back to train "
        "finer: setting the new distance makes those parts larger again and takes away part of the effect.\n\n"
        "Sit at a steady distance from day to day, so progress stays comparable."),
    "drift": (
        "Depth that keeps moving",
        "Fixed depth gets tuned out: once the brain has measured a layout, it stops checking. So the depth "
        "keeps changing in four ways:\n\n"
        "Slow drifts: parts of the page slowly come forward or go back over several seconds.\n"
        "Quick shifts: tiny depth changes that jump from part to part.\n"
        "Picture shifts: one depth inside a photo or video moves. This can look like slight motion in the "
        "picture.\n"
        "Word shifts: a single word moves, when no picture is on screen.\n\n"
        "Look for the changes\n"
        "Keep watching for things that move in depth, and note each one to yourself when you catch it: 'that "
        "paragraph came forward', 'that word went back'. Finding them is what trains. At first this takes "
        "deliberate searching; with practice you notice them while you read."),
}

class Scroll(ttk.Frame):
    """A tab whose content scrolls with the mouse wheel."""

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
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


class Launcher:
    def __init__(self):
        set_dpi_aware()
        self.root = tk.Tk()
        if getattr(sys, "frozen", False):          # the window shows the exe's own icon
            try:
                self.root.iconbitmap(sys.executable)
            except tk.TclError:                    # some PCs can't read it: keep the plain icon
                pass
        self.root.title("DepthSbS")
        self.root.geometry("820x680")
        self.proc = None
        self.s = Settings.load()
        self.defaults = Settings()
        self.vars, self.dirty = {}, set()
        self.plan = {}       # block -> (on var, minutes var, depth var)
        self.order = [b for b in self.s.plan_order if b in BLOCK_DEPTH] + \
                     [b for b, _, _ in BLOCK_INFO if b not in self.s.plan_order]
        self.key_vars = {}
        self.ready = False          # widgets setting their first value are not changes

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.tabs = {}
        for key, title in (("start", "Start"), ("plan", "1 Training plan"), ("view", "2 View"),
                           ("difficulty", "3 Difficulty"), ("display", "4 Display"), ("keys", "5 Keys"),
                           ("progress", "6 Progress"), ("more", "More")):
            t = Scroll(nb)
            nb.add(t, text=title)
            self.tabs[key] = t.inner
        self.build_start()
        self.build_plan()
        self.build_rows("view", SECTIONS["view"])
        self.cross_button = ttk.Button(self.tabs["view"], text="Learn cross viewing", command=lambda: self.learn(False))
        self.cross_button.grid(row=99, column=0, sticky="w", pady=(12, 0))
        self.build_difficulty()
        self.build_rows("display", SECTIONS["display"])
        ttk.Label(self.tabs["display"], text="DepthSbS shows on your main screen. To use another screen, make it "
                  "the main display in Windows display settings.", foreground="#555", wraplength=700).grid(
            row=99, column=0, columnspan=4, sticky="w", pady=(12, 0))
        self.build_keys()
        self.build_progress()
        self.build_rows("more", SECTIONS["more"])

        bottom = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        self.save_button = ttk.Button(bottom, text="Save", command=self.save)
        self.save_button.pack(side="left")
        ttk.Button(bottom, text="Reset all to default", command=self.reset_all).pack(side="left", padx=6)
        self.status = ttk.Label(bottom, text="")
        self.status.pack(side="left", padx=12)
        self.parallel_changed()
        self.root.after(200, lambda: setattr(self, "ready", True))
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(500, self.poll)
        if self.s.start_3d_on_open and not self.s.first_run:
            self.root.after(300, self.start)

    # ------------------------------------------------------------ building
    def var_for(self, key, kind):
        v = getattr(self.s, key)
        if kind == "bool":
            var = tk.BooleanVar(value=bool(v))
        elif isinstance(kind, tuple) and kind[0] == "choice":
            labels = dict(kind[1])
            var = tk.StringVar(value=labels.get(v, str(v)))
        elif isinstance(kind, tuple) and kind[0] == "int":
            var = tk.StringVar(value=str(int(v)))
        else:
            var = tk.StringVar(value=("%g" % float(v)))
        var.trace_add("write", lambda *a, k=key: self.mark(k))
        self.vars[key] = (var, kind)
        return var

    def mark(self, key):
        if not self.ready:
            return
        self.dirty.add(key)
        self.status.config(text="Changed: press Save")
        if key == "parallel":
            self.parallel_changed(ask=True)

    def widget(self, parent, key, kind):
        var = self.var_for(key, kind)
        if kind == "bool":
            return ttk.Checkbutton(parent, variable=var)
        if kind[0] == "choice":
            return ttk.Combobox(parent, textvariable=var, values=[lab for _, lab in kind[1]], state="readonly", width=34)
        if kind[0] == "int":
            return ttk.Spinbox(parent, textvariable=var, from_=kind[1], to=kind[2], increment=1, width=8)
        return ttk.Spinbox(parent, textvariable=var, from_=kind[1], to=kind[2], increment=kind[3], width=8)

    def build_rows(self, tab, rows, start=0):
        f = self.tabs[tab]
        r = start
        for key, kind, label, help_text in rows:
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=(6, 0))
            self.widget(f, key, kind).grid(row=r, column=1, sticky="w", padx=8, pady=(6, 0))
            ttk.Button(f, text="Reset", width=6, command=lambda k=key: self.reset(k)).grid(row=r, column=2, pady=(6, 0))
            if key in HELP:
                self.qbutton(f, key).grid(row=r, column=3, sticky="w", padx=2, pady=(6, 0))
            ttk.Label(f, text=help_text, foreground="#555", wraplength=700).grid(
                row=r + 1, column=0, columnspan=3, sticky="w")
            r += 2
        return r

    def build_start(self):
        f = self.tabs["start"]
        ttk.Label(f, text="DepthSbS", font=("Segoe UI", 16, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(f, text="Shows your whole desktop as a side-by-side 3D picture, with depth on windows, text, "
                  "photos and video, so you train depth vision while you use the PC normally.",
                  wraplength=700).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 12))
        lessons = ttk.Frame(f)
        lessons.grid(row=3, column=0, columnspan=3, sticky="w", pady=6)
        ttk.Button(lessons, text="Learn parallel viewing", command=lambda: self.learn(True)).grid(row=0, column=0)
        self.cross_start_button = ttk.Button(lessons, text="Learn cross viewing", command=lambda: self.learn(False))
        self.cross_start_button.grid(row=0, column=1, padx=8)   # shown while cross is used
        self.qbutton(lessons, "lessons").grid(row=0, column=2, padx=2)
        sb = ttk.Frame(f)
        sb.grid(row=4, column=0, sticky="w", pady=6)
        self.start_button = ttk.Button(sb, text="Start 3D", command=self.toggle)
        self.start_button.grid(row=0, column=0)
        self.qbutton(sb, "start").grid(row=0, column=1, padx=2)
        self.run_label = ttk.Label(f, text="3D is off")
        self.run_label.grid(row=4, column=1, sticky="w")
        ttk.Label(f, text=self.key_help(), justify="left", font=("Consolas", 9)).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(16, 0))

    def key_help(self):
        from . import hotkeys
        rows = hotkeys.with_keys(hotkeys.BINDINGS + hotkeys.TILT_BINDINGS, dict(self.s.keys or {}))
        return "Keys while 3D runs:\n" + "\n".join(d for _, _, _, d in rows)

    def build_plan(self):
        f = self.tabs["plan"]
        r = self.build_rows("plan", SECTIONS["plan"])
        h = ttk.Frame(f)
        h.grid(row=r, column=0, columnspan=4, sticky="w", pady=(14, 4))
        ttk.Label(h, text="Modes, in the order they run (tick to use; minutes 0 = 'Minutes per mode' above):",
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        self.qbutton(h, "modes").pack(side="left", padx=6)
        self.plan_frame = ttk.Frame(f)
        self.plan_frame.grid(row=r + 1, column=0, columnspan=4, sticky="w")
        for b, _, _ in BLOCK_INFO:
            on = tk.BooleanVar(value=b in self.s.plan_order)
            mins = tk.StringVar(value="%g" % float(self.s.plan_minutes.get(b, 0)))
            for v in (on, mins):
                v.trace_add("write", lambda *a: self.mark("plan"))
            self.plan[b] = (on, mins)
        ttk.Button(f, text="Reset", width=6, command=lambda: self.reset("plan")).grid(row=r + 2, column=0, sticky="w", pady=6)
        ttk.Label(f, text="STEREO DOTS can also be started any time with its key (see Keys).", foreground="#555").grid(
            row=r + 3, column=0, columnspan=4, sticky="w")
        self.draw_plan()

    def draw_plan(self):
        f = self.plan_frame
        for w in f.winfo_children():
            w.destroy()
        info = {b: (lab, why) for b, lab, why in BLOCK_INFO}
        for i, b in enumerate(self.order):
            on, mins = self.plan[b]
            ttk.Checkbutton(f, text=info[b][0], variable=on, width=16).grid(row=2 * i, column=0, sticky="w")
            ttk.Spinbox(f, textvariable=mins, from_=0, to=240, increment=5, width=6).grid(row=2 * i, column=1)
            ttk.Label(f, text="min").grid(row=2 * i, column=2, padx=(2, 10))
            ttk.Button(f, text="Up", width=4, command=lambda i=i: self.move(i, -1)).grid(row=2 * i, column=3)
            ttk.Button(f, text="Down", width=5, command=lambda i=i: self.move(i, 1)).grid(row=2 * i, column=4)
            ttk.Label(f, text=info[b][1], foreground="#555").grid(row=2 * i + 1, column=0, columnspan=5, sticky="w")

    def move(self, i, d):
        j = i + d
        if 0 <= j < len(self.order):
            self.order[i], self.order[j] = self.order[j], self.order[i]
            self.mark("plan")
            self.draw_plan()

    def build_difficulty(self):
        f = self.tabs["difficulty"]
        h = ttk.Frame(f)
        h.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(h, text="Depth per mode (1 = normal):", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.qbutton(h, "depth").pack(side="left", padx=6)
        self.depth_vars = {}
        r = 1
        for b, lab, _ in BLOCK_INFO:
            v = tk.DoubleVar(value=float(self.s.block_depth.get(b, BLOCK_DEPTH[b])))
            v.trace_add("write", lambda *a: self.mark("block_depth"))
            self.depth_vars[b] = v
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w")
            tk.Scale(f, variable=v, from_=0.1, to=6.0, resolution=0.05, orient="horizontal", length=320).grid(
                row=r, column=1, sticky="w")
            ttk.Button(f, text="Reset", width=6, command=lambda b=b: self.depth_vars[b].set(BLOCK_DEPTH[b])).grid(
                row=r, column=2)
            r += 1
        self.build_rows("difficulty", SECTIONS["difficulty"], start=r)

    def build_keys(self):
        from . import hotkeys
        f = self.tabs["keys"]
        ttk.Label(f, text="Press Change, then the new key combination (for example Ctrl+Alt+Q).",
                  foreground="#555").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        seen = set()
        r = 1
        for mod, vk, cmd, desc in hotkeys.BINDINGS + hotkeys.TILT_BINDINGS:
            if cmd in seen:
                continue
            seen.add(cmd)
            default = keytext.text(mod, vk)
            var = tk.StringVar(value=self.s.keys.get(cmd, default))
            var.trace_add("write", lambda *a: self.mark("keys"))
            self.key_vars[cmd] = (var, default)
            ttk.Label(f, text=desc.split("  ", 1)[-1]).grid(row=r, column=0, sticky="w")
            ttk.Label(f, textvariable=var, width=18).grid(row=r, column=1, sticky="w", padx=8)
            ttk.Button(f, text="Change", command=lambda c=cmd: self.capture_key(c)).grid(row=r, column=2)
            ttk.Button(f, text="Reset", width=6, command=lambda c=cmd: self.key_vars[c][0].set(self.key_vars[c][1])).grid(
                row=r, column=3, padx=4)
            r += 1
        ttk.Label(f, text="The Pause key always quits 3D at once.", foreground="#555").grid(
            row=r, column=0, columnspan=4, sticky="w", pady=(8, 0))

    def capture_key(self, cmd):
        top = tk.Toplevel(self.root)
        top.title("New key")
        ttk.Label(top, text="Press the new key combination now (Esc = cancel).", padding=20).pack()
        top.grab_set()
        top.focus_force()

        def got(e):
            if e.keysym == "Escape":
                top.destroy()
                return
            if e.keysym in ("Control_L", "Control_R", "Alt_L", "Alt_R", "Shift_L", "Shift_R", "Win_L", "Win_R"):
                return
            mods = [n for n, bit in (("Ctrl", 0x4), ("Alt", 0x20000), ("Shift", 0x1)) if e.state & bit]
            k = {"Prior": "PgUp", "Next": "PgDn", "space": "Space"}.get(e.keysym, e.keysym)
            text = "+".join(mods + [k.upper() if len(k) == 1 else k])
            if keytext.parse(text) and mods:
                self.key_vars[cmd][0].set(text)
                top.destroy()
            else:
                messagebox.showinfo("New key", "Use Ctrl and/or Alt with a letter, digit or F-key.", parent=top)
        top.bind("<KeyPress>", got)

    def build_progress(self):
        f = self.tabs["progress"]
        self.progress_text = tk.Text(f, width=90, height=24, font=("Consolas", 9))
        self.progress_text.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Button(f, text="Refresh", command=self.fill_progress).grid(row=1, column=0, sticky="w", pady=6)
        ttk.Button(f, text="Export to a spreadsheet (CSV)", command=self.export).grid(row=1, column=1, sticky="w")
        self.fill_progress()

    def fill_progress(self):
        days = read_json(AUTO_STATE).get("days", {})
        names = [b for b, _, _ in BLOCK_INFO]
        lines = ["%-11s %6s   %s" % ("day", "hours", "   ".join("%-7s" % b for b in names))]
        total = 0.0
        for day in sorted(days, reverse=True):
            per = days[day]
            sec = sum(per.values())
            total += sec
            lines.append("%-11s %6.1f   %s" % (day, sec / 3600.0, "   ".join("%5.0fm " % (per.get(b, 0) / 60.0) for b in names)))
        lines.insert(1, "%-11s %6.1f" % ("all days", total / 3600.0))
        tilt = read_json(TILT_STATE).get("max", {})
        lines += ["", "Tilt maximum (degrees, measured with %s):" % self.key_of("cal")]
        lines += ["  %-14s %.1f" % (k, v) for k, v in sorted(tilt.items())] or ["  not measured yet"]
        self.progress_text.config(state="normal")
        self.progress_text.delete("1.0", "end")
        self.progress_text.insert("end", "\n".join(lines))
        self.progress_text.config(state="disabled")

    def qbutton(self, parent, key):
        return ttk.Button(parent, text="?", width=3, command=lambda: self.help(key))

    def help(self, key):
        from . import hotkeys
        title, text = HELP[key]
        keys = {cmd: self.key_of(cmd) for _, _, cmd, _ in hotkeys.BINDINGS + hotkeys.TILT_BINDINGS}
        messagebox.showinfo(title, text.format(**keys), parent=self.root)

    def key_of(self, cmd):
        v = self.key_vars.get(cmd)
        return v[0].get() if v else cmd

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="depthsbs_training.csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        days = read_json(AUTO_STATE).get("days", {})
        names = [b for b, _, _ in BLOCK_INFO]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["day", "hours"] + ["%s minutes" % b for b in names])
            for day in sorted(days):
                per = days[day]
                w.writerow([day, round(sum(per.values()) / 3600.0, 2)] + [round(per.get(b, 0) / 60.0, 1) for b in names])
        self.status.config(text="Exported to " + path)

    # ------------------------------------------------------------ values
    def value_of(self, key):
        var, kind = self.vars[key]
        raw = var.get()
        if kind == "bool":
            return bool(raw)
        if kind[0] == "choice":
            return next((v for v, lab in kind[1] if lab == raw), getattr(self.defaults, key))
        lo, hi = kind[1], kind[2]
        try:
            x = float(raw)
        except ValueError:
            return getattr(self.s, key)
        x = min(hi, max(lo, x))
        return int(round(x)) if kind[0] == "int" else x

    def set_var(self, key, value):
        var, kind = self.vars[key]
        if kind == "bool":
            var.set(bool(value))
        elif kind[0] == "choice":
            var.set(dict(kind[1]).get(value, str(value)))
        elif kind[0] == "int":
            var.set(str(int(value)))
        else:
            var.set("%g" % float(value))

    def reset(self, key):
        if key == "plan":
            self.order = [b for b, _, _ in BLOCK_INFO]
            for b, (on, mins) in self.plan.items():
                on.set(b in self.defaults.plan_order)
                mins.set("0")
            self.draw_plan()
            return
        self.set_var(key, getattr(self.defaults, key))

    def reset_all(self):
        if not messagebox.askyesno("DepthSbS", "Put every setting back to its default?"):
            return
        for key in self.vars:
            self.reset(key)
        self.reset("plan")
        for b, v in self.depth_vars.items():
            v.set(BLOCK_DEPTH[b])
        for var, default in self.key_vars.values():
            var.set(default)

    def collect(self):
        """{setting: value} for everything changed in this window."""
        out = {k: self.value_of(k) for k in self.dirty if k in self.vars}
        if "plan" in self.dirty:
            out["plan_order"] = [b for b in self.order if self.plan[b][0].get()]
            mins = {}
            for b, (_, m) in self.plan.items():
                try:
                    if float(m.get()) > 0:
                        mins[b] = float(m.get())
                except ValueError:
                    pass
            out["plan_minutes"] = mins
        if "block_depth" in self.dirty:
            out["block_depth"] = {b: round(v.get(), 2) for b, v in self.depth_vars.items()
                                  if abs(v.get() - BLOCK_DEPTH[b]) > 1e-6}
        if "keys" in self.dirty:
            out["keys"] = {c: v.get() for c, (v, d) in self.key_vars.items() if v.get() != d}
        return out

    def save(self, quiet=False):
        changes = self.collect()
        if "plan_order" in changes and not changes["plan_order"]:
            messagebox.showwarning("DepthSbS", "Tick at least one training mode.")
            return False
        was_running = self.running()
        if was_running and changes:
            self.stop()
        s = Settings.load()            # the 3D view may have saved its own changes (view, depth keys)
        for k, v in changes.items():
            setattr(s, k, v)
        s.first_run = False
        s.save()
        self.s = s
        self.dirty.clear()
        self.status.config(text="Saved" + (", 3D restarted" if was_running and changes else ""))
        if was_running and changes:
            self.start()
        return True

    # ------------------------------------------------------------ the 3D view
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def command(self):
        if getattr(sys, "frozen", False):
            return [sys.executable, "--run"]
        exe = sys.executable
        w = os.path.join(os.path.dirname(exe), "pythonw.exe")
        return [w if os.path.exists(w) else exe, "-m", "depthsbs.main"]

    def start(self):
        if self.running():
            return
        if self.dirty and not self.save():
            return
        if self.s.first_run:
            self.s.first_run = False
            s = Settings.load()
            s.first_run = False
            s.save()
        try:
            if os.path.exists(STOP_PATH):
                os.remove(STOP_PATH)
        except OSError:
            pass
        self.proc = subprocess.Popen(self.command(), cwd=ROOT, creationflags=0x08000000)   # CREATE_NO_WINDOW
        self.started_at = time.time()
        self.update_buttons()

    def stop(self, wait_s=10.0):
        if not self.running():
            return
        try:
            with open(STOP_PATH, "w") as f:
                f.write("stop")
        except OSError:
            pass
        self.run_label.config(text="Closing 3D...")
        self.start_button.config(state="disabled")
        self.root.update()
        t0 = time.time()
        while self.running() and time.time() - t0 < wait_s:
            self.root.update()
            time.sleep(0.1)
        if self.running():
            self.proc.kill()
            self.proc.wait(5)
        restore_cursor()
        self.start_button.config(state="normal")
        self.update_buttons()

    def toggle(self):
        self.stop() if self.running() else self.start()

    def update_buttons(self):
        on = self.running()
        self.start_button.config(text="Stop 3D" if on else "Start 3D")
        self.run_label.config(text="3D is on (quit with %s)" % self.key_of("quit") if on else "3D is off")

    def poll(self):
        if self.proc is not None and self.proc.poll() is not None:
            code = self.proc.returncode
            self.proc = None
            restore_cursor()
            self.update_buttons()
            self.fill_progress()
            if code not in (0, None):
                self.status.config(text="3D stopped (code %s); see depthsbs.log next to DepthSbS.exe" % code)
        self.root.after(500, self.poll)

    # ------------------------------------------------------------ lessons
    def parallel_changed(self, ask=False):
        cross = self.value_of("parallel") is False or self.value_of("auto_views")
        for b in (self.cross_button, self.cross_start_button):
            b.grid() if cross else b.grid_remove()

    def learn(self, parallel):
        from .learn import LearnWindow
        if self.running():
            if not messagebox.askyesno("DepthSbS", "3D will stop during the lesson. Go on?"):
                return
            self.stop()

        def done(level, finished):
            self.status.config(text="Lesson: reached level %d%s" % (level, " (finished)" if finished else ""))
        LearnWindow(self.root, parallel=parallel, on_close=done)

    def on_close(self):
        if self.dirty and messagebox.askyesno("DepthSbS", "Save your changes?"):
            self.save()
        if self.running():
            self.stop()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "DepthSbS_window_single_instance")
    if ctypes.windll.kernel32.GetLastError() == 183:
        return 0
    Launcher().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
