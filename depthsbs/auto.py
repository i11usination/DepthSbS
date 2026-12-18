"""Auto mode (Ctrl+Alt+T): a fixed rotation of training blocks, so the training runs itself.

- Each block lasts `auto_block_minutes` of ACTIVE time, counted in real seconds: you used the
  computer in the last 2 minutes, or the screen keeps moving (a film, any video; see
  MotionWatch). Away, paused, or 3 hours with no input at all: the clock stops.
- auto_cycle "screen": when a block ends, the next one is chosen by what is on
  screen: photos/video -> the next media block; text and interface -> the next interface
  block. Each list rotates in order.
- auto_cycle "fixed": always HEAVY -> SPARSE ->
  AI EVERYWHERE -> FINE, whatever is on screen. STEREO DOTS is not in the rotation: Ctrl+Alt+D
  starts a dots block at once (the running block pauses), pressed again it ends it. After
  dots the paused block resumes with the time it had left, or, with under RESUME_MIN_S left,
  counts as done and the next block starts (no 30-second leftovers).
- Depth changes slide over RAMP_S seconds; switches announce themselves with a flash.
- It never adjusts to you. Changing a block's values = edit BLOCKS below (or ask).
- While auto runs, the keys for the values it controls are locked. Turning auto off brings
  back your own settings exactly as they were.
- Its place in the rotation and the minutes per block per day are kept in auto_state.json.
"""
import json
import os
import time

import numpy as np

from .config import ROOT

STATE_PATH = os.path.join(ROOT, "auto_state.json")
RAMP_S = 60.0
SAVE_EVERY_S = 60.0             # training time is written to auto_state.json this often
INPUT_ACTIVE_S = 120.0          # mouse/keyboard within this long = active
NO_INPUT_LIMIT_S = 3 * 3600.0   # no input at all for this long = asleep in front of a film: stop
NO_INPUT_LOG = os.path.join(ROOT, "no_input_log.txt")   # one line per time the limit above is hit


class MotionWatch:
    """Is something playing on screen? Doesn't depend on recognising a video (that missed dark,
    slow and letterboxed scenes): it compares the half-size screen copy every ~0.4 s on a coarse
    grid. A still screen is exactly the same pixel for pixel, so even a dark, quiet scene (or
    just video noise) counts, while a ticking clock, a blinking caret or a small readout is
    too small. One real change keeps 'playing' for HOLD_S, which bridges still shots."""

    STEP = 8          # sample every 8th half-res pixel (16 screen px)
    DIFF = 3          # brightness change (0..255) that counts as a change
    AREA = 0.01       # changed share of the samples that counts as motion (~140x140 screen px)
    EVERY_S = 0.4
    HOLD_S = 30.0

    def __init__(self):
        self.prev = None
        self.checked = -1e9
        self.moved_at = -1e9

    def feed(self, small, now):
        """small: half-size RGB copy (H, W, 3) uint8, fed whenever a new one exists."""
        if now - self.checked < self.EVERY_S:
            return
        self.checked = now
        g = small[::self.STEP, ::self.STEP, 1].astype(np.int16)
        p = self.prev
        if p is not None and p.shape == g.shape:
            if np.count_nonzero(np.abs(g - p) > self.DIFF) > g.size * self.AREA:
                self.moved_at = now
        self.prev = g

    def playing(self, now):
        return now - self.moved_at < self.HOLD_S


def is_active(idle_s, playing):
    """Does this moment count toward the block? idle_s: seconds since the last mouse/key."""
    return idle_s < INPUT_ACTIVE_S or (playing and idle_s < NO_INPUT_LIMIT_S)


class NoInputLog:
    """When video plays with no mouse/key for NO_INPUT_LIMIT_S, the clock stops, but those hours
    were counted and may have been sleep. Each time that happens, one line goes to NO_INPUT_LOG
    (from - to, local time), so you know that day's total is not exact. Counting is unchanged."""

    def __init__(self, path=NO_INPUT_LOG):
        self.path = path
        self.below = True                # idle was under the limit at the last check

    def update(self, idle_s, playing, wall=None):
        """Call every tick. Returns the line written, or None."""
        if idle_s < NO_INPUT_LIMIT_S:
            self.below = True
            return None
        if not (self.below and playing):
            self.below = False
            return None
        self.below = False
        wall = time.time() if wall is None else wall
        start, end = wall - idle_s, wall - idle_s + NO_INPUT_LIMIT_S
        fmt = "%Y-%m-%d %H:%M"
        line = "%s  ->  %s   %.0f h counted with video playing and no mouse/keys (maybe asleep)\n" % (
            time.strftime(fmt, time.localtime(start)), time.strftime(fmt, time.localtime(end)),
            NO_INPUT_LIMIT_S / 3600)
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            pass
        return line

# what each block sets; keys are Settings fields
BLOCKS = {
    "heavy":  {"label": "HEAVY", "why": "large depth: stretches how far you can fuse",
               "depth_gain": 3.0, "ai_scope": "media", "sparse": False, "stereo_dots": False},
    "sparse": {"label": "SPARSE", "why": "depth on edges only: your brain fills the surfaces",
               "depth_gain": 1.5, "ai_scope": "media", "sparse": True, "stereo_dots": False},
    "ai_all": {"label": "AI EVERYWHERE", "why": "AI depth on the whole screen",
               "depth_gain": 1.5, "ai_scope": "everything", "sparse": False, "stereo_dots": False},
    "fine":   {"label": "FINE", "why": "tiny depth steps near your limit (elements ~12\", cursor ~15\")",
               "depth_gain": 0.4, "ai_scope": "media", "sparse": False, "stereo_dots": False},
    "dots":   {"label": "STEREO DOTS", "why": "hidden shapes only stereo can see",
               "depth_gain": 1.0, "ai_scope": "media", "sparse": False, "stereo_dots": True},
}
MEDIA_BLOCKS = ("heavy", "sparse", "ai_all")
INTERFACE_BLOCKS = ("fine", "dots")
FIXED_ORDER = ("heavy", "sparse", "ai_all", "fine")
RESUME_MIN_S = 5 * 60.0         # after dots, a paused block with less left than this is skipped
CONTROLLED = ("depth_gain", "ai_scope", "sparse", "stereo_dots")   # keys locked while auto runs


class AutoTrainer:
    def __init__(self, load=True, cycle="screen"):
        self.cycle = cycle                 # "screen" or "fixed" (see the top of this file)
        self.block = None
        self.elapsed = 0.0                 # active seconds spent in the current block
        self.idx = {"media": 0, "interface": 0, "fixed": 0}
        self.paused_block = None           # fixed cycle: [block, elapsed] waiting while dots run
        self.days = {}                     # "YYYY-MM-DD" -> {block: seconds}
        self.ramp_from = None
        self.ramp_t = 0.0
        self.media_frac = 0.0              # smoothed share of the screen that is photo/video
        self._dirty_at = 0.0
        self._saved_at = time.monotonic()
        self.persist = load      # tests run from a blank state and never write the file
        self.configure()
        if load:
            self.load()

    def configure(self, order=None, minutes=None, depth=None, rise_pct=0.0):
        """Training plan from settings: the fixed cycle's blocks in order (plan_order), minutes and
        depth per block (plan_minutes, block_depth; missing = the usual), and depth_rise_pct: every
        block's depth grows this many % per 10 hours of training, at most doubled."""
        order = [b for b in (order or []) if b in BLOCKS]
        self.order = tuple(order) or FIXED_ORDER
        self.minutes = {k: float(v) for k, v in (minutes or {}).items() if k in BLOCKS and float(v) > 0}
        self.depth = {k: float(v) for k, v in (depth or {}).items() if k in BLOCKS and float(v) > 0}
        self.rise_pct = max(0.0, float(rise_pct or 0.0))
        self._rise_at, self._rise = -1e9, 1.0

    def minutes_for(self, block, default):
        return self.minutes.get(block, default)

    def depth_of(self, block):
        """The block's depth now: its own value times the rise for the hours trained so far."""
        if self.rise_pct > 0.0 and time.monotonic() - self._rise_at > 60.0:
            self._rise_at = time.monotonic()
            hours = sum(sum(per.values()) for per in self.days.values()) / 3600.0
            self._rise = 1.0 + min(1.0, self.rise_pct / 100.0 * hours / 10.0)
        base = self.depth.get(block, BLOCKS[block]["depth_gain"])
        return round(base * (self._rise if self.rise_pct > 0.0 else 1.0), 3)

    # ------------------------------------------------------------ persistence
    def load(self):
        try:
            with open(STATE_PATH, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("block") in BLOCKS:
                self.block = d["block"]
                self.elapsed = float(d.get("elapsed", 0.0))
            self.idx.update(d.get("idx", {}))
            self.days = d.get("days", {})
            p = d.get("paused")
            if isinstance(p, list) and len(p) == 2 and p[0] in BLOCKS:
                self.paused_block = [p[0], float(p[1])]
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            # unreadable: keep it aside so the next save can't wipe the training history with it
            try:
                os.replace(STATE_PATH, STATE_PATH + ".damaged-%d" % int(time.time()))
            except OSError:
                self.persist = False

    def save(self):
        if not self.persist:
            return
        self._saved_at = time.monotonic()
        tmp = STATE_PATH + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"block": self.block, "elapsed": round(self.elapsed, 1), "idx": self.idx,
                           "paused": self.paused_block,
                           "days": {d: {b: round(s, 1) for b, s in per.items()} for d, per in self.days.items()}}, f, indent=1)
            os.replace(tmp, STATE_PATH)
        except OSError:
            pass

    # ------------------------------------------------------------ rotation
    def _pick_next(self):
        if self.cycle == "fixed":
            kind, order = "fixed", self.order
        else:
            kind = "media" if self.media_frac > 0.15 else "interface"
            order = MEDIA_BLOCKS if kind == "media" else INTERFACE_BLOCKS
        i = int(self.idx.get(kind, 0)) % len(order)
        if kind == "fixed" and order[i] == self.block and len(order) > 1:
            i = (i + 1) % len(order)      # never the same block twice in a row ( on
                                          # the switch from the screen cycle: HEAVY then HEAVY again)
        self.idx[kind] = i + 1
        return order[i]

    def _after_block(self, block_minutes):
        """The block that follows the current one: (block, elapsed, resumed)."""
        if self.cycle == "fixed" and self.block == "dots" and self.paused_block:
            b, el = self.paused_block
            self.paused_block = None
            if self.minutes_for(b, block_minutes) * 60 - el >= RESUME_MIN_S:
                return b, el, True
            # under 5 minutes were left: it counts as done, the rotation moves on
        return self._pick_next(), 0.0, False

    def dots_key(self, current_gain, block_minutes):
        """Ctrl+Alt+D in the fixed cycle: dots take over now (the running block waits), or, while
        dots run, end them. Returns the flash (title, detail), or None outside the fixed cycle."""
        if self.cycle != "fixed" or self.block is None:
            return None
        if self.block == "dots":
            self.block, self.elapsed, resumed = self._after_block(block_minutes)
        else:
            self.paused_block = [self.block, self.elapsed]
            self.block, self.elapsed, resumed = "dots", 0.0, False
        self.ramp_from, self.ramp_t = current_gain, 0.0
        self.save()
        return self.announce(resumed=resumed, minutes=self.minutes_for(self.block, block_minutes))

    def start(self, current_gain, block_minutes):
        """Auto switched on (or the app started with it on). Returns the flash (title, detail)."""
        if self.block is None:
            self.block = self._pick_next()
            self.elapsed = 0.0
        self.ramp_from, self.ramp_t = current_gain, 0.0
        return self.announce(resumed=self.elapsed > 0, minutes=self.minutes_for(self.block, block_minutes))

    def announce(self, resumed=False, minutes=20.0):
        b = BLOCKS[self.block]
        left = max(0.0, minutes * 60 - self.elapsed) / 60
        return ("AUTO: " + b["label"], "%s%s  |  depth x%.2f  |  %.0f min" % (
            "resumed  |  " if resumed else "", b["why"], self.depth_of(self.block), left))

    def update(self, dt, active, media_frac, block_minutes):
        """Advance by dt seconds. Returns (settings to apply, flash or None)."""
        self.media_frac += (media_frac - self.media_frac) * min(1.0, dt / 30.0)
        flash = None
        if active:
            self.elapsed += dt
            day = time.strftime("%Y-%m-%d")
            per = self.days.setdefault(day, {})
            per[self.block] = per.get(self.block, 0.0) + dt   # not rounded: a frame's 0.013 s would vanish
            if time.monotonic() - self._saved_at >= SAVE_EVERY_S:
                self.save()                    # was only at block ends and clean exits
            if self.elapsed >= self.minutes_for(self.block, block_minutes) * 60:
                prev_gain = self.depth_of(self.block)
                self.block, self.elapsed, resumed = self._after_block(block_minutes)
                self.ramp_from, self.ramp_t = prev_gain, 0.0
                flash = self.announce(resumed=resumed, minutes=self.minutes_for(self.block, block_minutes))
                self.save()
        self.ramp_t += dt
        b = BLOCKS[self.block]
        k = min(1.0, self.ramp_t / RAMP_S)
        goal = self.depth_of(self.block)
        start = goal if self.ramp_from is None else self.ramp_from
        out = {key: b[key] for key in CONTROLLED}
        out["depth_gain"] = round(start + (goal - start) * k, 3)
        if time.perf_counter() - self._dirty_at > 30.0:   # keep the file current without writing often
            self._dirty_at = time.perf_counter()
            self.save()
        return out, flash

    def today_minutes(self):
        per = self.days.get(time.strftime("%Y-%m-%d"), {})
        return {k: round(v / 60.0) for k, v in per.items()}
