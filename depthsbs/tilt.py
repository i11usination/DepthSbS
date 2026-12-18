"""View switching and tilt training (settings auto_views, tilt_train).

Tilt: the two halves are moved up/down against each other, by what the pair would have if the whole
picture were rotated around the screen's centre (= tilting the head the other way). The text stays
upright and sharp (whole pixels). Clockwise: left half up, right half down. Depth amounts (the
sideways difference between the eyes) are not touched.

Schedule inside each auto block of 20 min, from the block's own clock (so it survives a restart):
    parallel: 5 min clockwise, 5 min anticlockwise  |  cross: 5 min clockwise, 5 min anticlockwise
FINE tilts like the rest (it was level before). Only the stereo
dots stay level. Before the view changes the tilt eases back to level.

Calibration (Ctrl+Alt+U): the tilt grows until the picture splits and you press SPACE, 5
times each way, the two ways in turn (each growth starts only once SPACE says it is one picture), first in the view now showing, then in the other. Each growth
starts at a random angle and speed, so the press can't be timed from habit. Presses far from the
others (too early by mistake) are left out, the rest are averaged: that is the max. Training runs
at TRAIN_PART of it. No max yet = no tilt: an angle is never guessed.

Max angles, their history and the minutes per view are kept in tilt_state.json; training hours
stay in auto_state.json, shared with the other start files.
"""
import json
import math
import os
import random
import time

from .config import ROOT

STATE_PATH = os.path.join(ROOT, "tilt_state.json")
TRAIN_PART = 0.9                # share of the measured max used in training
LEVEL_BLOCKS = ("dots",)
MAX_DEG = 20.0                  # each half then moves 164 px; the black bars are 270 px
UP_DPS, DOWN_DPS = 0.2, 0.6     # training: degrees a second away from level / back toward it
WARN_S = 5.0                    # "cross view in 5 s"
PRESSES = 5                     # each way, each view (10 took too long)
REST_S = 4.0                    # calibration: at least this long between growths; the next one then waits for
                                # SPACE ("it is one picture"). It once started by itself after 3 s:
                                # the eyes were still set to the last direction, so the other one broke at once
BACK_DPS = 1.5                  # calibration: back to level, slow enough for the eyes to follow
READY_LIMIT_S = 120.0           # nobody answers: stop, so SPACE goes back to the other programs
BREAK_S = 30.0                  # training: level between the two directions, for the same reason
TO_START_DPS = 1.5
RISE_DPS = (0.3, 0.5)
START_PART = (0.3, 0.6)         # from the third growth on it starts at this part of the median so far
NAMES = {1: "clockwise", -1: "anticlockwise"}


def _key(cmd):
    from .hotkeys import key_name
    return key_name(cmd)


def view_name(parallel):
    return "parallel" if parallel else "cross"


def key_of(parallel, way):
    return "%s_%s" % (view_name(parallel), "cw" if way > 0 else "ccw")


def tilt_px(deg, half_px):
    """Height difference between the halves' centres, whole px, as rotating the pair would give."""
    return int(round(half_px * math.sin(math.radians(deg))))


def robust_max(presses):
    """(max, kept, left out): the mean of the presses that agree with each other."""
    v = sorted(presses)
    med = _median(v)
    spread = _median(sorted(abs(x - med) for x in v)) * 1.4826
    lim = max(0.3, 0.08 * med, 2.5 * spread)
    kept = [x for x in v if abs(x - med) <= lim]
    return sum(kept) / len(kept), kept, [x for x in v if abs(x - med) > lim]


def _median(v):
    n = len(v)
    return (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0) if n else 0.0


def plan(block, elapsed, block_s, switch_s=0.0):
    """(parallel, way, seconds until the view changes or the block ends) at this point of a block.
    switch_s > 0 (setting view_switch_minutes): the view changes every switch_s instead of halfway,
    each stretch half clockwise, half anticlockwise."""
    if block == "dots":
        return True, 0, max(0.0, block_s - elapsed)
    if switch_s > 0.0:
        n, into = divmod(elapsed, switch_s)
        parallel = int(n) % 2 == 0
        left = max(0.0, min(switch_s - into, block_s - elapsed))
        way = 0 if block in LEVEL_BLOCKS else (1 if into < switch_s / 2.0 else -1)
        return parallel, way, left
    q = min(3, max(0, int(elapsed / (block_s / 4.0))))
    parallel = q < 2
    left = max(0.0, (block_s / 2.0 if parallel else block_s) - elapsed)
    way = 0 if block in LEVEL_BLOCKS else (1 if q % 2 == 0 else -1)
    return parallel, way, left


class Calibration:
    """One run: both ways in turn, PRESSES each, in one view and then the other."""

    def __init__(self, parallel, rng=None):
        self.rng = rng or random.Random()
        self.views = [parallel, not parallel]
        self.angle = 0.0
        self.missed = 0                     # growths in a row that reached MAX_DEG with no press
        self._begin_view()

    def _begin_view(self):
        self.parallel = self.views.pop(0)
        self.got = {1: [], -1: []}
        self.way = self.rng.choice((1, -1))     # neither direction always goes first
        self._rest()

    def _rest(self):
        self.phase, self.t = "rest", 0.0

    def message(self):
        n = len(self.got[self.way]) + 1
        what = {"rest": "returning to level",
                "ready": "press SPACE when you see ONE picture   (Esc stops)",
                "rise": "%s: press SPACE when it splits" % NAMES[self.way]}[self.phase]
        return "%s  %d of %d" % (view_name(self.parallel).upper(), n, PRESSES), what

    def press(self):
        """SPACE. Returns None, or {"view": parallel, "got": {way: presses}, "last": bool} when a
        view is finished. While level it means "I see one picture": the next growth starts."""
        if self.phase == "ready":
            past = self.got[self.way]
            self.start = _median(sorted(past)) * self.rng.uniform(*START_PART) if len(past) >= 2 else 0.0
            self.speed = self.rng.uniform(*RISE_DPS)
            self.phase = "rise"
            return None
        if self.phase == "rest" or abs(self.angle) < 0.3:
            return None
        self.missed = 0
        self.got[self.way].append(abs(self.angle))
        self._rest()
        if len(self.got[-self.way]) < PRESSES:
            self.way = -self.way
        if len(self.got[1]) < PRESSES or len(self.got[-1]) < PRESSES:
            return None
        done = {"view": self.parallel, "got": self.got, "last": not self.views}
        if self.views:
            self._begin_view()
        return done

    def update(self, dt):
        """Moves the tilt on. Returns "repeat" / "stop" when a growth got to the end with no press."""
        self.t += dt
        if self.phase == "rest":
            self.angle = _toward(self.angle, 0.0, BACK_DPS * dt)
            if self.t >= REST_S and self.angle == 0.0:
                self.phase, self.t = "ready", 0.0
        elif self.phase == "ready":
            if self.t >= READY_LIMIT_S:
                return "stop"
        elif self.phase == "rise":
            rate = TO_START_DPS if abs(self.angle) < self.start else self.speed
            self.angle = _toward(self.angle, self.way * MAX_DEG, rate * dt)
            if abs(self.angle) >= MAX_DEG:
                self.missed += 1
                self._rest()
                return "stop" if self.missed >= 2 else "repeat"
        return None


def _toward(v, target, step):
    return min(target, v + step) if v < target else max(target, v - step)


class TiltTrainer:
    def __init__(self, persist=True, path=STATE_PATH, views=True, tilt=True):
        self.views, self.tilt = views, tilt     # settings auto_views, tilt_train
        self.on = True                          # Ctrl+Alt+R; on again at every start
        self.angle = 0.0
        self.cal = None
        self.max = {}                           # "parallel_cw" -> degrees
        self.history = []
        self.days = {}                          # date -> {"parallel": seconds, "cross": seconds}
        self.now = None                         # (block, parallel, way) announced last
        self.warned = False
        self.pause = 0.0                        # seconds of level left between the two directions
        self.quiet = False                      # after a calibration: its result stays readable
        self.persist, self.path = persist, path
        self._saved = time.monotonic()
        if persist:
            self.load()

    # ------------------------------------------------------------ file
    def load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            self.max = {k: float(v) for k, v in d.get("max", {}).items()}
            self.history = list(d.get("history", []))
            self.days = dict(d.get("days", {}))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError, TypeError):
            try:
                os.replace(self.path, self.path + ".damaged-%d" % int(time.time()))
            except OSError:
                self.persist = False

    def save(self):
        self._saved = time.monotonic()
        if not self.persist:
            return
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"max": {k: round(v, 2) for k, v in self.max.items()}, "history": self.history,
                           "days": {d: {k: round(s, 1) for k, s in p.items()} for d, p in self.days.items()}},
                          f, indent=1)
            os.replace(tmp, self.path)
        except OSError:
            pass

    # ------------------------------------------------------------ training
    def goal(self, parallel, way):
        """Training angle in degrees (signed); 0 when level, switched off or never calibrated."""
        if not (way and self.on and self.tilt):
            return 0.0
        return way * TRAIN_PART * self.max.get(key_of(parallel, way), 0.0)

    def describe(self, parallel, way, block=None, left_s=0.0):
        if not way and block in LEVEL_BLOCKS and self.tilt and self.on:
            return "%s stays level, tilt is back in %d min" % (block.upper(), max(1, math.ceil(left_s / 60.0)))
        if not way:
            return "level (no tilt in this mode)"
        if not self.on:
            return "tilt is off   (%s turns it on)" % _key("tilt")
        m = self.max.get(key_of(parallel, way))
        if m is None:
            return "no tilt yet: %s finds your max" % _key("cal")
        return "tilt %s %.1f deg   (%d%% of %.1f)" % (NAMES[way], m * TRAIN_PART, round(TRAIN_PART * 100), m)

    def update(self, dt, block, elapsed, block_s, active=True, own_view=True):
        """One frame of auto mode. Returns (parallel, message or None)."""
        parallel, way, left = plan(block, elapsed, block_s, getattr(self, "switch_s", 0.0))
        if not self.views:
            parallel, left = own_view, max(0.0, block_s - elapsed)
        if not self.tilt:
            way = 0
        msg = None
        if self.now is None or self.now[1] != parallel or self.now[0] != block:
            self.angle = 0.0                    # (already level, except after Ctrl+Alt+D)
            self.warned, self.pause = False, 0.0
        elif self.now[2] and way and self.now[2] != way:
            self.pause = BREAK_S
        if self.now != (block, parallel, way):
            # the block's own start message stays up: the view then shows in its second line
            if not self.quiet:
                msg = (view_name(parallel).upper() + " VIEW", self.describe(parallel, way, block, block_s - elapsed))
            self.now, self.quiet = (block, parallel, way), False
        goal = self.goal(parallel, way)
        if left <= abs(self.angle) / DOWN_DPS + WARN_S:
            goal = 0.0                          # level again before the view changes
        if self.pause > 0.0:                    # the other direction: down to level, stay there, then up
            goal = 0.0
            if self.angle == 0.0:
                self.pause -= dt
        if self.views and block != "dots" and left <= WARN_S and not self.warned:
            self.warned = True
            msg = ("%s in %d s" % (view_name(not parallel).upper(), WARN_S), "")
        rate = UP_DPS if abs(goal) > abs(self.angle) and goal * self.angle >= 0 else DOWN_DPS
        self.angle = _toward(self.angle, goal, rate * dt)
        if active:
            per = self.days.setdefault(time.strftime("%Y-%m-%d"), {})
            per[view_name(parallel)] = per.get(view_name(parallel), 0.0) + dt
            if time.monotonic() - self._saved >= 60.0:
                self.save()
        return parallel, msg

    def level(self, dt):
        """Auto is off: back to level."""
        self.now = None
        self.angle = _toward(self.angle, 0.0, DOWN_DPS * dt)

    # ------------------------------------------------------------ calibration
    def start_cal(self, parallel, rng=None):
        self.cal = Calibration(parallel, rng)
        return self.cal.message()

    def finish_view(self, done):
        """Stores a finished view. Returns (message, text for the log)."""
        parts, logs = [], []
        for way in (1, -1):
            m, kept, out = robust_max(done["got"][way])
            k = key_of(done["view"], way)
            self.max[k] = m
            self.history.append({"when": time.strftime("%Y-%m-%d %H:%M"), "what": k, "max": round(m, 2),
                                 "presses": [round(x, 2) for x in done["got"][way]],
                                 "left_out": [round(x, 2) for x in out]})
            parts.append("%s %.1f" % (NAMES[way], m))
            logs.append("%s max %.2f deg from %d presses (%.2f-%.2f), left out %s" % (
                k, m, len(kept), kept[0], kept[-1], [round(x, 2) for x in out]))
        self.save()
        return (view_name(done["view"]).upper() + " saved", "max: " + ", ".join(parts) + " deg"), "; ".join(logs)

    def keep_unfinished(self):
        """Stopped early: the presses made in this view go into the history (no max is set from
        them). Returns the text for the log, or "" when there were none."""
        out = []
        for way in (1, -1):
            v = [round(x, 2) for x in self.cal.got[way]] if self.cal else []
            if v:
                k = key_of(self.cal.parallel, way)
                self.history.append({"when": time.strftime("%Y-%m-%d %H:%M"), "what": k, "unfinished": True,
                                     "presses": v})
                out.append("%s %s" % (k, v))
        if out:
            self.save()
        return "; ".join(out)

    def stop_cal(self):
        self.cal = None
        self.angle = 0.0
        self.now, self.quiet = None, True
