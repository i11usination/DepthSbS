"""Background analysis of the captured screen:
- media mask: which parts are photos/video (many colours) vs interface/text (few colours)
- AI depth (Depth Anything V2 Small on the GPU via DirectML) for the media area
- anchor candidates: plain spots right next to a figure
Results are published as plain attributes; the render thread reads them."""
import os
import queue
import threading
import time
import weakref
from collections import deque

import numpy as np

from .config import ROOT
from .media import MediaFinder, same_pixels
from . import motion

MODEL_PATH = os.path.join(ROOT, "models", "model.onnx")


def gpu_order():
    """[(DirectML device id, name, dedicated memory bytes)] of the real graphics chips, the one
    with the most own memory first (usually the separate card). Software adapters are left out.
    The ids are DXGI's adapter order, which DirectML's device_id follows."""
    try:
        import ctypes
        from dxcam.util.io import enum_dxgi_adapters
        from dxcam._libs.dxgi import DXGI_ADAPTER_DESC1
        out = []
        for i, a in enumerate(enum_dxgi_adapters()):
            d = DXGI_ADAPTER_DESC1()
            a.GetDesc1(ctypes.byref(d))
            if d.Flags & 2 or d.VendorId == 0x1414:      # DXGI_ADAPTER_FLAG_SOFTWARE / Microsoft Basic Render
                continue
            out.append((i, d.Description, int(d.DedicatedVideoMemory or 0)))
        return sorted(out, key=lambda t: -t[2])
    except Exception:
        return [(0, "default", 0)]
LIGHT_PATH = os.path.join(ROOT, "models", "model_light.onnx")   # half-size numbers (ai_light_model)
# picture shapes the AI input can take (ai_fit_shape): width / height; the pixel count stays that of
# ai_input, and small pictures get a half or quarter of it (no more pixels than the picture has)
ASPECTS = (16 / 9, 4 / 3, 1.0, 3 / 4, 9 / 16)
def _tile_change(d):
    """Largest mean change over the tiles of an 8 x 8 grid (the whole area if it is tiny)."""
    h, w = d.shape[0] // 8 * 8, d.shape[1] // 8 * 8
    if h == 0 or w == 0:
        return float(d.mean())
    t = d[:h, :w].reshape(8, h // 8, 8, w // 8, -1)
    return float(t.mean(axis=(1, 3, 4)).max())


STILL_SHARP_S = 1.0   # a picture unchanged this long gets one depth map at double size (ai_sharp_stills)
FADE_S = 0.5          # the sharper map fades in over this long
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BLOCK = 8          # mask block size on the 1/4-scale image (= 32 screen px)
LOOK_EVERY = 0.28  # s between searches for photos and videos
PLAIN_BLOCK = 4    # plain-area block size on the 1/4-scale image (= 16 screen px)
_RGB = np.arange(3)


def _dilate(m, it=1):
    for _ in range(it):
        p = np.pad(m, 1)
        m = (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] |
             p[1:-1, 2:] | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])
    return m


def _dilate_sep(m, r):
    """Square dilation of radius r, done as a row pass then a column pass."""
    out = m.copy()
    for k in range(1, r + 1):
        out[:, k:] |= m[:, :-k]
        out[:, :-k] |= m[:, k:]
    m2 = out.copy()
    for k in range(1, r + 1):
        out[k:, :] |= m2[:-k, :]
        out[:-k, :] |= m2[k:, :]
    return out


def _erode(m, it=1):
    return ~_dilate(~m, it)


def _box_mean(a, r):
    """Mean over a (2r+1)^2 box using integral images."""
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").astype(np.float64)
    s = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    out = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return (out / (k * k)).astype(np.float32)


_MEAN3 = None


def _mean_rgb(img):
    """img.astype(np.float32).mean(axis=2) * (1.0 / 255.0) for a uint8 RGB picture (brightness 0..1).
    The three colours are whole numbers, so their float sum is exact in any order and the result
    depends on that sum (0..765) alone: it is looked up in a table made with the very same expression."""
    global _MEAN3
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        return img.astype(np.float32).mean(axis=2) * (1.0 / 255.0)
    if _MEAN3 is None:
        t = np.arange(766)
        t = np.stack([np.minimum(t, 255), np.clip(t - 255, 0, 255), np.clip(t - 510, 0, 255)], axis=1).astype(np.uint8)
        _MEAN3 = (t[None].astype(np.float32).mean(axis=2) * (1.0 / 255.0))[0]
    t = np.add(img[..., 0], img[..., 1], dtype=np.uint16)
    t += img[..., 2]
    return _MEAN3[t]


def _on(a):
    """a > 0.5 (for whole-number bytes that is a > 0, without a float copy)."""
    return a > 0 if a.dtype == np.uint8 else a > 0.5


def _block_most(g, b, f):
    """Largest (f = np.maximum) or smallest (np.minimum) value of every b x b block."""
    m = f(g[0::b], g[1::b])
    for k in range(2, b):
        f(m, g[k::b], out=m)
    r = f(m[:, 0::b], m[:, 1::b])
    for k in range(2, b):
        f(r, m[:, k::b], out=r)
    return r


def _quarter(frame):
    """np.ascontiguousarray(frame[::2, ::2]): every 2nd pixel of every 2nd row (colour by colour is quicker)."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        return np.ascontiguousarray(frame[::2, ::2])
    out = np.empty(((frame.shape[0] + 1) // 2, (frame.shape[1] + 1) // 2, 3), frame.dtype)
    for c in range(3):
        out[..., c] = frame[::2, ::2, c]
    return out


class Analyzer(threading.Thread):
    def __init__(self, settings, get_frame):
        super().__init__(daemon=True, name="analysis")
        self.s = settings
        self.get_frame = get_frame
        self.stop_flag = False
        # published results
        self.mask = None            # float32 (rows, cols) in 0..1, block grid
        self.mask_shape_px = None   # (h, w) in quarter-scale pixels the grid covers
        self.media_rects = None     # media_guard: bool grid of 32 px blocks showing picture content
        self.found_at = -1e9        # last photo search outside the media scope
        self._mask_ema = None       # photo search state (_look): mask, searches in a row unchanged,
        self._same = 0              # time of the last search, where the AI works
        self._looked = 0.0
        self._media_px = None
        self._finder = None         # finder_thread: the search thread, once started
        self._jobs, self._results = queue.Queue(), queue.Queue()   # ai_pipeline
        self._busy = False
        self._infer_thread = None
        self._finder_ms = 0.0
        self._last_soft = False
        self.ai = None              # float32 (h, w) normalized 0 (far) .. 1 (near)
        self.ai_rect = (0.0, 0.0, 1.0, 1.0)  # normalized screen rect the ai map covers
        self.guide = None           # uint8 RGB, same size as ai: the picture ai was made from
        self.anchor_cands = None    # (N, 2) int screen px of plain spots next to figures
        self.plain = None           # float32 block grid, 1 = plain area (stereo dots go there)
        self.plain_shape_px = None  # (h, w) in quarter-scale px the plain grid covers
        self.ai_ms = 0.0
        self.rate = 0.0
        self._tick = 0
        self._last_scope = None
        self.ai_device = None
        self.error = None
        self._prev_small = None
        self.finder = MediaFinder()
        self._lohi = None
        self._session = None
        self._inp = None
        self.still = False   # the picture under AI depth hasn't changed since the last depth map
        self.ai_fresh = True  # False: the published map is the last AI map moved/sharpened, not a new one
        self.moved = 0        # depth maps moved with the picture (ai_follow_motion), a running count
        self.sharpened = 0    # still pictures given a double-size depth map
        self._gpu = threading.Lock()   # graphics card: one load or AI run at a time
        self._loading = False
        self._ai_owed = False
        self.skips = dict.fromkeys(("passes", "unchanged", "loading", "no model", "no media"), 0)   # why the AI didn't run (logged and reset every 10 s)
        self.loads = 0          # extra model sizes loaded so far, and seconds spent (AI waits meanwhile)
        self.extra_load_s = 0.0
        self.load_log = []      # sizes loaded since the last log line
        self._last_frame = None
        self._sessions = {}   # (model file, w, h) -> (session, input name, input type)
        self.keep_cap = 99    # ai_keep_sizes, lowered when the graphics card has little memory
        self._wanted = queue.Queue()
        self._asked = set()
        self._ai_times = weakref.WeakKeyDictionary()   # session -> its last run times, s (_run_model)
        self._fresh = None    # the last AI map as published, its picture (brightness), rect, picture
        self._still_since = None
        self._sharp_done = False
        self._fade = None
        self._moved_at = 0.0
        # still screen: the part of the anchor / plain-area search that depends on the
        # picture alone is kept and reused while the picture and the media area are exactly the same
        # (checked against private copies); random picks and smoothing go on as always
        self._anchor_last = None    # (picture, media area, (ys, xs))
        self._plain_last = None     # (picture, media area, plain grid before smoothing)

    # ------------------------------------------------------------ model
    def _new_session(self, path, w, h, dev):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        for name, val in (("batch_size", 1), ("height", h), ("width", w)):
            so.add_free_dimension_override_by_name(name, val)
        if dev == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            providers = [("DmlExecutionProvider", {"device_id": dev})]
        sess = ort.InferenceSession(path, so, providers=providers)
        inp = sess.get_inputs()[0]
        dt = np.float16 if "float16" in inp.type else np.float32
        x = np.zeros((1, 3, h, w), dt)
        sess.run(None, {inp.name: x})
        sess.run(None, {inp.name: x})
        return sess, inp.name, dt

    def _load_model(self):
        w, h = self.s.ai_input
        cards = gpu_order()
        devices = [self.s.ai_device] if self.s.ai_device >= 0 else [i for i, _, _ in cards]
        devices.append("cpu")          # no graphics card that works: the processor (slower)
        last = None
        for dev in devices:
            try:
                sess, name, dt = self._new_session(MODEL_PATH, w, h, dev)
                self._session, self._inp, self.ai_device = sess, name, dev
                vram = next((m for i, _, m in cards if i == dev), 0)
                if dev == "cpu":
                    self.keep_cap = 2
                    self.s.ai_max_rate = min(self.s.ai_max_rate, 3.0)
                elif vram < 3 << 30:       # small or shared graphics memory
                    self.keep_cap = 4
                if last is not None:
                    self.error = "AI on %s (%s)" % (dev, last)
                self._sessions[(MODEL_PATH, w, h)] = (sess, name, dt)
                threading.Thread(target=self._loader, daemon=True, name="ai-loader").start()
                return
            except Exception as e:  # try next adapter
                last = e
        raise RuntimeError("could not load depth model: %s" % last)

    def _loader(self):
        """Loads the extra model sizes/files asked for, one at a time, while the AI keeps running
        with what it has (a new shape then shows ~2-4 s later)."""
        while not self.stop_flag:
            try:
                key = self._wanted.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                # one thing on the graphics card at a time: loading next to a running AI gave a
                # DirectML "Unspecified error" in a live test (depth blinked out)
                with self._gpu:
                    self._loading = True
                    t_load = time.perf_counter()
                    try:
                        got = self._new_session(key[0], key[1], key[2], self.ai_device)
                    finally:
                        self._loading = False
                self.loads += 1          # model loads pause the AI: logged to catch reload loops
                took = time.perf_counter() - t_load
                self.extra_load_s += took
                self.load_log.append("%dx%d %.1fs" % (key[1], key[2], took))
                self._sessions[key] = got
                keep = max(1, min(self.keep_cap, int(getattr(self.s, "ai_keep_sizes", 4))))
                for k in [k for k in self._sessions if k[1:] != tuple(self.s.ai_input)][:-keep]:
                    del self._sessions[k]       # keep at most ai_keep_sizes extra sizes on the card
                    self._asked.discard(k)      # (asked for again if needed later)
            except Exception as e:
                self.error = "could not load %s %dx%d: %s" % (os.path.basename(key[0]), key[1], key[2], e)
                # most likely out of graphics memory: keep one size fewer and free the oldest
                extra = [k for k in self._sessions if k[1:] != tuple(self.s.ai_input)]
                self.keep_cap = max(1, len(extra) - 1)
                for k in extra[:len(extra) - self.keep_cap]:
                    del self._sessions[k]
                    self._asked.discard(k)
                self._asked.discard(key)

    def _session_for(self, w, h):
        """The session for this input size (and model file), or None while it is still loading."""
        path = LIGHT_PATH if self.s.ai_light_model and os.path.exists(LIGHT_PATH) else MODEL_PATH
        key = (path, w, h)
        if key in self._sessions:
            return self._sessions[key]
        if key not in self._asked:
            self._asked.add(key)
            self._wanted.put(key)
        return None

    def _input_size(self, rw, rh, scale=1.0):
        """AI input (w, h) for a picture of rw x rh half-size px (ai_fit_shape): the nearest of
        ASPECTS, the pixel count of ai_input (half or quarter of it for small pictures), times
        scale (2 for a sharper still), in multiples of 14."""
        w0, h0 = self.s.ai_input
        if not self.s.ai_fit_shape:
            return int(w0 * scale) // 14 * 14, int(h0 * scale) // 14 * 14
        a = min(ASPECTS, key=lambda x: abs(np.log(x * rh / rw)))
        px = float(w0 * h0)
        if rw * rh <= 0.25 * px:
            px *= 0.25
        elif rw * rh <= 0.5 * px:
            px *= 0.5
        w = max(112, int(round(np.sqrt(px * a) * scale / 14)) * 14)
        h = max(112, int(round(np.sqrt(px / a) * scale / 14)) * 14)
        return w, h

    # ------------------------------------------------------------ mask
    def _media_mask(self, small):
        """small: (H, W, 3) uint8 quarter-scale RGB. Returns bool block grid."""
        H, W, _ = small.shape
        Hp = -(-H // BLOCK) * BLOCK
        Wp = -(-W // BLOCK) * BLOCK
        img = np.pad(small, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="edge")
        q = (img >> 4).astype(np.int16)
        code = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
        rows, cols = Hp // BLOCK, Wp // BLOCK
        blocks = code.reshape(rows, BLOCK, cols, BLOCK).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
        srt = np.sort(blocks, axis=2)
        uniq = 1 + (np.diff(srt, axis=2) != 0).sum(axis=2)
        media = uniq >= 14
        if self._prev_small is not None and self._prev_small.shape == small.shape:
            diff = np.abs(small.astype(np.int16) - self._prev_small.astype(np.int16)).sum(axis=2)
            diff = np.pad(diff, ((0, Hp - H), (0, Wp - W)), mode="edge")
            moving = diff.reshape(rows, BLOCK, cols, BLOCK).mean(axis=(1, 3)) > 12
            media |= moving & (uniq >= 8)
        self._prev_small = small
        media = _erode(_dilate(media, 2), 2)   # close small holes (smooth skies, flat skin)
        media = _dilate(_erode(media, 1), 1)   # drop isolated specks (icons, emoji)
        return media, (Hp, Wp)

    # ------------------------------------------------------------ plain areas (stereo dots)
    def _plain_mask(self, small, media_px):
        """Plain areas: 16x16 screen-px blocks whose brightness barely varies (page
        backgrounds, empty panels), not photos/video, in regions at least ~80 px across,
        kept ~16 px away from text. Returns a float block grid (0..1) and its size in
        quarter-scale px."""
        H, W = small.shape[:2]
        B = PLAIN_BLOCK
        Hp, Wp = -(-H // B) * B, -(-W // B) * B
        last = self._plain_last
        if last is not None and same_pixels(last[0], small) and same_pixels(last[1], media_px):
            m = last[2]
            prev = self.plain
            if prev is not None and prev.shape == m.shape:
                return 0.5 * prev + 0.5 * m, (Hp, Wp)
            return m.copy(), (Hp, Wp)
        g = np.pad(_mean_rgb(small), ((0, Hp - H), (0, Wp - W)), mode="edge")
        rows, cols = Hp // B, Wp // B
        blk = g.reshape(rows, B, cols, B)
        var = (blk * blk).mean(axis=(1, 3)) - blk.mean(axis=(1, 3)) ** 2
        if B >= 2:      # largest - smallest of each block (no sums: the order cannot matter)
            rng = _block_most(g, B, np.maximum) - _block_most(g, B, np.minimum)
        else:
            rng = blk.max(axis=(1, 3)) - blk.min(axis=(1, 3))
        plain = (var < 0.00006) & (rng < 0.04)
        med = np.pad(media_px, ((0, Hp - H), (0, Wp - W)), mode="edge")
        plain &= ~med.reshape(rows, B, cols, B).any(axis=(1, 3))
        opened = _dilate(_erode(plain, 2), 2)          # drop regions narrower than ~80 px
        plain = opened & _erode(plain, 1)               # keep a margin from text and edges
        m = plain.astype(np.float32)
        self._plain_last = (small.copy(), media_px.copy(), m.copy())
        prev = self.plain
        if prev is not None and prev.shape == m.shape:
            m = 0.5 * prev + 0.5 * m                    # steady: scrolling doesn't make dots flicker
        return m, (Hp, Wp)

    # ------------------------------------------------------------ anchors
    def _anchor_candidates(self, small, media_px):
        """Plain spots 8-24 screen px from a strong edge (works at 1/8 scale)."""
        last = self._anchor_last
        if last is not None and same_pixels(last[0], small) and same_pixels(last[1], media_px):
            ys, xs = last[2]
        else:
            g = _mean_rgb(small[::2, ::2])
            media = media_px[::2, ::2]
            mean = _box_mean(g, 1)
            var = _box_mean(g * g, 1) - mean * mean
            flat = var < 0.0004
            gx = np.abs(np.diff(g, axis=1, append=g[:, -1:]))
            gy = np.abs(np.diff(g, axis=0, append=g[-1:, :]))
            edge = (gx + gy) > 0.12
            near = _dilate_sep(edge, 3) & ~_dilate_sep(edge, 1)
            cand = flat & near & media
            ys, xs = np.nonzero(cand)
            self._anchor_last = (small.copy(), media_px.copy(), (ys, xs))
        if len(xs) == 0:
            return np.zeros((0, 2), np.int32)
        pick = np.random.randint(0, len(xs), size=min(200, len(xs)))
        return np.stack([xs[pick] * 8 + 4, ys[pick] * 8 + 4], axis=1).astype(np.int32)

    # ------------------------------------------------------------ AI
    def _media_changed(self, small, mask_px):
        """Did the picture under AI depth change since the last check? Compares a coarse
        (every 4th pixel) copy of the media area. Waking the graphics card for an
        unchanged picture is what made it overheat and throttle."""
        if mask_px is None:
            region = small
        else:
            ys = np.nonzero(mask_px.any(axis=1))[0]      # rows / columns that hold media: the same
            if len(ys) == 0:          # media gone: let _run_ai clear the depth map
                self._media_prev = None
                self.still = False
                return True
            xs = np.nonzero(mask_px.any(axis=0))[0]      # box as listing every media pixel gave
            region = small[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        sig = region[::4, ::4].astype(np.int16)
        prev = getattr(self, "_media_prev", None)
        # compared with the picture the current depth map was made from (kept until it changes),
        # so a slow pan still adds up to a change
        # judged per tile of an 8 x 8 grid, not over the whole area: with AI on the whole screen a video
        # in a window is a small part of it and its average change stayed under the bar, so the AI
        # never ran on it. Unchanged desktop pixels are exactly equal, so this adds no noise.
        changed = prev is None or prev.shape != sig.shape or _tile_change(np.abs(sig - prev)) > 1.0
        if changed:
            self._media_prev = sig
        self.still = not changed
        return changed

    def _run_ai(self, frame, mask_px):
        """frame: half-size RGB desktop. mask_px: bool quarter-scale media mask (None = everything)."""
        self._ai_output(self._ai_input(frame, mask_px))

    def _ai_input(self, frame, mask_px):
        """The graphics card part of a depth map: where, at what size, crop, run the AI. Returns
        None when there is nothing to do it on (the map is cleared), else what _ai_output needs.
        With ai_pipeline this runs on its own thread (_infer_loop) while the loop does the rest."""
        Hs, Ws = frame.shape[:2]
        k = 2   # quarter-scale mask px -> half-size frame px
        if mask_px is None:
            x0, y0, x1, y1 = 0, 0, Ws, Hs
        else:
            ys = np.nonzero(mask_px.any(axis=1))[0]      # rows / columns that hold media
            if len(ys) == 0:
                return None
            xs = np.nonzero(mask_px.any(axis=0))[0]
            x0, x1 = xs[0] * k, min(Ws, (xs[-1] + 1) * k)
            y0, y1 = ys[0] * k, min(Hs, (ys[-1] + 1) * k)
            padx, pady = (x1 - x0) // 20, (y1 - y0) // 20
            x0, y0 = max(0, x0 - padx), max(0, y0 - pady)
            x1, y1 = min(Ws, x1 + padx), min(Hs, y1 + pady)
            if (x1 - x0) < 32 or (y1 - y0) < 32:
                return None
        w, h = self._input_size(x1 - x0, y1 - y0)
        got = self._session_for(w, h)
        if got is None:                                   # that size is still loading: as before
            w, h = self.s.ai_input
            got = self._session_for(w, h) or (self._session, self._inp, np.float32)
        rgb = self._crop(frame, (x0, y0, x1, y1), w, h)
        t = time.perf_counter()
        d = self._infer(got, rgb)
        return {"d": d, "rgb": rgb, "rect": (x0, y0, x1, y1), "size": (Ws, Hs),
                "ms": (time.perf_counter() - t) * 1000}

    def _ai_output(self, r):
        """The processor part: normalise, steady it against the last map, publish."""
        if r is None:
            self.ai = None
            return
        d, rgb, (x0, y0, x1, y1), (Ws, Hs) = r["d"], r["rgb"], r["rect"], r["size"]
        self.ai_ms = r["ms"]
        # robust normalisation, smoothed over time so depth does not pump
        lo, hi = np.percentile(d, (2, 98))
        if self._lohi is None:
            self._lohi = np.array([lo, hi], np.float32)
        else:
            self._lohi = 0.7 * self._lohi + 0.3 * np.array([lo, hi], np.float32)
        lo, hi = self._lohi
        n = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
        t = rgb * 255.0                       # used twice below (brightness, guide)
        g = motion.gray(t) if self.s.ai_follow_motion else None
        fr = self._fresh
        levels = {}      # this picture's half / quarter size copies (motion.flow fills and reuses them)
        prev = fr["map"] if fr is not None else self.ai
        if self.s.ai_follow_motion and fr is not None and fr["gray"] is not None and fr["map"].shape == n.shape and fr["rect"] == (x0, y0, x1, y1):
            f = motion.flow(g, fr["gray"], fr.setdefault("levels", {}), levels)   # the previous map, moved onto this picture first:
            prev = motion.warp(fr["map"], f) if f is not None else None    # no ghost of where things were
        if prev is not None and prev.shape == n.shape:
            u = prev - n
            np.abs(u, out=u)
            if u.mean() < 0.2:
                # n = 0.5 * prev + 0.5 * n: reduce flicker; big changes (scene cut) pass straight through
                np.multiply(prev, 0.5, out=u)
                n *= 0.5
                n += u
        self.ai_rect = (x0 / Ws, y0 / Hs, x1 / Ws, y1 / Hs)
        t += 0.5
        self.guide = t.astype(np.uint8)
        self._fresh = {"map": n, "gray": g, "rect": (x0, y0, x1, y1), "shown": g, "levels": levels}
        self._sharp_done, self._fade = False, None
        self.ai_fresh = True
        self.ai = n

    def _infer_loop(self):
        """ai_pipeline: the graphics card part of each depth map on its
        own thread. A depth round took 320-410 ms of which the AI itself ~100 ms; the rest is the
        processor's (motion following, crop, normalising). Now the next picture's AI runs while
        the loop finishes the last map. Same maps, same pictures; one job at a time."""
        while not self.stop_flag:
            try:
                job = self._jobs.get(timeout=0.2)
            except queue.Empty:
                if not getattr(self.s, "ai_pipeline", False):
                    break
                continue
            try:
                res = ("ok", self._ai_input(*job))
            except Exception as e:
                res = ("err", str(e))
            self._results.put(res)
            self._busy = False
        self._infer_thread = None

    def _ai_collect(self):
        """ai_pipeline: publish the depth maps the AI thread has finished (normally at most one)."""
        while True:
            try:
                kind, r = self._results.get_nowait()
            except queue.Empty:
                return
            if kind == "err":
                self.error = r
                self.ai = None
            elif self.s.ai_scope != "off":       # switched off meanwhile: drop it
                try:
                    self._ai_output(r)
                except Exception as e:
                    self.error = str(e)
                    self.ai = None

    def _crop(self, frame, rect, w, h):
        """The picture in rect (half-size px) as (h, w, 3) float 0..1."""
        x0, y0, x1, y1 = rect
        fast = frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
        if fast:    # rows as plain bytes: picking bytes is much quicker than picking 3-byte pixels
            f2 = frame.reshape(frame.shape[0], frame.shape[1] * 3)
        if (x1 - x0) >= 2 * w:   # plenty of pixels: average 2x2 to avoid shimmer
            xi = np.linspace(x0, x1 - 2, w).astype(np.int32)
            yi = np.linspace(y0, y1 - 2, h).astype(np.int32)
            if fast:
                x3 = (xi.astype(np.intp)[:, None] * 3 + _RGB).ravel()
                s = np.add(f2[yi][:, x3], f2[yi + 1][:, x3 + 3], dtype=np.uint16)   # whole numbers: exact
                out = s.astype(np.float32)
                out *= (0.5 / 255.0)
                return out.reshape(h, w, 3)
            a = frame[yi][:, xi].astype(np.float32)
            b = frame[yi + 1][:, xi + 1].astype(np.float32)
            return (a + b) * (0.5 / 255.0)
        xi = np.linspace(x0, x1 - 1, w).astype(np.int32)
        yi = np.linspace(y0, y1 - 1, h).astype(np.int32)
        if fast:
            out = f2[yi][:, (xi.astype(np.intp)[:, None] * 3 + _RGB).ravel()].astype(np.float32)
            out *= (1.0 / 255.0)
            return out.reshape(h, w, 3)
        return frame[yi][:, xi].astype(np.float32) * (1.0 / 255.0)

    def _infer(self, got, rgb):
        sess, name, dt = got
        if dt is np.float32 and rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.float32:
            x = np.empty((1, 3) + rgb.shape[:2], np.float32)
            for c in range(3):
                np.subtract(rgb[..., c], MEAN[c], out=x[0, c])
                np.divide(x[0, c], STD[c], out=x[0, c])
        else:
            x = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(dt))
        with self._gpu:
            return self._run_model(sess, name, x)[0].astype(np.float32)

    AI_NAP = 0.85        # share of the quickest of the last runs that is slept through

    def _run_model(self, sess, name, x):
        """sess.run(None, {name: x})[0], bit for bit, without keeping a processor core busy.
        run() asks the graphics card "done yet?" without a pause until the depth map is there (~31 of
        the 36 ms of a run; DirectML has no switch for it). Here the job is handed over with its
        result left on the card (returns in ~0.3 ms), this thread sleeps through most of the time the
        last runs took, and only the rest is waited for in the plain way. The map arrives when it
        would with run(). Not on DirectML, or refused by the driver: plain run()."""
        times = self._ai_times.get(sess)
        if times is None:
            dml = hasattr(sess, "io_binding") and "DmlExecutionProvider" in sess.get_providers()
            times = self._ai_times[sess] = deque(maxlen=4) if dml else False
        if times is False:                         # not on the graphics card (or a stand-in in tests)
            return sess.run(None, {name: x})[0]
        t0 = time.perf_counter()
        try:
            io = sess.io_binding()
            io.bind_cpu_input(name, x)
            io.bind_output(sess.get_outputs()[0].name, "dml", 0)
            sess.run_with_iobinding(io)
        except Exception:                          # this driver can't: the plain way from now on
            self._ai_times[sess] = False
            return sess.run(None, {name: x})[0]
        nap = self.AI_NAP * min(times) - (time.perf_counter() - t0) if times else 0.0
        if nap > 0.001:
            time.sleep(nap)
        t1 = time.perf_counter()
        try:
            out = io.copy_outputs_to_cpu()[0]
        except Exception:
            self._ai_times[sess] = False
            return sess.run(None, {name: x})[0]
        t2 = time.perf_counter()
        # it was done before the sleep ended: how long it really took is unknown, sleep less next time
        times.append((t1 - t0) * self.AI_NAP if nap > 0.001 and t2 - t1 < 0.0008 else t2 - t0)
        return out

    def _follow(self, frame):
        """ai_follow_motion: between AI updates, move the last AI map with the picture."""
        fr = self._fresh
        if fr is None or fr["gray"] is None or self.ai is None:
            return
        x0, y0, x1, y1 = fr["rect"]
        if y1 > frame.shape[0] or x1 > frame.shape[1]:
            return
        h, w = fr["map"].shape
        rgb = self._crop(frame, fr["rect"], w, h)
        t = rgb * 255.0                                  # used twice (brightness, guide)
        g = motion.gray(t)
        if float(np.abs(g[::4, ::4] - fr["shown"][::4, ::4]).mean()) < 0.5:
            return                                       # hardly changed since what is shown
        f = motion.flow(g, fr["gray"], fr.setdefault("levels", {}))
        if f is None:
            return                                       # a cut: wait for the AI
        fr["shown"] = g
        t += 0.5
        self.guide = t.astype(np.uint8)
        self.ai_fresh = False
        self.moved += 1
        self._moved_at = time.perf_counter()
        self.ai = motion.warp(fr["map"], f)

    def _still_pass(self):
        """Nothing new on screen: the picture is still. ai_sharp_stills: after STILL_SHARP_S, make
        the double-size map, then fade it in. True if this pass did something."""
        if not (self.s.ai_sharp_stills and self._session is not None and self.ai is not None
                and self._fresh is not None and getattr(self, "_last_frame", None) is not None):
            return False
        now = time.perf_counter()
        try:
            if self._fade is not None:
                self._fade_step(now)
                time.sleep(0.02)
                return True
            if not self._sharp_done and now - max(self._ai_at, self._moved_at) >= STILL_SHARP_S:
                self._sharpen(self._last_frame, now)
                return True
        except Exception as e:
            self.error = str(e)
        return False

    def _sharpen(self, frame, now):
        """ai_sharp_stills: a picture unchanged for STILL_SHARP_S gets one depth map at double size,
        matched to the current map's near/far levels and faded in over FADE_S."""
        fr = self._fresh
        if fr is None or self._sharp_done:
            return
        self._sharp_done = True
        x0, y0, x1, y1 = fr["rect"]
        h, w = fr["map"].shape
        W2, H2 = w * 2 // 14 * 14, h * 2 // 14 * 14
        if (x1 - x0) < 1.5 * w or y1 > frame.shape[0] or x1 > frame.shape[1]:
            return                                       # no more pixels than the AI already saw
        got = self._session_for(W2, H2)
        if got is None:
            self._sharp_done = False                     # loading: try again on a later pass
            return
        rgb = self._crop(frame, fr["rect"], W2, H2)
        d = self._infer(got, rgb)
        shown = self.ai if self.ai is not None and self.ai.shape == (h, w) else fr["map"]
        with motion.all_threads():       # (the last bit of these sums depends on how they are shared out)
            base = motion._weights(H2, h, H2 / h) @ shown @ motion._weights(W2, w, W2 / w).T   # bilinear
            A = np.stack([d[::4, ::4].ravel(), np.ones(d[::4, ::4].size, np.float32)], 1)
            k = np.linalg.lstsq(A, base[::4, ::4].ravel(), rcond=None)[0]
        sharp = np.clip(d * k[0] + k[1], 0.0, 1.0).astype(np.float32)
        self._fade = (base.astype(np.float32), sharp, now, (rgb * 255.0 + 0.5).astype(np.uint8))
        self.sharpened += 1

    def _fade_step(self, now):
        base, sharp, t0, guide = self._fade
        k = min(1.0, (now - t0) / FADE_S)
        self.guide = guide
        self.ai_fresh = False
        if k >= 1.0:
            self.ai = sharp
        elif base.dtype == np.float32 and sharp.dtype == np.float32:
            m = sharp - base                 # base + (sharp - base) * k, without spare arrays
            m *= k
            m += base
            self.ai = m
        else:
            self.ai = (base + (sharp - base) * k).astype(np.float32)
        if k >= 1.0:
            self._fade = None

    # ------------------------------------------------------------ photo search
    def _look(self, frame, small, scope, soft_all, t0):
        """Search the picture for photos and videos: updates the mask (sent to the screen),
        self._media_px (where the AI works) and media_rects (media_guard). Was inline in run()."""
        self._looked = t0
        # photos and videos come and go slowly; searching ~3.5 times a second keeps AI depth fast
        self._last_scope = scope
        # outside the media scope the photo search only feeds media_guard and the soft_switch
        # fade: once a second is enough there (every look cost AI EVERYWHERE 1/3 of its
        # depth maps,  3.8 -> 2.4 a second)
        found = False
        mask_ema = self._mask_ema
        if self.s.exact_photos and (scope == "media" or (
                (soft_all or getattr(self.s, "media_guard", False)) and t0 - self.found_at >= 1.0)):
            self.finder.fast = self.s.fast_finder
            m = self.finder.find(frame, t0)
            found, self.found_at = True, t0
            pic = self.finder.picture             # media_guard (layout): picture blocks
            if pic is not None and (self.media_rects is None or not isinstance(self.media_rects, np.ndarray)
                                    or self.media_rects.shape != pic.shape
                                    or not np.array_equal(pic, self.media_rects)):
                self.media_rects = pic.copy()
        if soft_all and not found and mask_ema is not None and self._last_soft:
            media_px = np.ones((small.shape[0], small.shape[1]), bool)   # mask kept as it is
        elif (scope == "media" or soft_all) and self.s.exact_photos:
            if not found:                          # first look in this scope
                self.finder.fast = self.s.fast_finder
                m = self.finder.find(frame, t0)
                self.found_at = t0
            self._same += 1
            if mask_ema is None or mask_ema.shape != m.shape or not np.array_equal(m, _on(mask_ema)):
                self._same = 0
                self.mask_shape_px = small.shape[:2]
                mask_ema = self.mask = m.astype(np.uint8)       # unchanged: not sent again
                self.mask_changes = getattr(self, "mask_changes", 0) + 1
            media_px = _on(mask_ema[::2, ::2])
            if soft_all:
                media_px = np.ones_like(media_px)
        else:
            media_blocks, (Hp, Wp) = self._media_mask(small)
            if scope == "everything":
                media_blocks = np.ones_like(media_blocks)
            elif scope == "off":
                media_blocks = np.zeros_like(media_blocks)
            m = media_blocks.astype(np.float32)
            mask_ema = m if mask_ema is None or mask_ema.shape != m.shape else 0.5 * mask_ema + 0.5 * m
            self.mask_shape_px = (Hp, Wp)
            self.mask = mask_ema
            media_px = np.repeat(np.repeat(mask_ema > 0.5, BLOCK, 0), BLOCK, 1)[:small.shape[0], :small.shape[1]]
        # the mask now held is the exact photo/video one (uint8, half size)
        self._last_soft = (scope == "media" or soft_all) and self.s.exact_photos
        self._mask_ema = mask_ema
        self._media_px = media_px

    def _finder_loop(self):
        """finder_thread: the photo search on its own thread. It took
        100-150 ms of each pass of the AI loop on a YouTube page (whole pass up to 410 ms), so the
        AI made 2-4.6 depth maps a second instead of up to ai_max_rate. Same searches, same rate
        (LOOK_EVERY, twice that when nothing changed, at once on a scope change), on the newest
        picture, including the last one when the screen stops changing."""
        seen = None
        while not self.stop_flag and getattr(self.s, "finder_thread", False):
            frame = self._last_frame
            now = time.perf_counter()
            scope = self.s.ai_scope
            if scope == "media" and getattr(self.s, "ai_hold_all", False):
                scope = "everything"
            due = now - self._looked >= (LOOK_EVERY if self._same < 6 else 2 * LOOK_EVERY)
            if frame is None or (frame is seen and scope == self._last_scope) or not (due or scope != self._last_scope):
                time.sleep(0.01)
                continue
            seen = frame
            soft_all = scope == "everything" and getattr(self.s, "soft_switch", False) and self.s.exact_photos
            try:
                self._look(frame, np.ascontiguousarray(frame[::2, ::2]), scope, soft_all, now)
            except Exception as e:
                self.error = "finder: %s" % e
            self._finder_ms = (time.perf_counter() - now) * 1000
        self._finder = None

    # ------------------------------------------------------------ loop
    def run(self):
        motion.one_thread()
        t = time.perf_counter()
        try:
            self._load_model()
        except Exception as e:
            self.error = str(e)
        self.load_s = time.perf_counter() - t
        unseen = None                   # newest picture not yet searched for photos
        self._ai_at = 0.0
        n, t_rate = 0, time.perf_counter()
        self.stage_ms = {}
        while not self.stop_flag:
            frame = self.get_frame()   # half-size RGB desktop, or None if nothing new
            new = frame is not None
            if frame is None and self._still_pass():
                continue
            if frame is None and self._ai_owed and not self._loading and self._last_frame is not None:
                frame = self._last_frame    # an AI run skipped while a model size loaded: do it now
            elif frame is None:
                # the screen stopped changing: make sure its last picture was looked at too
                if unseen is None or time.perf_counter() - self._looked < LOOK_EVERY:
                    time.sleep(0.01)
                    continue
                frame = unseen
            t0 = time.perf_counter()
            n += 1
            if t0 - t_rate > 2.0:
                self.rate = n / (t0 - t_rate)
                n, t_rate = 0, t0
            self._last_frame = frame
            small = _quarter(frame)  # quarter scale RGB
            scope = self.s.ai_scope
            if scope == "media" and getattr(self.s, "ai_hold_all", False):
                scope = "everything"      # soft_switch: AI EVERYWHERE's clay is still fading out
            # soft_switch: in AI EVERYWHERE the mask sent to the screen is the photo/video mask and
            # the screen adds the rest at the fading weight ai_all (1 = everywhere, as before);
            # the AI itself still sees the whole screen and other users of media_px see "all"
            soft_all = scope == "everything" and getattr(self.s, "soft_switch", False) and self.s.exact_photos
            threaded = getattr(self.s, "finder_thread", False) and self._media_px is not None
            if threaded:
                # finder_thread: the photo search runs on its own thread (_finder_loop) at the same
                # rate as before; this loop takes its newest result and goes on to the AI at once
                if self._finder is None:
                    self._finder = threading.Thread(target=self._finder_loop, daemon=True, name="finder")
                    self._finder.start()
                unseen = None
                media_px = self._media_px
                t1 = time.perf_counter()
                self.stage_ms = {"mask": 0.0}
            else:
                unseen = frame
                if (t0 - self._looked >= (LOOK_EVERY if self._same < 6 else 2 * LOOK_EVERY)
                        or self._mask_ema is None or scope != self._last_scope):
                    unseen = None
                    self._look(frame, small, scope, soft_all, t0)
                media_px = self._media_px
                t1 = time.perf_counter()
            if self.s.anchors and self._tick % 4 == 2:   # anchors change slowly; every 4th pass is plenty
                self.anchor_cands = self._anchor_candidates(small, media_px)
            if self.s.stereo_dots and self._tick % 4 == 1:
                self.plain, self.plain_shape_px = self._plain_mask(small, media_px)
            elif not self.s.stereo_dots:
                self.plain = None
            self._tick += 1
            t2 = time.perf_counter()
            self.stage_ms = {"mask": round((t1 - t0) * 1000, 1) if not threaded else "own thread %.0f" % self._finder_ms,
                             "areas": getattr(self, "mask_changes", 0), "anchors": round((t2 - t1) * 1000, 1)}
            pipe = getattr(self.s, "ai_pipeline", False)
            if pipe:
                self._ai_collect()
            ai_due = t0 - self._ai_at >= 1.0 / max(0.5, self.s.ai_max_rate)
            if pipe and self._busy:
                ai_due = False      # the AI thread is still on the last picture (checked before
                #                     _media_changed, which would otherwise take this change as seen)
            sk = self.skips
            sk["passes"] += 1
            if ai_due and self.ai is not None and not self._media_changed(small, None if scope == "everything" else media_px):
                ai_due = False   # still photo / paused video: the last depth map is still right; the graphics card can sleep
                sk["unchanged"] += 1
            if ai_due and self._loading:
                sk["loading"] += 1
            if ai_due and self._session is None:
                sk["no model"] += 1
            if ai_due and media_px is not None and scope != "everything" and not media_px.any():
                sk["no media"] += 1
            self._ai_owed = bool(ai_due and self._loading)
            if self._session is not None and scope != "off" and ai_due and not self._loading:
                self._ai_at = t0
                self._still_since = None
                if pipe:
                    if self._infer_thread is None:
                        self._infer_thread = threading.Thread(target=self._infer_loop, daemon=True, name="ai")
                        self._infer_thread.start()
                    self._busy = True
                    self._jobs.put((frame, None if scope == "everything" else media_px))
                else:
                    try:
                        self._run_ai(frame, None if scope == "everything" else media_px)
                    except Exception as e:
                        self.error = str(e)
                        self.ai = None
            elif scope == "off":
                self.ai = None
            elif self._session is not None and self.ai is not None:
                try:
                    if self.still and self.s.ai_sharp_stills:
                        if self._still_since is None:
                            self._still_since = t0
                        if self._fade is not None:
                            self._fade_step(t0)
                        elif t0 - self._still_since >= STILL_SHARP_S and not self._loading:
                            self._sharpen(frame, t0)
                    elif new and self.s.ai_follow_motion:
                        self._still_since = None
                        self._follow(frame)
                except Exception as e:
                    self.error = str(e)
            self.stage_ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
            spent = time.perf_counter() - t0
            time.sleep(max(0.002, 0.033 - spent))   # ~30 updates/s at most
