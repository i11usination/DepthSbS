"""Settings: one JSON file next to the app. Every feature is on by default."""
import json
import math
import os
import sys
from dataclasses import dataclass, asdict, field

if getattr(sys, "frozen", False):          # packaged DepthSbS.exe: files live next to the exe
    ROOT = os.path.dirname(os.path.abspath(sys.executable))
else:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(ROOT, "settings.json")

AI_SCOPES = ("media", "everything", "off")
_DIAG = []


def screen_diagonal_in():
    """The main screen's diagonal in inches as Windows reports it (15.6 if it reports nothing)."""
    if not _DIAG:
        d = 15.6
        try:
            import ctypes
            user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
            dc = user32.GetDC(0)
            w, h = gdi32.GetDeviceCaps(dc, 4), gdi32.GetDeviceCaps(dc, 6)     # HORZSIZE, VERTSIZE (mm)
            user32.ReleaseDC(0, dc)
            if w > 100 and h > 50:
                d = math.hypot(w, h) / 25.4
        except Exception:
            pass
        _DIAG.append(d)
    return _DIAG[0]


@dataclass
class Settings:
    # viewing
    parallel: bool = True            # True = parallel (divergent) view, False = cross view
    depth_gain: float = 1.0          # master multiplier for all depth (hotkeys change it)
    keep_ratio: bool = True          # each half keeps 16:9 (black bars above/below), like DesktopSbS Ctrl+Alt+K
    # layout depth (windows, panels, buttons, text), in screen pixels per layer
    window_step_px: float = 1.0      # like DesktopSbS ParallaxEffect=1
    element_step_px: float = 0.5     # each nesting level inside the active window
    element_depth: bool = True
    max_element_levels: int = 6
    hover_lift_px: float = 0.75      # extra lift for the element under the cursor
    focus_lift_px: float = 0.5       # extra lift for the focused element (where you type)
    # AI depth for photos and video
    ai_scope: str = "media"          # media | everything | off
    # AI depth updates per second, at most. Uncapped (~13/s) the graphics card can heat a
    # laptop until Windows slows the processor down and everything turns choppy.
    ai_max_rate: float = 8.0
    ai_range_px: float = 6.0         # total front-to-back depth range inside media, screen px (locked: no key)
    ai_input: tuple = (448, 252)     # model input size (w, h); multiples of 14
    ai_device: int = -1              # DirectML adapter; -1 = pick the discrete GPU
    # Depth edges. clean_edges: front things stay whole where depth jumps, the gap
    # beside them is filled with background (False = the old, quicker drawing). ai_line_up: AI
    # depth steps land on the outlines in the picture. exact_photos: photo/video areas end on
    # the picture's own border and text is never taken for a photo (False = the old 32 px blocks).
    clean_edges: bool = True
    ai_line_up: bool = True
    exact_photos: bool = True
    # Speed + quality tweaks (on by default; --old turns them off for one run, Ctrl+Alt+Y then
    # flips them off/on live, for comparing).
    ai_follow_motion: bool = True   # between AI updates the depth map moves with the picture (less lag)
    ai_fit_shape: bool = True       # AI input keeps the picture's shape; small pictures get a smaller input
    fast_finder: bool = True        # photo/video finder: the same areas in about half the time
    ai_sharp_stills: bool = True    # a picture that stays still gets one depth map at double size
    capture_thread: bool = True       # screen capture on its own thread: drawing never waits for it
    fast_readback: bool = True        # the half-size copy is read back through processor-cached memory
    capture_skip_pointer: bool = True   # a desktop update where only the mouse moved is not copied again
    skip_same: bool = True            # a captured frame that equals the last one is dropped (needs capture_thread),
    #                                    and a frame that would look the same as the one on screen is not drawn
    ai_light_model: bool = False     # models/model_light.onnx (half-size numbers): 6x SLOWER on a mid-range laptop's
                                     # GPU (DirectML), so not made/used; may help other graphics chips
    sparse: bool = False             # depth only on edges; brain fills flat areas
    # stereo dots: faint random dots in plain areas (page backgrounds, empty panels). The dots
    # carry the surface's depth, and now and then a shape floats out of them that only
    # stereo can see (pure stereo, like a random-dot stereogram)
    # Keep element depth edges out of text: an edge that would split letters slides to the
    # nearest blank gap or drawn edge (up to 64 px). See layout.InkGuide.
    snap_edges: bool = True
    # Typing lens (Ctrl+Alt+L on/off, Ctrl+Alt+Z bigger/normal): while typing, the line around
    # the text cursor is shown at true width above it, readable like a normal screen.
    typing_lens: bool = True
    lens_width_px: int = 900         # screen pixels of the line shown
    lens_zoom: float = 1.0           # 1.0 = true size; Ctrl+Alt+Z toggles 1.5
    lens_hold_s: float = 1.5         # stays this long after the last key
    stereo_dots: bool = False
    dots_level: int = 1              # 1 (easiest) .. 5; Ctrl+Alt+F easier, Ctrl+Alt+G harder; see dots.LEVELS
    dots_cue: float = 0.45           # strength of the edge flash when a new shape starts (0 = off)
    # auto mode (Ctrl+Alt+T): rotates training blocks by itself; see auto.py
    auto_mode: bool = True
    auto_block_minutes: float = 20.0  # active minutes per block
    auto_cycle: str = "fixed"       # "screen": next block by what is on screen; "fixed": HEAVY, SPARSE,
                                     # AI EVERYWHERE, FINE always, Ctrl+Alt+D = dots now
    drift: bool = True              # page parts drift in depth while auto runs (drift.py)
    quick_shifts: bool = True       # quick shifts on top of every mode: two FINE-sized changes jumping from part
                                     # to part (near where you work and away); in FINE they replace the slow
                                     # drifts; off in the dots block (drift.HUNT_*)
    hunt_extra: str = "auto"         # picture / word shifts: "pictures", "words", "auto" (pictures when a photo or
                                     # video is on screen, else words) or "" = off (hunt_extra.py)
    shift_spread: int = 6            # with quick_shifts: this many word shifts at once anywhere in view
                                     # (not near the mouse), up to 8; 0 = off (hunt_extra.SpreadWordDrift)
    word_clear: bool = False         # word shifts at the clear size (60-120 arcsec), not FINE 8-40
    quick_shift_scale: float = 1.0   # quick shifts (near / away): sizes times this (0.05-4; 1 = normal)
    word_shift_scale: float = 1.0    # word shifts (and spread words): sizes times this (0.05-4; 1 = normal)
    picture_bigger: bool = True      # photo/video shifts 25-80 arcsec instead of FINE 8-40
    page_read: bool = True           # windows with nothing inside a big area (PDF readers...): read
                                     # paragraphs, headings, boxes, pictures from the screen (page_read.py)
    page_lift: bool = True           # page_read pages sit where a web page sits (top level), parts above
    # tilt mode only (tilt.py): each auto block is half parallel, half cross view;
    # the halves are moved up/down against each other like a tilted head, at 90% of the measured max
    auto_views: bool = False
    tilt_train: bool = False
    view_eyes: bool = False          # with auto_views: a drawing of eyes at each view change (off by default)
    view_eyes_s: float = 5.0         # ... shown this long, turned in = cross, out = parallel
    view_messages: bool = True       # with auto_views: "CROSS in 5 s" / "PARALLEL VIEW" messages (the eye drawing stays off)
    no_input_log: bool = False       # note in no_input_log.txt when hours were counted with no input for 3 h
    drift_sides: bool = True        # with drift: a second drift, as constant as the middle one, on parts
                                     # away from where you work (drift.py, layout.SideScanner)
    deep_local: bool = True         # deep element scan around the mouse: real page layers in Chrome/Electron
                                     # (layout.LocalScanner)
    layer_fade_s: float = 0.5        # what follows the mouse (deep layers, lifts) eases over this long;
                                     # 0 = instant
    ai_ease_s: float = 0.0           # new AI depth (a new map, a photo found, the AI area moved) eases in over
                                     # about this long instead of landing in one frame; not where the
                                     # picture is moving (video, scrolling). 0 = at once
    ai_fit: bool = False             # needs ai_ease_s > 0: AI depth only where the picture still matches the
                                     # picture its map was made from; scrolling: none there until a fitting
                                     # map comes, video: softened there
    ai_pipeline: bool = True        # the AI runs on the next picture while the processor finishes
                                     # the last map: ~40% more depth maps/s (analysis._infer_loop)
    finder_thread: bool = False     # photo/video search on its own thread, off the AI's path: more
                                     # depth maps a second on video (analysis._finder_loop)
    scroll_follow: bool = True     # layers move with the page while it scrolls (layout._track_scroll)
    soft_switch: bool = True        # AI EVERYWHERE's clay and SPARSE's outlines fade over 6 s, the
                                     # stereo dot texture over 1.5 s, instead of switching at once
    media_guard: bool = True       # no layer/lift/drift box may cover only PART of a photo/video
                                     # (layout._media_ok)
    even_text: bool = True         # text never flashes crisper when its depth changes (2 samples per
                                     # pixel; renderer src_out)
    # cursor
    cursor_on_surface: bool = True   # cursor takes the depth of what it is over
    cursor_lift_px: float = 0.6
    # anchors (faint marks next to figures in plain areas)
    anchors: bool = True
    anchor_count: int = 6
    anchor_offset_px: float = 1.5
    anchor_opacity: float = 0.35
    shared_beat: bool = True         # anchor marks and all shifts take their steps at the same 30 moments a
                                     # second, so one redraw serves them all (drift.beat)
    # HUD
    hud: bool = True
    hud_seconds: float = 3.0
    # physical setup, for arcminute readouts in the HUD
    screen_diagonal_in: float = 0.0  # 0 = as Windows reports the screen (15.6 if it reports nothing)
    viewing_distance_cm: float = 60.0
    # performance
    capture_fps: int = 60            # CPU capture path only (the GPU path takes every frame)
    # 255 = opaque overlay: Windows skips drawing what is under it (compositor GPU load
    # 52% -> 30%). Browsers ignore click-through windows when deciding to pause hidden
    # video; if a video ever freezes under the overlay, set 254.
    overlay_alpha: int = 255
    # Background test runs only (--set overlay_alpha=1 --set hide_pointer=false): the whole app runs
    # for real, but the overlay is see-through and the normal mouse pointer stays, so nothing on
    # screen changes for the person using the PC.
    hide_pointer: bool = True
    # Drawing rate cap. On a fast screen the 3D view is drawn on every 2nd (or 3rd) refresh, so
    # frames stay evenly spaced: 144 Hz -> 72 fps. Halves the drawing work and heat.
    # 0 = every refresh; on a screen over 75 Hz the app then falls back to every 2nd refresh by
    # itself if the drawing cannot keep up (App.check_rate).
    max_fps: int = 0
    # When AI depth can't keep up with video (busy or hot laptop) it is faded back to as low as 35%
    # so stale depth doesn't wobble. False = never faded: full depth on video always.
    ai_fade_video: bool = True
    # Extra AI picture sizes kept loaded on the graphics card. Each new size costs a 2-5 s load
    # that pauses the AI and made the drawing stutter. When the graphics card runs out of memory
    # the AI keeps fewer sizes by itself (analysis._loader).
    ai_keep_sizes: int = 8

    # training plan (auto mode): the blocks in the order they run; minutes and depth per block
    # (empty = auto_block_minutes and the depth in auto.BLOCKS)
    plan_order: list = field(default_factory=lambda: ["heavy", "sparse", "ai_all", "fine"])
    plan_minutes: dict = field(default_factory=dict)
    block_depth: dict = field(default_factory=dict)
    depth_rise_pct: float = 0.0      # every block's depth grows this many % per 10 training hours (max +100%)
    view_switch_minutes: float = 0.0  # with auto_views: parallel/cross switch after this many minutes (0 = half a block)
    keys: dict = field(default_factory=dict)   # command -> shortcut text, e.g. {"quit": "Ctrl+Alt+Q"}
    start_3d_on_open: bool = True     # the DepthSbS window starts 3D at once (not on the very first run)
    first_run: bool = True            # 3D does not start on open the first time

    def save(self, overrides=None):
        """overrides: values written instead of the current ones (auto mode saves your own
        settings, not the ones it is running)."""
        d = asdict(self)
        d.update(overrides or {})
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def load(cls):
        s = cls()
        if os.path.exists(SETTINGS_PATH):
            try:
                with open(SETTINGS_PATH, encoding="utf-8") as f:
                    data = json.load(f)
                for k, v in data.items():
                    if hasattr(s, k):
                        setattr(s, k, tuple(v) if isinstance(getattr(s, k), tuple) else v)
            except (OSError, ValueError):
                pass
        if s.ai_scope not in AI_SCOPES:
            s.ai_scope = "media"
        return s

    def px_to_arcmin(self, px, screen_w, screen_h):
        diag_mm = (self.screen_diagonal_in or screen_diagonal_in()) * 25.4
        pitch_mm = diag_mm / math.hypot(screen_w, screen_h)
        return math.degrees(math.atan2(px * pitch_mm, self.viewing_distance_cm * 10.0)) * 60.0
