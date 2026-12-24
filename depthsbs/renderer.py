"""GPU side: builds the left and right eye images from the captured desktop and the
depth maps. Each output pixel looks up the source pixel it came from (inverse warp,
3 refinement steps), so depth is continuous and sub-pixel, not whole-pixel steps."""
import ctypes

import math

import time

import struct

import _moderngl
import moderngl
import numpy as np

# Uniform values go to the graphics chip only when their bytes change: the drawing
# code sets ~30 of them every pass, nearly all to the value they already have, and each set cost
# ~17 millionths of a second in the library's layers. `extra` holds the bytes last sent.
_pack = struct.pack


class _KeptUniform(_moderngl.Uniform):
    def write(self, data):
        if data != self.extra:
            self.extra = data
            self.ctx._write_uniform(self.program_obj, self.location, self.gl_type, self.array_length,
                                    self.element_size, data)


class _KeptProgram(moderngl.Program):
    def __setitem__(self, key, value):
        u = self._members[key]
        if u.__class__ is _KeptUniform and u.array_length == 1:
            data = _pack(u.fmt, *value) if u.dimension > 1 else _pack(u.fmt, value)
            if data != u.extra:
                u.extra = data
                u.ctx._write_uniform(u.program_obj, u.location, u.gl_type, u.array_length, u.element_size, data)
        else:
            u.value = value

    def __contains__(self, key):
        return key in self._members


def keep_uniforms(prog):
    for u in prog._members.values():
        if type(u) is _moderngl.Uniform:
            u.__class__ = _KeptUniform
    prog.__class__ = _KeptProgram

GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117
GL_SYNC_FLUSH_COMMANDS_BIT = 0x1
GL_TIMEOUT_EXPIRED = 0x911B
GL_COPY_WRITE_BUFFER = 0x8F37
GL_STREAM_READ = 0x88E1
GL_MAP_READ_BIT, GL_MAP_PERSISTENT_BIT, GL_MAP_COHERENT_BIT, GL_CLIENT_STORAGE_BIT = 0x1, 0x40, 0x80, 0x200


def _mapped_read_buffers(ctx, n, count):
    """Read-back buffers mapped once for good (OpenGL 4.4 buffer storage), so their memory can be
    copied out by another thread, without the OpenGL context. Every buffer type reads at the same
    ~4.5 ms per 1.5 MB on an integrated graphics chip, so the gain is only that the copy
    no longer holds up drawing. [(moderngl buffer, numpy view of its memory)], or None."""
    try:
        import glfw
        st = glfw.get_proc_address("glBufferStorage")
        mp = glfw.get_proc_address("glMapBufferRange")
        bind = glfw.get_proc_address("glBindBuffer")
        if not (st and mp and bind):
            return None
        st = ctypes.WINFUNCTYPE(None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint)(st)
        mp = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_uint)(mp)
        bind = ctypes.WINFUNCTYPE(None, ctypes.c_uint, ctypes.c_uint)(bind)
        flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT
        out = []
        for _ in range(count):
            b = ctx.buffer(reserve=16)
            bind(GL_COPY_WRITE_BUFFER, b.glo)
            st(GL_COPY_WRITE_BUFFER, n, None, flags | GL_CLIENT_STORAGE_BIT)
            p = mp(GL_COPY_WRITE_BUFFER, 0, n, flags)
            bind(GL_COPY_WRITE_BUFFER, 0)
            if not p or ctx.error != "GL_NO_ERROR":
                return None
            out.append((b, np.ctypeslib.as_array((ctypes.c_ubyte * n).from_address(p))))
        return out
    except Exception:
        return None


def _gl_sync_funcs():
    """GL fence and buffer-hint functions (OpenGL 3.2+) that moderngl doesn't expose; None if unavailable."""
    try:
        import glfw
        out = {}
        for name, res, args in (("glFenceSync", ctypes.c_void_p, (ctypes.c_uint, ctypes.c_uint)),
                                ("glClientWaitSync", ctypes.c_uint, (ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64)),
                                ("glDeleteSync", None, (ctypes.c_void_p,)),
                                ("glBindBuffer", None, (ctypes.c_uint, ctypes.c_uint)),
                                ("glBufferData", None, (ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint))):
            p = glfw.get_proc_address(name)
            if not p:
                return None
            out[name] = ctypes.WINFUNCTYPE(res, *args)(p)
        return out
    except Exception:
        return None


def _chip_copy_func():
    try:
        f = ctypes.WinDLL("mfplat").MFCopyImage
        f.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_long, ctypes.c_uint, ctypes.c_uint]
        f.restype = ctypes.c_long
        return f
    except Exception:
        return None


_CHIP_COPY = _chip_copy_func()


def chip_copy(out, view):
    """out[:] = view, for a view of the graphics chip's memory (both flat uint8, same length). The
    processor often reads such memory uncached: numpy takes 2.0-2.6 ms for the half-size copy, Windows'
    own copy for it (streaming reads) 0.2 ms. Same bytes. Not there or refused: numpy does it."""
    row = 2880                              # any width does; whole rows, then the rest
    n = out.size // row
    if (_CHIP_COPY is None or n == 0 or out.dtype != np.uint8 or view.dtype != np.uint8 or out.size != view.size
            or not out.flags.c_contiguous or not view.flags.c_contiguous
            or _CHIP_COPY(out.ctypes.data, row, view.ctypes.data, row, row, n) != 0):
        np.copyto(out, view)
        return
    if n * row < out.size:
        out[n * row:] = view[n * row:]


VS = """
#version 330
in vec2 pos;
out vec2 uv;
void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }
"""

# Disparity convention: positive D = nearer than the screen plane. D is in screen
# (output) pixels between the two eyes. Each half is the desktop squeezed 2x
# horizontally, so an eye shift of D/2 output px is D/screen.x in source uv.
WARP_FS = """
#version 330
uniform sampler2D screen_tex;   // desktop, row 0 = top
uniform float bgr_src;          // 1 = texture holds BGRA bytes (CPU upload), 0 = true RGBA (GPU capture)
uniform sampler2D layout_tex;   // half-res disparity (px) of windows/elements
uniform sampler2D ai_tex;       // 0 far .. 1 near
uniform sampler2D mask_tex;     // 0 interface .. 1 media
uniform vec2 screen;            // source size in px
uniform float view_sign;        // +1 parallel, -1 cross
uniform float gain;
uniform float ai_range;
uniform vec4 ai_rect;           // x0 y0 x1 y1 normalized, image space
uniform float ai_on;
uniform float ai_all;           // soft_switch: AI depth's weight outside photos/videos (0..1)
uniform vec2 mask_scale;
uniform float sparse;
uniform vec2 box;               // y0, height of the picture inside each half (normalized, y down)
// stereo dots: faint random dots in plain areas. They are looked up at the warped source
// position, so they carry the surface's depth like everything else. A hidden shape adds
// extra depth only inside plain areas: plain areas have nothing to shift except the dots,
// so the shape exists only in the difference between the eyes (pure stereo).
uniform sampler2D plain_tex;    // 1 = plain area (block grid)
uniform sampler2D dot_tex;      // tiling random-dot pattern, 1024 px
uniform vec2 plain_scale;
uniform float dots_on;
uniform float dots_opacity;
uniform vec4 shape;             // centre x, y (source px), radius px, extra disparity px (0 = none)
uniform float shape_kind;       // 0 square, 1 circle, 2 ring, 3 diamond
// drifting page part (drift.py): extra disparity px inside a rect (source px), not scaled by gain.
// drift_text 1 = only outside plain areas (during dots: the plain areas carry the dots)
uniform vec4 drift_rect;
uniform float drift_px;
uniform float drift_text;
uniform vec4 drift_rect2;       // drift_sides: the second drift, away from where you work (same rules)
uniform float drift_px2;
uniform vec4 drift_rect3;       // hunt_extra (hunt_extra.py): a word, or a photo/video
uniform float drift_px3;
uniform vec2 drift_band3;       // lo < hi: only where the AI depth is in this band (pictures)
uniform vec4 drift_rect4;       // quick shifts (quick_shifts): near where you work
uniform float drift_px4;
uniform vec4 drift_rect5;       // quick shifts: away from where you work
uniform float drift_px5;
uniform float spread_on;
uniform vec4 spread_rect[8];    // shift_spread: words anywhere in view (hunt_extra.SpreadWordDrift)
uniform float spread_px[8];
uniform vec2 spread_band[8];   // lo < hi: only where the AI depth is in this band (photos/videos)
in vec2 uv;
out vec4 color;

float plain_at(vec2 p) { return smoothstep(0.4, 0.8, texture(plain_tex, p * plain_scale).r); }

float shape_mask(vec2 p) {
    vec2 q = p * screen - shape.xy;
    float r = shape.z;
    if (shape_kind < 0.5) return step(max(abs(q.x), abs(q.y)), r);
    if (shape_kind < 1.5) return step(length(q), r);
    if (shape_kind < 2.5) { float l = length(q); return step(l, r) * step(0.55 * r, l); }
    return step(abs(q.x) + abs(q.y), r);
}

vec3 src(vec2 p) { vec3 c = texture(screen_tex, p).rgb; return bgr_src > 0.5 ? c.bgr : c; }
// even_text: each output px covers 2 desktop px across; one tap made text crisp at some depth
// shifts and soft at others (crispness 32.5 -> 42.7 -> 32.8 per px of disparity, measured),
// so text flashed crisp whenever a layer changed depth. Two taps 1 desktop px apart
// keep it near its resting look at every shift.
uniform float even_text;
vec3 src_out(vec2 p) {
    if (even_text < 0.5) return src(p);
    vec2 o = vec2(0.5 / screen.x, 0.0);
    // 2 taps: resting text exactly as before (32.5), never crisper, 27-30 between. (4 taps
    // swung less, 13%, but made resting text 14% softer all the time: not taken.)
    return 0.5 * (src(p - o) + src(p + o));
}
float lum(vec2 p) { return dot(src(p), vec3(0.299, 0.587, 0.114)); }

float edge_strength(vec2 p) {
    vec2 d = 1.5 / screen;
    float g = 0.0;
    for (int i = -1; i <= 1; i++) {
        vec2 q = p + vec2(float(i) * 2.0, 0.0) / screen;
        g += abs(lum(q + vec2(d.x, 0.0)) - lum(q - vec2(d.x, 0.0)))
           + abs(lum(q + vec2(0.0, d.y)) - lum(q - vec2(0.0, d.y)));
    }
    return smoothstep(0.03, 0.18, g / 3.0);
}

float disparity(vec2 p, float edge) {
    float d = texture(layout_tex, p).r;
    if (ai_on > 0.5) {
        vec2 a = (p - ai_rect.xy) / (ai_rect.zw - ai_rect.xy);
        if (all(greaterThanEqual(a, vec2(0.0))) && all(lessThanEqual(a, vec2(1.0)))) {
            float m = max(smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r), ai_all);
            d += m * edge * ai_range * (texture(ai_tex, a).r - 0.5);
        }
    }
    d *= gain;
    if (dots_on > 0.5 && shape.w != 0.0) d += plain_at(p) * shape_mask(p) * shape.w;   // not scaled by gain
    if (drift_px != 0.0) {
        vec2 q = p * screen;
        if (q.x >= drift_rect.x && q.x < drift_rect.z && q.y >= drift_rect.y && q.y < drift_rect.w)
            d += drift_px * (drift_text > 0.5 ? 1.0 - plain_at(p) : 1.0);
    }
    if (drift_px2 != 0.0) {
        vec2 q = p * screen;
        if (q.x >= drift_rect2.x && q.x < drift_rect2.z && q.y >= drift_rect2.y && q.y < drift_rect2.w)
            d += drift_px2 * (drift_text > 0.5 ? 1.0 - plain_at(p) : 1.0);
    }
    if (drift_px3 != 0.0) {
        vec2 q = p * screen;
        if (q.x >= drift_rect3.x && q.x < drift_rect3.z && q.y >= drift_rect3.y && q.y < drift_rect3.w) {
            float w = 1.0;
            if (drift_band3.y > drift_band3.x) {
                float hv = texture(ai_tex, clamp((p - ai_rect.xy) / (ai_rect.zw - ai_rect.xy), 0.0, 1.0)).r;
                w = ai_on > 0.5 ? smoothstep(drift_band3.x - 0.03, drift_band3.x, hv)
                    * (1.0 - smoothstep(drift_band3.y, drift_band3.y + 0.03, hv))
                    * smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r) : 0.0;
            }
            d += drift_px3 * w;
        }
    }
    if (drift_px4 != 0.0) {
        vec2 q = p * screen;
        if (q.x >= drift_rect4.x && q.x < drift_rect4.z && q.y >= drift_rect4.y && q.y < drift_rect4.w)
            d += drift_px4;
    }
    if (drift_px5 != 0.0) {
        vec2 q = p * screen;
        if (q.x >= drift_rect5.x && q.x < drift_rect5.z && q.y >= drift_rect5.y && q.y < drift_rect5.w)
            d += drift_px5;
    }
    if (spread_on > 0.5) {
        vec2 q = p * screen;
        for (int i = 0; i < 8; i++) {
            vec4 r = spread_rect[i];
            if (spread_px[i] != 0.0 && q.x >= r.x && q.x < r.z && q.y >= r.y && q.y < r.w) {
                float w = 1.0;
                vec2 bd = spread_band[i];
                if (bd.y > bd.x) {
                    float hv = texture(ai_tex, clamp((p - ai_rect.xy) / (ai_rect.zw - ai_rect.xy), 0.0, 1.0)).r;
                    w = ai_on > 0.5 ? smoothstep(bd.x - 0.03, bd.x, hv) * (1.0 - smoothstep(bd.y, bd.y + 0.03, hv))
                        * smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r) : 0.0;
                }
                d += spread_px[i] * w;
            }
        }
    }
    return d;
}

void main() {
    bool left = uv.x < 0.5;
    float e = left ? view_sign : -view_sign;
    float ox = left ? uv.x * 2.0 : uv.x * 2.0 - 1.0;
    float oy = (1.0 - uv.y - box.x) / box.y;
    if (oy < 0.0 || oy > 1.0) { color = vec4(0.0, 0.0, 0.0, 1.0); return; }
    // sparse mode: edge strength measured once per pixel (shifts are a few px, edges are wider)
    // sparse is 0..1 (soft_switch fades it; 1 = outlines only, as before)
    float edge = (sparse > 0.0 && ai_on > 0.5) ? mix(1.0, edge_strength(vec2(ox, oy)), sparse) : 1.0;
    float sx = ox;
    for (int i = 0; i < 3; i++) {
        sx = ox - e * disparity(vec2(sx, oy), edge) / screen.x;
    }
    vec2 p = vec2(clamp(sx, 0.0, 1.0), oy);
    vec3 c = src_out(p);
    if (dots_on > 0.5) {
        float pl = plain_at(p);
        if (pl > 0.0) {
            float dt = texture(dot_tex, p * screen / 1024.0).r;
            vec3 ink = dot(c, vec3(0.299, 0.587, 0.114)) > 0.5 ? vec3(0.0) : vec3(1.0);
            c = mix(c, ink, pl * dots_opacity * dt);
        }
    }
    color = vec4(c, 1.0);
}
"""

# ---------------------------------------------------------------- clean edges
# The shader above finds each pixel's source by a quick repeated guess. Where depth jumps, two
# parts of the desktop land on the same spot (or none does), and the guess picks either: edges
# get repeated, cut or left at the wrong depth, over a strip as wide as the jump.
# Clean edges does it in two passes:
#  1. DEPTH: all depth (layout, AI, hidden shape) is put into one half-size map, and RANGE keeps
#     the smallest and largest depth around each tile. Both are redone only when depth changes.
#  2. CLEAN: walks from the nearest depth to the farthest and stops at the first surface it
#     meets, so the front thing always stays whole. Where nothing was visible in the source (the
#     gap beside a near thing) the background next to it is mirrored in. Tiles without a depth
#     step skip the walk.
_HEAD, _MAIN = WARP_FS.split("void main() {", 1)
_HEAD = _HEAD.replace("uniform vec2 box;", "uniform vec2 box_unused;")
# The AI's depth map is much coarser than the screen, and soft: around a person the step is ~10
# screen px wide and not exactly on the outline. Where it has a step, each point takes the depth
# of the nearby map points that had its own colour (guide_tex: the small picture the AI saw), so
# the step lands on the outline in the picture now on screen. Gentle slopes are left as they are.
AI_FS = _HEAD.replace("float disparity(", """
uniform sampler2D guide_tex;    // RGB, same size as ai_tex: the picture that depth map was made from
uniform float guide_on;
const float ALIKE = 140.0;      // how fast a colour difference stops counting as the same thing

float ai_at(vec2 a, vec2 p) {
    vec2 size = vec2(textureSize(ai_tex, 0)), t = 1.0 / size;
    float v = textureLod(ai_tex, a, 0.0).r;
    if (guide_on < 0.5) return v;
    float lo = v, hi = v;
    for (int i = 0; i < 8; i++) {
        float k = float(i) * 0.7853982;
        float s = textureLod(ai_tex, a + vec2(cos(k), sin(k)) * 2.5 * t, 0.0).r;
        lo = min(lo, s);
        hi = max(hi, s);
    }
    float steep = smoothstep(0.6, 1.2, (hi - lo) * ai_range * gain);      // px of depth within ~5 map px
    if (steep <= 0.0) return v;
    vec3 c = src(p);
    vec2 base = floor(a * size) + 0.5;
    float sum = 0.0, n = 0.0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++) {
            vec2 k = vec2(x, y) * 1.4, q = (base + k) * t;
            vec3 d = textureLod(guide_tex, q, 0.0).rgb - c;
            vec2 r = base + k - a * size;
            float w = exp(-ALIKE * dot(d, d) - 0.06 * dot(r, r));
            sum += w * textureLod(ai_tex, q, 0.0).r;
            n += w;
        }
    float u = clamp((sum / max(n, 1e-6) - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
    float sharp = mix(lo, hi, smoothstep(0.2, 0.8, u));
    return mix(v, sharp, steep * smoothstep(0.01, 0.15, n));               // no similar colour near: leave it
}

float disparity(""") + """void main() {
    vec2 a = (uv - ai_rect.xy) / (ai_rect.zw - ai_rect.xy);
    color = vec4(ai_at(a, uv), 0.0, 0.0, 1.0);
}
"""
# Front things are grown by a few px: the soft rim of hair or a sleeve then moves with the person,
# and the gap beside them is filled from clean background instead of from that rim.
DEPTH_FS = _HEAD.replace("float disparity(", """
uniform sampler2D ai_half;      // lined-up AI depth, half size
uniform vec2 grow;              // radius in source uv

float ai_grown(vec2 p) {
    float v = textureLod(ai_half, p, 0.0).r, hi = v, avg = v;
    if (grow.x <= 0.0) return v;
    for (int i = 0; i < 12; i++) {
        float k = float(i) * 0.5235988;
        float s = textureLod(ai_half, p + vec2(cos(k), sin(k)) * grow * (i % 2 == 0 ? 1.0 : 0.55), 0.0).r;
        hi = max(hi, s);
        avg += s;
    }
    avg /= 13.0;
    // a step: near side if a good part of the circle is near (a lone speck is not); no step: as it is
    float u = clamp((avg - v) / max(hi - v, 1e-5), 0.0, 1.0);
    return mix(v, hi, smoothstep(0.08, 0.25, u) * smoothstep(0.5, 1.5, (hi - v) * ai_range * gain));
}

float disparity(""").replace("(texture(ai_tex, a).r - 0.5)", "(ai_grown(p) - 0.5)").replace(
    "texture(ai_tex, clamp((p - ai_rect.xy) / (ai_rect.zw - ai_rect.xy), 0.0, 1.0)).r", "textureLod(ai_half, p, 0.0).r") + """void main() {
    color = vec4(disparity(uv, 1.0), 0.0, 0.0, 1.0);      // row 0 = top, like every uploaded map
}
"""

# ai_ease_s ("shifts" when a picture opens: the depth jumped for a split
# second and then holds). A new AI depth map, a new photo mask or a moved AI area no longer land
# in one frame: what is shown eases toward them on the graphics chip (two smoothing steps in a
# row, like the layer fade: starts and ends softly). Where the picture itself changed in the
# last HOLD seconds (video, scrolling, a picture that just opened) it lands at once as before, so
# depth never trails a moving picture; the app also lands everything while the picture under the
# AI keeps changing (video, Renderer.ai_land_all). After the last change the depth map is made by
# the unchanged program again (DEPTH_FS), so depth at rest is exactly what it was before.
AI_EASE_FS = """
#version 330
uniform sampler2D state_a;      // v1 v2 m1 m2: AI depth (v) and its weight (m), two steps each; v2, m2 shown
uniform sampler2D state_b;      // brightness at the last pass, time its last change was seen (raw: + c1, cm1)
uniform sampler2D ai_half;      // the lined-up AI depth: inside vbox the target is ai_grown of it
uniform vec2 grow;
uniform float ai_range;
uniform float gain;
uniform sampler2D mask_tex;
uniform sampler2D screen_tex;
uniform vec4 ai_rect;
uniform vec4 vbox;              // where ai_half holds the current map (x0 y0 x1 y1, normalized)
uniform vec2 mask_scale;
uniform float ai_all;
uniform float k;                // step toward the target this pass (1 = land)
uniform float now;
uniform float hold;
uniform float land_all;
uniform float raw;              // 1: SPARSE (WARP_FS): state_a = (map here, c2, weight here, cm2): what is
                                // shown is the real map and weight plus corrections c2, cm2 that ease to 0
uniform sampler2D ai_tex;
uniform sampler2D guide_tex;    // ai_fit: the picture the AI map was made from (same size as ai_tex)
uniform float guide_on;
uniform float fit_on;           // ai_fit: AI depth only where the picture still matches guide_tex
uniform float bgr_src;
uniform float trust;            // a point unchanged this long (s) counts as matching again
layout(location = 0) out vec4 out_a;
layout(location = 1) out vec4 out_b;
layout(location = 2) out vec4 out_c;  // weight factor, soft share, soft AI value (SPARSE), 0
const float CHANGE = 1.5 / 255.0;
const float SOFT = 10.0;        // video: where the picture moved, AI depth is averaged over this many half px
GROWN
float q8(float x) { return floor(x * 255.0 + 0.5); }
// one px of the half-size copy the analysis gets (DOWN_FS: 2x2 average, 8 bit), as 0..255
vec3 half_px(vec2 hp, vec2 hs) {
    vec3 c = textureLod(screen_tex, (hp + 0.5) / hs, 0.0).rgb;
    c = bgr_src > 0.5 ? c.bgr : c;
    return vec3(q8(c.r), q8(c.g), q8(c.b));
}
// 0 = the picture here is what the AI map was made from; 1 = clearly not. The guide point is made
// exactly as analysis._crop makes it (same px, same averaging, same rounding), so at rest it is 0.
float mismatch(vec2 ip, vec2 hs) {
    vec2 gs = vec2(textureSize(guide_tex, 0));
    vec4 r = floor(ai_rect * hs.xyxy + 0.5);           // the AI area in half-size px, as the analysis cut it
    bool two = (r.z - r.x) >= 2.0 * gs.x;              // _crop: two px averaged (plenty of px) or one
    vec2 span = (r.zw - (two ? 2.0 : 1.0) - r.xy) / max(gs - 1.0, vec2(1.0));
    vec2 j = clamp(floor((ip - r.xy) / max(span, vec2(1e-6)) + 0.5), vec2(0.0), gs - 1.0);
    vec2 xi = floor(r.xy + j * span + 1e-3);
    vec3 c = half_px(xi, hs);
    if (two) c = floor((c + half_px(xi + 1.0, hs)) * 0.5 + 0.5);
    vec3 d = abs(c - floor(texelFetch(guide_tex, ivec2(j), 0).rgb * 255.0 + 0.5));
    return smoothstep(4.0, 12.0, max(d.r, max(d.g, d.b)));
}
float soft_half(vec2 p, vec2 hs) {      // the lined-up AI depth averaged around p (no sharp steps)
    float v = textureLod(ai_half, p, 0.0).r;
    for (int i = 0; i < 12; i++) {
        float k = float(i) * 0.5235988;
        vec2 q = p + vec2(cos(k), sin(k)) * (i % 2 == 0 ? SOFT : SOFT * 0.5) / hs;
        v += textureLod(ai_half, clamp(q, vbox.xy, vbox.zw), 0.0).r;
    }
    return v / 13.0;
}
float soft_raw(vec2 a, vec2 hs) {       // the same from the AI map itself (SPARSE)
    vec2 rad = SOFT / hs / max(ai_rect.zw - ai_rect.xy, vec2(1e-6));
    float v = texture(ai_tex, a).r;
    for (int i = 0; i < 12; i++) {
        float k = float(i) * 0.5235988;
        v += texture(ai_tex, clamp(a + vec2(cos(k), sin(k)) * rad * (i % 2 == 0 ? 1.0 : 0.5), 0.0, 1.0)).r;
    }
    return v / 13.0;
}
void main() {
    ivec2 ip = ivec2(gl_FragCoord.xy);
    vec2 p = (vec2(ip) + 0.5) / vec2(textureSize(state_a, 0));
    vec4 s = texelFetch(state_a, ip, 0);
    vec4 b = texelFetch(state_b, ip, 0);
    vec3 c = textureLod(screen_tex, p, 0.0).rgb;
    float l = (c.r + c.g + c.b) / 3.0;
    float seen = abs(l - b.r) > CHANGE ? now : b.g;
    // the same weight DEPTH_FS gives AI depth here (0 outside the AI's area)
    vec2 a = (p - ai_rect.xy) / (ai_rect.zw - ai_rect.xy);
    bool inside = all(greaterThanEqual(a, vec2(0.0))) && all(lessThanEqual(a, vec2(1.0)));
    float mt = inside ? max(smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r), ai_all) : 0.0;
    bool inbox = all(greaterThanEqual(p, vbox.xy)) && all(lessThanEqual(p, vbox.zw));
    bool land = land_all > 0.5 || now - seen < hold;
    // ai_fit: where the picture no longer matches the AI map's own picture, its depth would push the
    // wrong things sideways: scrolling: none there (lands at once where it moves, glides back when a
    // fitting map comes); video: softened there instead
    vec2 hs = vec2(textureSize(state_a, 0));
    float mis = (fit_on > 0.5 && guide_on > 0.5 && inside && now - seen < trust) ? mismatch(vec2(ip), hs) : 0.0;
    float fitw = land_all > 0.5 ? 1.0 : 1.0 - mis;
    float soft = land_all > 0.5 ? mis : 0.0;
    mt *= fitw;
    vec4 c_out = vec4(fitw, soft, 0.0, 0.0);
    if (raw > 0.5) {
        float vr = inside ? texture(ai_tex, a).r : s.x;
        float vs = (inside && soft > 0.0) ? soft_raw(a, hs) : vr;
        float vt = mix(vr, vs, soft);
        c_out.b = vs;
        vec2 c1 = b.ba;
        if (land) {
            s = vec4(vt, 0.0, mt, 0.0);
            c1 = vec2(0.0);
        } else {
            // the map and weight here changed by (s.x - vt, s.z - mt): the corrections take that on,
            // so what is shown stays put, then they ease to 0 (two steps, like the clean drawing)
            float jv = (s.z + s.w) < 0.002 ? 0.0 : s.x - vt;
            vec2 c2 = s.yw + vec2(jv, s.z - mt);
            c1 = (c1 + vec2(jv, s.z - mt)) * (1.0 - k);
            c2 += (c1 - c2) * k;
            s = vec4(vt, c2.x, mt, c2.y);
        }
        b = vec4(l, seen, c1);
    } else {
        float vt = inbox ? (soft > 0.0 ? mix(ai_grown(p), soft_half(p, hs), soft) : ai_grown(p)) : s.x;
        if (land) {
            s = vec4(vt, vt, mt, mt);
        } else {
            if (s.z < 0.002 && s.w < 0.002) s.xy = vec2(vt);     // no AI depth shown here: nothing to ease from
            float v1 = s.x + (vt - s.x) * k, m1 = s.z + (mt - s.z) * k;
            s = vec4(v1, s.y + (v1 - s.y) * k, m1, s.w + (m1 - s.w) * k);
        }
        b = vec4(l, seen, 0.0, 0.0);
    }
    // (both written once, at the end: an early return with two outputs gave wrong values on the Intel driver)
    out_a = s;
    out_b = b;
    out_c = c_out;
}
"""
# ai_fit: counts (occlusion query) the points in the AI's area whose brightness differs from what the
# last ease pass saw: the CPU learns one frame later whether the picture there changed at all.
FIT_DETECT_FS = """
#version 330
uniform sampler2D state_b;
uniform sampler2D screen_tex;
out vec4 color;
const float CHANGE = 1.5 / 255.0;
void main() {
    ivec2 ip = ivec2(gl_FragCoord.xy);
    vec2 hs = vec2(textureSize(state_b, 0));
    vec3 c = textureLod(screen_tex, (vec2(ip) + 0.5) / hs, 0.0).rgb;
    if (abs((c.r + c.g + c.b) / 3.0 - texelFetch(state_b, ip, 0).r) <= CHANGE) discard;
    color = vec4(1.0);
}
"""
# WARP_FS reading the eased AI depth (SPARSE, only while an ease runs)
WARP_EASE_FS = WARP_FS.replace(
    "uniform sampler2D ai_tex;       // 0 far .. 1 near\n",
    "uniform sampler2D ai_tex;       // 0 far .. 1 near\n"
    "uniform sampler2D ease_a;       // AI_EASE_FS (raw): .r map here, .g its correction, .a the weight's\n"
    "uniform sampler2D ease_c;       // ai_fit: weight factor, soft share, soft value\n").replace(
    """        if (all(greaterThanEqual(a, vec2(0.0))) && all(lessThanEqual(a, vec2(1.0)))) {
            float m = max(smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r), ai_all);
            d += m * edge * ai_range * (texture(ai_tex, a).r - 0.5);
        }
""", """        vec4 e = texture(ease_a, p);
        float v = e.r, m = 0.0;
        if (all(greaterThanEqual(a, vec2(0.0))) && all(lessThanEqual(a, vec2(1.0)))) {
            vec4 f = texture(ease_c, p);
            m = max(smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r), ai_all) * f.r;
            v = mix(texture(ai_tex, a).r, f.b, f.g);
        }
        m += e.a;
        if (m > 0.0) d += m * edge * ai_range * (v + e.g - 0.5);
""")
assert WARP_EASE_FS.count("texture(ease_a, p)") == 1
# (ai_grown exactly as DEPTH_FS has it)
AI_EASE_FS = AI_EASE_FS.replace("GROWN", "float ai_grown(vec2 p) {" + DEPTH_FS.split("float ai_grown(vec2 p) {", 1)[1].split(
    "float disparity(", 1)[0])
# DEPTH_FS reading the eased AI depth and weight (only while an ease runs)
DEPTH_EASE_FS = DEPTH_FS.replace(
    "uniform sampler2D ai_half;      // lined-up AI depth, half size\n",
    "uniform sampler2D ai_half;      // lined-up AI depth, half size\n"
    "uniform sampler2D ease_a;       // AI_EASE_FS: .g the AI depth shown (grown), .a its weight\n").replace(
    """        vec2 a = (p - ai_rect.xy) / (ai_rect.zw - ai_rect.xy);
        if (all(greaterThanEqual(a, vec2(0.0))) && all(lessThanEqual(a, vec2(1.0)))) {
            float m = max(smoothstep(0.3, 0.7, texture(mask_tex, p * mask_scale).r), ai_all);
            d += m * edge * ai_range * (ai_grown(p) - 0.5);
        }
""", """        vec4 e = textureLod(ease_a, p, 0.0);
        if (e.a > 0.0) d += e.a * edge * ai_range * (e.g - 0.5);
""")
assert DEPTH_EASE_FS.count("textureLod(ease_a, p, 0.0)") == 1 and "ai_rect.zw" not in DEPTH_EASE_FS

# RANGE in two steps (the same numbers as one loop over rows x columns, with a third
# of the look-ups): first the smallest and largest depth of each map column over a tile row
# (rows -1 .. T), then of each tile over its columns (-reach .. T + reach).
RANGE_COLS_FS = """
#version 330
uniform sampler2D depth_tex;
out vec4 color;
const int T = 8;                // map px per tile
void main() {
    ivec2 size = textureSize(depth_tex, 0);
    ivec2 g = ivec2(gl_FragCoord.xy);          // x: map column, y: tile row
    float lo = 1e6, hi = -1e6;
    for (int y = -1; y <= T; y++) {
        float d = texelFetch(depth_tex, ivec2(g.x, clamp(g.y * T + y, 0, size.y - 1)), 0).r;
        lo = min(lo, d);
        hi = max(hi, d);
    }
    color = vec4(lo, hi, 0.0, 1.0);
}
"""

RANGE_FS = """
#version 330
uniform sampler2D cols_tex;     // RANGE_COLS_FS's result
uniform int reach;              // how far a pixel can come from, in map px
out vec4 color;
const int T = 8;                // map px per tile
void main() {
    int w = textureSize(cols_tex, 0).x;
    ivec2 g = ivec2(gl_FragCoord.xy);
    float lo = 1e6, hi = -1e6;
    for (int x = -reach; x < T + reach; x++) {
        vec2 d = texelFetch(cols_tex, ivec2(clamp(g.x * T + x, 0, w - 1), g.y), 0).rg;
        lo = min(lo, d.r);
        hi = max(hi, d.g);
    }
    color = vec4(lo, hi, 0.0, 1.0);
}
"""

CLEAN_FS = """
#version 330
uniform sampler2D screen_tex;
uniform float bgr_src;
uniform sampler2D depth_tex;
uniform sampler2D range_tex;
uniform sampler2D plain_tex;
uniform sampler2D dot_tex;
uniform vec2 screen;
uniform float view_sign;
uniform vec2 box;
uniform vec2 plain_scale;
uniform float dots_on;
uniform float dots_opacity;
uniform float even_text;        // see src_out in WARP_FS
in vec2 uv;
out vec4 color;

const float WALL = 0.7;        // depth px per source px: steeper than this is a step, not a slope

float plain_at(vec2 p) { return smoothstep(0.4, 0.8, texture(plain_tex, p * plain_scale).r); }

// x in source px
float depth(float x, float y) { return textureLod(depth_tex, vec2(x / screen.x, y), 0.0).r; }

vec3 look(float x, float y) {
    vec2 p = vec2(clamp(x / screen.x, 0.0, 1.0), y);
    vec3 c;
    if (even_text > 0.5) {
        vec2 o = vec2(0.5 / screen.x, 0.0);
        c = 0.5 * (textureLod(screen_tex, p - o, 0.0).rgb + textureLod(screen_tex, p + o, 0.0).rgb);
    } else {
        c = textureLod(screen_tex, p, 0.0).rgb;
    }
    if (bgr_src > 0.5) c = c.bgr;
    if (dots_on > 0.5) {
        float pl = plain_at(p);
        if (pl > 0.0) {
            float dt = textureLod(dot_tex, p * screen / 1024.0, 0.0).r;
            vec3 ink = dot(c, vec3(0.299, 0.587, 0.114)) > 0.5 ? vec3(0.0) : vec3(1.0);
            c = mix(c, ink, pl * dots_opacity * dt);
        }
    }
    return c;
}

float find(float o, float y, float e, float lo, float hi) {
    // the point x of the desktop with depth D shows at x + e * D. Walk D from near to far.
    const float STEP = 2.0;                               // a step in the half-size map is 2 px wide: none is missed
    int n = int(ceil((hi - lo) / STEP)) + 1;
    float d1 = hi, h1 = depth(o - e * hi, y);
    if (h1 >= hi - 0.001) return o - e * hi;
    float d0 = d1, h0 = h1;
    for (int i = 1; i <= n; i++) {
        d0 = d1; h0 = h1;
        d1 = max(hi - float(i) * STEP, lo - 0.01);
        h1 = depth(o - e * d1, y);
        if (h1 >= d1) break;
    }
    if (h1 - h0 < WALL * (d0 - d1)) {                     // a surface: land exactly on it
        float a = d0 - h0, b = h1 - d1;
        float d = mix(d0, d1, a / max(a + b, 1e-5));
        return o - e * depth(o - e * d, y);
    }
    // a step. Halve the interval: either a surface starts right behind the edge, or it is a gap
    for (int i = 0; i < 5; i++) {
        float m = 0.5 * (d0 + d1), h = depth(o - e * m, y);
        if (h >= m) { d1 = m; h1 = h; } else { d0 = m; h0 = h; }
    }
    float x = o - e * 0.5 * (d0 + d1);
    // Find the step itself: the map is half size, so it is ~2 px wide; its middle is the edge
    float far = depth(x - e * 2.0, y), near = depth(x + e * 2.0, y), mid = 0.5 * (far + near);
    float a = -2.0, b = 2.0;
    for (int i = 0; i < 4; i++) {
        float m = 0.5 * (a + b);
        if (depth(x + e * m, y) < mid) a = m; else b = m;
    }
    float wall = x + e * 0.5 * (a + b);
    float front = o - e * near;
    if ((front - wall) * e >= 0.0) return front;          // still on the front thing
    float edge = wall - e * 1.0;                          // gap: mirror the far side in
    float behind = (o - e * far - edge) * e;              // how far into the gap this pixel is
    return edge - e * abs(behind);
}

void main() {
    bool left = uv.x < 0.5;
    float e = left ? view_sign : -view_sign;
    float ox = left ? uv.x * 2.0 : uv.x * 2.0 - 1.0;
    float oy = (1.0 - uv.y - box.x) / box.y;
    if (oy < 0.0 || oy > 1.0) { color = vec4(0.0, 0.0, 0.0, 1.0); return; }
    float o = ox * screen.x;
    ivec2 tile = ivec2(vec2(o, oy * screen.y) / 16.0);
    vec2 r = texelFetch(range_tex, min(tile, textureSize(range_tex, 0) - 1), 0).rg;
    vec3 c = vec3(0.0);
    float n = 1.0, h = 0.25 / (box.y * screen.y);                  // h: a quarter of an output row
    bool flat_here = r.y - r.x < 0.02;
    for (float i = 0.0; i < n; i += 1.0) {                         // one loop: the search is compiled only once
        float side = i == 0.0 ? 0.0 : (i == 1.0 ? -1.0 : 1.0);
        float y = oy + side * h, oo = o + side * 0.6;
        float x = flat_here ? oo - e * r.y : find(oo, y, e, r.x, r.y);
        // beside a step: average 3 points, so the rim isn't jagged
        if (i == 0.0 && !flat_here && abs(depth(x - 3.0, y) - depth(x + 3.0, y)) > 0.7) n = 3.0;
        c += look(x, y);
    }
    c /= n;
    color = vec4(c, 1.0);
}
"""

# Half-size RGB copy of the desktop for the analysis process (2x2 box filter via one
# bilinear tap at the shared corner of 4 pixels). Written so the read-back is top row first.
REGION_FS = """
#version 330
uniform sampler2D screen_tex;
uniform float bgr_src;
uniform vec2 off;               // top-left of the spot, desktop px (row 0 = top)
out vec4 color;
void main() {
    vec3 c = texelFetch(screen_tex, ivec2(gl_FragCoord.xy + off), 0).rgb;
    color = vec4(bgr_src > 0.5 ? c.bgr : c, 1.0);
}
"""

DOWN_FS = """
#version 330
uniform sampler2D screen_tex;
uniform float bgr_src;
in vec2 uv;
out vec4 color;
void main() {
    vec3 c = texture(screen_tex, uv).rgb;
    color = vec4(bgr_src > 0.5 ? c.bgr : c, 1.0);
}
"""

# Layer fade (setting layer_fade_s), one step: the layout map that is shown (r) follows a
# middle value (g), which follows the newest map from the layout process. Two stages in a row
# start from standstill. k = share of the way covered in this step (1 = land on it at once).
EASE_FS = """
#version 330
uniform sampler2D tgt_tex;
uniform sampler2D state_tex;
uniform float k;
out vec2 f;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float t = texelFetch(tgt_tex, p, 0).r;
    vec2 s = texelFetch(state_tex, p, 0).rg;
    float mid = s.g + (t - s.g) * k;
    f = vec2(s.r + (mid - s.r) * k, mid);
}
"""

# Counts the points of the layout map that are not exactly on the newest map yet (both values).
# A point that is exactly there stays there whatever k is, so later fade steps can leave it out.
LANDED_FS = """
#version 330
uniform sampler2D tgt_tex;
uniform sampler2D state_tex;
out vec4 f;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float t = texelFetch(tgt_tex, p, 0).r;
    vec2 s = texelFetch(state_tex, p, 0).rg;
    if (s.r == t && s.g == t) discard;
    f = vec4(1.0);
}
"""

# The finished picture kept from the last frame, copied to the screen as it is.
COPY_FS = """
#version 330
uniform sampler2D scene_tex;
uniform ivec2 origin;           // where the picture starts in the window
out vec4 color;
void main() { color = texelFetch(scene_tex, ivec2(gl_FragCoord.xy) - origin, 0); }
"""

GL_ANY_SAMPLES_PASSED, GL_QUERY_RESULT, GL_QUERY_RESULT_AVAILABLE = 0x8C2F, 0x8866, 0x8867


def _gl_query_funcs():
    """Occlusion-query functions (OpenGL 3.3) that can be asked without waiting; None if unavailable."""
    try:
        import glfw
        out = {}
        u = ctypes.c_uint
        for name, args in (("glGenQueries", (ctypes.c_int, ctypes.POINTER(u))), ("glBeginQuery", (u, u)),
                           ("glEndQuery", (u,)), ("glGetQueryObjectuiv", (u, u, ctypes.POINTER(u))),
                           ("glDeleteQueries", (ctypes.c_int, ctypes.POINTER(u)))):
            p = glfw.get_proc_address(name)
            if not p:
                return None
            out[name] = ctypes.WINFUNCTYPE(None, *args)(p)
        return out
    except Exception:
        return None

SPRITE_VS = """
#version 330
in vec2 pos;
uniform vec4 rect;   // x0 y0 x1 y1 in output pixels, image space (y down)
uniform vec2 out_size;
out vec2 uv;
void main() {
    uv = pos * 0.5 + 0.5;
    vec2 px = mix(rect.xy, rect.zw, vec2(uv.x, 1.0 - uv.y));
    gl_Position = vec4(px.x / out_size.x * 2.0 - 1.0, 1.0 - px.y / out_size.y * 2.0, 0.0, 1.0);
}
"""

SPRITE_FS = """
#version 330
uniform sampler2D tex;
uniform float opacity;
uniform int mode;        // 0 = texture, 1 = soft dot, 2 = part of the screen (typing lens), 3 = solid
uniform vec3 dot_color;
uniform vec4 src_rect;   // mode 2: u0 v0 u1 v1 of the captured screen (v0 = top)
uniform float bgr;       // mode 2: texture holds BGRA bytes
in vec2 uv;
out vec4 color;
void main() {
    if (mode == 0) {
        vec4 c = texture(tex, vec2(uv.x, 1.0 - uv.y));
        color = vec4(c.rgb, c.a * opacity);
    } else if (mode == 2) {
        vec3 c = texture(tex, mix(src_rect.xy, src_rect.zw, vec2(uv.x, 1.0 - uv.y))).rgb;
        color = vec4(bgr > 0.5 ? c.bgr : c, opacity);
    } else if (mode == 3) {
        color = vec4(dot_color, opacity);
    } else {
        float r = length(uv - 0.5) * 2.0;
        color = vec4(dot_color, (1.0 - smoothstep(0.55, 1.0, r)) * opacity);
    }
}
"""


def make_dot_pattern(n, spacing=9.0, sigma=1.2, seed=7):
    """Tiling random-dot texture: soft round dots about `spacing` px apart on average,
    at random sub-pixel positions, peak 255. Soft edges let sub-pixel shifts show. Smaller dots
    (sigma 0.75) fell between pixels once each half is drawn at half size, so the eyes' dots
    matched only 83% at half-pixel shifts (97% now)."""
    rng = np.random.default_rng(seed)
    count = int(n * n / (spacing * spacing))
    xs, ys = rng.uniform(0, n, count), rng.uniform(0, n, count)
    img = np.zeros((n, n), np.float32)
    r = 4
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            px = np.floor(xs).astype(np.int64) + dx
            py = np.floor(ys).astype(np.int64) + dy
            d2 = (px + 0.5 - xs) ** 2 + (py + 0.5 - ys) ** 2
            np.add.at(img, (py % n, px % n), np.exp(-d2 / (2 * sigma * sigma)))
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


class Renderer:
    def __init__(self, ctx, screen_wh):
        self.ctx = ctx
        self.W, self.H = screen_wh
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.warp = ctx.program(vertex_shader=VS, fragment_shader=WARP_FS)
        self.sprite = ctx.program(vertex_shader=SPRITE_VS, fragment_shader=SPRITE_FS)
        self.warp_vao = ctx.vertex_array(self.warp, [(quad, "2f", "pos")])
        self.sprite_vao = ctx.vertex_array(self.sprite, [(quad, "2f", "pos")])
        self.screen_tex = ctx.texture((self.W, self.H), 4, dtype="f1")
        # layout map: the newest one from the layout process (tgt) and the one shown, which eases
        # toward it on the graphics chip every frame (two copies, written in turn)
        lw, lh = self.W // 2, self.H // 2
        self.layout_tgt = ctx.texture((lw, lh), 1, dtype="f4")
        self.layout_tgt.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.layout_pair = [ctx.texture((lw, lh), 2, dtype="f4") for _ in range(2)]
        self.layout_fbos = [ctx.framebuffer([t]) for t in self.layout_pair]
        for t in self.layout_pair:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            t.write(np.zeros((lh, lw, 2), np.float32).tobytes())
        self.layout_tex = self.layout_pair[0]      # the one shown (its first value)
        self.ease_prog = ctx.program(vertex_shader=VS, fragment_shader=EASE_FS)
        self.ease_vao = ctx.vertex_array(self.ease_prog, [(quad, "2f", "pos")])
        self.ease_prog["tgt_tex"] = 10
        self.ease_prog["state_tex"] = 11
        self.fade_s, self.fade_until, self.fade_at, self.fade_top = 0.0, 0.0, 0.0, 0.0
        self.fade_steps = 0                        # counted for the log
        # Only the parts of the layout map that can still change are worked on:
        self.fade_rects = []      # boxes (map px) not known to be exactly on the newest map
        self.pair_stale = []      # boxes where the copy that isn't shown differs from the shown one
        self.unproven = []        # [(query, boxes)]: landed; the graphics chip is checking "exactly"
        self._tgt = None          # the newest map as uploaded (to see where the next one differs)
        self.landed_prog = ctx.program(vertex_shader=VS, fragment_shader=LANDED_FS)
        self.landed_vao = ctx.vertex_array(self.landed_prog, [(quad, "2f", "pos")])
        self.landed_prog["tgt_tex"] = 10
        self.landed_prog["state_tex"] = 11
        self.check_fbo = ctx.framebuffer([ctx.renderbuffer((lw, lh), 1)])
        self.gl_query = _gl_query_funcs()
        # where a depth source changed since the depth map (clean edges) / the picture (old drawing)
        # was last made: boxes in map px; depth_dirty / warp_all = everywhere
        self.depth_rects, self.warp_rects, self.warp_all = [], [], True
        self.ai_touch = True      # the AI map or the photo mask was uploaded since the last depth map
        self.ai_tex = ctx.texture((4, 4), 1, dtype="f4")
        self.mask_tex = ctx.texture((4, 4), 1, dtype="f4")
        self.cursor_tex = ctx.texture((4, 4), 4, dtype="f1")
        self.hud_tex = ctx.texture((4, 4), 4, dtype="f1")
        self.flash_tex = ctx.texture((4, 4), 4, dtype="f1")
        self.flash_size = (1, 1)
        self.eyes_tex = ctx.texture((4, 4), 4, dtype="f1")
        self.eyes_size = (1, 1)
        for t in (self.screen_tex, self.ai_tex, self.mask_tex, self.cursor_tex, self.hud_tex,
                  self.flash_tex, self.eyes_tex):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
        self.screen_tex.write(np.zeros((self.H, self.W, 4), np.uint8).tobytes())
        self.layout_tgt.write(np.zeros((lh, lw), np.float32).tobytes())
        self.cursor_size = (1, 1)
        self.hud_size = (1, 1)
        self.sprite_ver = 0          # counts uploads of the pointer, HUD and message pictures
        self.tilt_y = (0, 0)         # tilt training: output px each half is moved down (left, right)
        self.set_keep_ratio(True)
        self.bgr_src = 1.0
        self.warp["bgr_src"] = 1.0
        # half-size copy for the analysis process, read back asynchronously through a PBO
        self.down = ctx.program(vertex_shader=VS, fragment_shader=DOWN_FS)
        self.down_vao = ctx.vertex_array(self.down, [(quad, "2f", "pos")])
        self.small_wh = (self.W // 2, self.H // 2)
        self.small_fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer(self.small_wh)])
        # three read-back buffers in turn; each is read only once a GPU fence says the copy is
        # done. ("2 frames later" was not enough on a busy GPU: the read then waited ~22 ms.)
        self.small_pbos = [ctx.buffer(reserve=self.small_wh[0] * self.small_wh[1] * 3) for _ in range(3)]
        self.small_queue = []     # (pbo index, frame number requested, fence or None)
        self.small_next = 0
        self.gl_sync = _gl_sync_funcs()
        if self.gl_sync:
            # tell the driver these buffers are read by the CPU (moderngl can't): otherwise the
            # Intel driver keeps them in uncached memory and each 1.5 MB read took ~15 ms
            f = self.gl_sync
            for b in self.small_pbos:
                f["glBindBuffer"](GL_COPY_WRITE_BUFFER, b.glo)
                f["glBufferData"](GL_COPY_WRITE_BUFFER, b.size, None, GL_STREAM_READ)
            f["glBindBuffer"](GL_COPY_WRITE_BUFFER, 0)
        # setting fast_readback: the same copies, copied out on a helper thread
        self.fast_read = False
        self.copying = []         # (future, mapped buffer index, output array), oldest first
        self._copier = None
        n = self.small_wh[0] * self.small_wh[1] * 3
        self.mapped_pbos = _mapped_read_buffers(ctx, n, 3) if self.gl_sync else None
        self.mapped_out = [np.empty((self.small_wh[1], self.small_wh[0], 3), np.uint8) for _ in range(5)]
        self.mapped_next = 0
        # word shifts: a full-size copy of the one spot being picked (the half-size copy can't
        # tell a word space from a letter gap), read back a frame later like the half-size copy
        self.region_prog = ctx.program(vertex_shader=VS, fragment_shader=REGION_FS)
        self.region_vao = ctx.vertex_array(self.region_prog, [(quad, "2f", "pos")])
        self.region_fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((self.W, self.H))])
        self.region_pbo = ctx.buffer(reserve=self.W * self.H * 3)
        self.region_req = None    # (rect, w, h, frame requested, fence or None)
        self.plain_tex = ctx.texture((4, 4), 1, dtype="f4")
        self.plain_tex.write(np.zeros((4, 4), np.float32).tobytes())
        self.plain_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.plain_tex.repeat_x = self.plain_tex.repeat_y = False
        self.dot_tex = ctx.texture((1024, 1024), 1, data=make_dot_pattern(1024).tobytes(), dtype="f1")
        self.dot_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)   # sub-pixel shifts stay visible
        self.dot_tex.repeat_x = self.dot_tex.repeat_y = True
        self.warp["screen_tex"] = 0
        self.warp["layout_tex"] = 1
        self.warp["ai_tex"] = 2
        self.warp["mask_tex"] = 3
        self.warp["plain_tex"] = 4
        self.warp["dot_tex"] = 5
        self._init_clean(quad)
        self.set_dots(False, 0.0, (1.0, 1.0), None)
        self.drift_state = None
        self.set_drift(None, 0.0)
        self.even_text = False       # settings: even_text (see src_out in WARP_FS)
        self.ai_all = 0.0            # soft_switch: AI depth's weight outside photos/videos
        self.warp["screen"] = (float(self.W), float(self.H))
        self.sprite["tex"] = 0
        self.sprite["out_size"] = (float(self.W), float(self.H))
        self._warp_names = [n for n in self.warp_ease._members if n in self.warp._members
                            and type(self.warp._members[n]) is _moderngl.Uniform]
        for v in list(vars(self).values()):
            if type(v) is moderngl.Program:
                keep_uniforms(v)

    def _init_clean(self, quad):
        ctx = self.ctx
        self.clean = True            # False = the old drawing (settings: clean_edges)
        self.depth_prog = ctx.program(vertex_shader=VS, fragment_shader=DEPTH_FS)
        self.ai_prog = ctx.program(vertex_shader=VS, fragment_shader=AI_FS)
        self.ai_vao = ctx.vertex_array(self.ai_prog, [(quad, "2f", "pos")])
        self.range_prog = ctx.program(vertex_shader=VS, fragment_shader=RANGE_FS)
        self.clean_prog = ctx.program(vertex_shader=VS, fragment_shader=CLEAN_FS)
        self.depth_vao = ctx.vertex_array(self.depth_prog, [(quad, "2f", "pos")])
        self.range_vao = ctx.vertex_array(self.range_prog, [(quad, "2f", "pos")])
        self.clean_vao = ctx.vertex_array(self.clean_prog, [(quad, "2f", "pos")])
        w, h = self.W // 2, self.H // 2
        self.depth_tex = ctx.texture((w, h), 1, dtype="f2")
        self.depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.range_tex = ctx.texture((-(-w // 8), -(-h // 8)), 2, dtype="f2")
        self.range_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.ai_half = ctx.texture((w, h), 1, dtype="f2")
        self.ai_half.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.ai_fbo = ctx.framebuffer([self.ai_half])
        self.grow = 2.0              # in AI map px
        for t in (self.depth_tex, self.range_tex, self.ai_half):
            t.repeat_x = t.repeat_y = False
        self.depth_fbo = ctx.framebuffer([self.depth_tex])
        self.range_fbo = ctx.framebuffer([self.range_tex])
        self.cols_prog = ctx.program(vertex_shader=VS, fragment_shader=RANGE_COLS_FS)
        self.cols_vao = ctx.vertex_array(self.cols_prog, [(quad, "2f", "pos")])
        self.range_cols = ctx.texture((w, -(-h // 8)), 2, dtype="f2")
        self.range_cols.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.range_cols.repeat_x = self.range_cols.repeat_y = False
        self.cols_fbo = ctx.framebuffer([self.range_cols])
        for name, unit in (("layout_tex", 1), ("ai_tex", 2), ("mask_tex", 3), ("plain_tex", 4),
                           ("screen_tex", 0), ("guide_tex", 8), ("ai_half", 9)):
            self._set(self.depth_prog, name, unit)
            self._set(self.ai_prog, name, unit)
        self._set(self.depth_prog, "screen", (float(self.W), float(self.H)))
        self.cols_prog["depth_tex"] = 6
        self.range_prog["cols_tex"] = 12
        # ai_ease_s: the eased AI depth (see AI_EASE_FS), two copies written in turn
        self.depth_ease_prog = ctx.program(vertex_shader=VS, fragment_shader=DEPTH_EASE_FS)
        self.depth_ease_vao = ctx.vertex_array(self.depth_ease_prog, [(quad, "2f", "pos")])
        self.ai_ease_prog = ctx.program(vertex_shader=VS, fragment_shader=AI_EASE_FS)
        self.ai_ease_vao = ctx.vertex_array(self.ai_ease_prog, [(quad, "2f", "pos")])
        for name, unit in (("layout_tex", 1), ("ai_tex", 2), ("mask_tex", 3), ("plain_tex", 4),
                           ("screen_tex", 0), ("guide_tex", 8), ("ai_half", 9), ("ease_a", 14)):
            self._set(self.depth_ease_prog, name, unit)
        self._set(self.depth_ease_prog, "screen", (float(self.W), float(self.H)))
        for name, unit in (("state_a", 14), ("state_b", 15), ("ai_half", 9), ("mask_tex", 3), ("screen_tex", 0),
                           ("guide_tex", 8)):
            self._set(self.ai_ease_prog, name, unit)
        self.fit_prog = ctx.program(vertex_shader=VS, fragment_shader=FIT_DETECT_FS)
        self.fit_vao = ctx.vertex_array(self.fit_prog, [(quad, "2f", "pos")])
        self._set(self.fit_prog, "state_b", 15)
        self._set(self.fit_prog, "screen_tex", 0)
        self.fit_fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((w, h), 1)])
        self.fit_query = ctx.query(samples=True)
        self.ai_fit = False           # settings: ai_fit
        self.screen_new = False       # the app: a new desktop picture came this frame
        self.fit_live = False         # a count was started and not read yet
        self.fit_fence = None         # its "done" marker on the chip
        self.fit_hits = 0
        self._set(self.ai_ease_prog, "ai_tex", 2)
        self.warp_ease = ctx.program(vertex_shader=VS, fragment_shader=WARP_EASE_FS)
        self.warp_ease_vao = ctx.vertex_array(self.warp_ease, [(quad, "2f", "pos")])
        self.sparse_easing, self.sparse_ver, self.ease_path = False, None, None
        self.ai_ver = self.mask_ver = 0
        self.ease_a = [ctx.texture((w, h), 4, dtype="f4") for _ in range(2)]
        self.ease_b = [ctx.texture((w, h), 4, dtype="f4") for _ in range(2)]
        self.ease_c = [ctx.texture((w, h), 4, dtype="f2") for _ in range(2)]
        for t in self.ease_c:
            t.write(np.tile(np.array([1, 0, 0, 0], np.float16), (h, w, 1)).tobytes())
        for t in self.ease_a + self.ease_b + self.ease_c:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
        for t in self.ease_a:
            t.write(np.zeros((h, w, 4), np.float32).tobytes())
        never = np.zeros((h, w, 4), np.float32)
        never[..., 1] = -1e9                     # no change seen yet (a black spot may never show one)
        for t in self.ease_b:
            t.write(never.tobytes())
        self.ease_fbos = [ctx.framebuffer([self.ease_a[i], self.ease_b[i], self.ease_c[i]]) for i in range(2)]
        self.ease_cur = 0
        self.ai_ease_s = 0.0          # settings: ai_ease_s (0 = new AI depth lands at once, as before)
        self.ai_land_all = False      # the app: the picture under the AI keeps changing (video): land all
        self.ease_now = None          # the app's clock for this frame (None: read it here)
        self.ease_until, self.ease_at, self.ease_synced = 0.0, 0.0, False
        self.ease_box = self.ease_last_box = None
        self.ease_t0 = None           # the clock's first value: times on the chip count from it
        self.ease_passes = 0
        # the finished picture of the last frame (both eyes, without pointer, HUD and lens): when
        # nothing or only a part of it changed, the rest is not drawn again (see prepare_scene)
        self.scene_tex = ctx.texture((self.W, self.H), 4, dtype="f1")
        self.scene_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.scene_tex.repeat_x = self.scene_tex.repeat_y = False
        self.scene_fbo = ctx.framebuffer([self.scene_tex])
        self.copy_prog = ctx.program(vertex_shader=VS, fragment_shader=COPY_FS)
        self.copy_vao = ctx.vertex_array(self.copy_prog, [(quad, "2f", "pos")])
        self.copy_prog["scene_tex"] = 13
        self.scene_ok = False        # scene_tex holds the picture of the last frame
        self.scene_key = None        # the values that picture was made with
        self.scene_direct = None     # set by prepare_scene: draw straight to the screen this frame
        self.full_streak = 0         # frames in a row that needed the whole picture anew
        self.screen_same = False     # the app sets True before a frame whose desktop picture is unchanged
        self.scene_stats = [0, 0, 0]  # frames with nothing / a part / all of the picture redrawn (for the log)
        self.reach = None            # the range map's reach now (map px)
        self.depth_ukey = None       # the values the depth shaders' settings were sent with
        for name, unit in (("screen_tex", 0), ("plain_tex", 4), ("dot_tex", 5), ("depth_tex", 6), ("range_tex", 7)):
            self._set(self.clean_prog, name, unit)
        self._set(self.clean_prog, "screen", (float(self.W), float(self.H)))
        self.guide_tex = ctx.texture((4, 4), 3, dtype="f1")
        self.guide_on = False        # the AI map came with the picture it was made from
        self.line_up = True          # settings: ai_line_up
        self.depth_dirty = True      # a depth source was uploaded
        self.depth_key = None        # the values the depth map was made with
        self.depth_passes = self.ai_passes = 0     # counted for the log
        self.ai_dirty, self.ai_key = True, None
        self.screen_dirty = True     # the desktop picture changed (set by the app on each new frame)
        self.layout_top = 0.0        # largest |depth| in the layout map

    @staticmethod
    def _set(prog, name, value):
        if name in prog:             # the compiler drops unused names
            prog[name] = value

    # ------------------------------------------------------------ parts of the picture
    # Boxes are (left, top, right, bottom) in map px (half the desktop's), right/bottom not included.
    MAX_BOXES = 6

    def _add_rect(self, boxes, rect):
        """Adds a box to a list; boxes that touch become one, more than MAX_BOXES are joined."""
        w, h = self.W // 2, self.H // 2
        l, t = max(0, int(math.floor(rect[0]))), max(0, int(math.floor(rect[1])))
        r, b = min(w, int(math.ceil(rect[2]))), min(h, int(math.ceil(rect[3])))
        if r <= l or b <= t:
            return
        while True:
            for i, (L, T, R, B) in enumerate(boxes):
                if l <= R and L <= r and t <= B and T <= b:
                    l, t, r, b = min(l, L), min(t, T), max(r, R), max(b, B)
                    del boxes[i]
                    break
            else:
                break
        boxes.append((l, t, r, b))
        if len(boxes) > self.MAX_BOXES:          # too many: join the two whose joint box wastes least
            best = None
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, c = boxes[i], boxes[j]
                    u = (min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3]))
                    waste = ((u[2] - u[0]) * (u[3] - u[1]) - (a[2] - a[0]) * (a[3] - a[1])
                             - (c[2] - c[0]) * (c[3] - c[1]))
                    if best is None or waste < best[0]:
                        best = (waste, i, j, u)
            _, i, j, u = best
            del boxes[j]
            del boxes[i]
            self._add_rect(boxes, u)

    def _touch(self, rect=None):
        """A depth source changed: everywhere (None) or inside a box (map px)."""
        if rect is None:
            self.depth_dirty = self.warp_all = True
        else:
            self._add_rect(self.depth_rects, rect)
            self._add_rect(self.warp_rects, rect)

    def _most(self, gain, ai_range, ai_on):
        """The largest depth (px) anything can have now."""
        on, _, shape, _ = self.dots_state
        return (abs(gain) * (self.layout_top + (0.5 * ai_range if ai_on else 0.0)) + abs(shape[3]) * on
                + abs(self.drift_state[1]) + abs(self.drift_state[4]) + abs(self.drift_state[6])
                + abs(self.drift_state[9]) + abs(self.drift_state[11]))

    def _ai_box(self, ai_rect, grow):
        """The part of the lined-up AI map that the depth map reads: the AI's area plus the rim
        ai_grown looks at. (x, y, w, h) in map px, or None if empty."""
        w, h = self.W // 2, self.H // 2
        x0, y0, x1, y1 = ai_rect
        mx, my = int(math.ceil(grow[0] * w)) + 3, int(math.ceil(grow[1] * h)) + 3
        l, t = max(0, int(math.floor(x0 * w)) - mx), max(0, int(math.floor(y0 * h)) - my)
        r, b = min(w, int(math.ceil(x1 * w)) + mx), min(h, int(math.ceil(y1 * h)) + my)
        return (l, t, r - l, b - t) if r > l and b > t else None

    EASE_HOLD = 0.1      # ai_ease_s: where the picture changed this recently, AI depth lands at once

    def _ease_mode(self, ai_on, changed, ai_rect):
        """ai_ease_s: None (no ease running), "ease" (one more step) or "land" (the ease ends: the
        unchanged depth program takes over). Starts or lengthens an ease when the AI depth may have
        changed (a new map, mask, area, weight)."""
        now = self.ease_now if self.ease_now is not None else time.perf_counter()
        self._ease_t = now
        path = "sparse" if self._sparse_now else "clean"
        if path != self.ease_path:
            self.ease_path, self.ease_synced = path, False
        if self.ai_ease_s <= 0.0 or not ai_on:
            self.ease_synced = False
            if self.ease_until:
                self.ease_until = 0.0
                return "land"
            return None
        x0, y0, x1, y1 = ai_rect
        tw, th = self.ai_tex.size
        b = self._ai_box(ai_rect, (self.grow * (x1 - x0) / tw, self.grow * (y1 - y0) / th))
        box = (b[0], b[1], b[0] + b[2], b[1] + b[3]) if b else None
        if changed or not self.ease_synced:
            # the area to redo: where AI depth was and where it is now
            eb = None
            for one in ((self.ease_box if self.ease_until else self.ease_last_box), box):
                if one:
                    eb = one if eb is None else (min(eb[0], one[0]), min(eb[1], one[1]),
                                                 max(eb[2], one[2]), max(eb[3], one[3]))
            self.ease_box = eb
            self.ease_until = now + self.FADE_TAIL * self.ai_ease_s + (self.FIT_TRUST if self.ai_fit else 0.0)
        self.ease_last_box = box
        if not self.ease_until:
            return None
        if now >= self.ease_until:
            self.ease_until = 0.0
            return "land"
        return "ease"

    FIT_TRUST = 2.5      # ai_fit: a point unchanged this long counts as matching again (a change the AI never redoes)

    def _fit_changed(self, ai_on, ai_rect):
        """ai_fit: True if the picture inside the AI's area changed (the chip's count, one frame late)."""
        if not (self.ai_fit and self.ai_ease_s > 0.0 and ai_on and self.guide_on):
            if self.fit_fence is not None:
                self.gl_sync["glDeleteSync"](self.fit_fence)
            self.fit_live, self.fit_fence, self.screen_new = False, None, False
            return False
        hit = False
        if self.fit_live:
            # read the count only once the chip says that pass is done: reading it earlier waited
            # ~17 ms a frame in video (the chip runs a few frames behind)
            f, fence = self.gl_sync, self.fit_fence
            if fence is not None and f["glClientWaitSync"](fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0) == GL_TIMEOUT_EXPIRED:
                return False                       # not done yet: look again next frame
            if fence is not None:
                f["glDeleteSync"](fence)
            self.fit_live, self.fit_fence = False, None
            hit = self.fit_query.samples > 0
            self.fit_hits += hit
        if self.screen_new or not self.ease_synced:
            self.screen_new = False
            b = self._ai_box(ai_rect, (0.0, 0.0))
            if b:
                prev, vp = self.ctx.fbo, self.ctx.viewport
                self.ctx.disable(moderngl.BLEND)
                self.screen_tex.use(0)
                self.ease_b[self.ease_cur].use(15)
                self.fit_fbo.use()
                self.fit_fbo.scissor = b
                with self.fit_query:
                    self.fit_vao.render(moderngl.TRIANGLE_STRIP)
                self.fit_fbo.scissor = None
                self.fit_live = True
                if self.gl_sync:
                    self.fit_fence = self.gl_sync["glFenceSync"](GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
                prev.use()
                self.ctx.viewport = vp
        return hit

    _sparse_now = False
    sparse_most = 0.0

    def _sparse_ease(self, ai_rect, ai_on, mask_scale):
        """ai_ease_s in the older drawing (SPARSE). True while the whole picture must be drawn anew
        (an ease runs, or ends this frame)."""
        self._sparse_now = True
        ver = (self.ai_ver, self.mask_ver, tuple(float(v) for v in ai_rect),
               tuple(float(v) for v in mask_scale), round(float(self.ai_all), 3))
        hit = self._fit_changed(ai_on, ai_rect)
        mode = self._ease_mode(ai_on, ver != self.sparse_ver or hit, ai_rect)
        self._sparse_now = False
        self.sparse_ver = ver
        self.sparse_easing = mode == "ease"
        if mode and ai_on:
            prev, vp = self.ctx.fbo, self.ctx.viewport
            self.screen_tex.use(0)
            self.ai_tex.use(2)
            self.mask_tex.use(3)
            self.ai_half.use(9)
            self.guide_tex.use(8)
            self._set(self.ai_ease_prog, "raw", 1.0)
            self._ai_ease_step(ai_rect, mask_scale, self.ai_all, (0.0, 0.0), mode == "land")
            self._set(self.ai_ease_prog, "raw", 0.0)
            prev.use()
            self.ctx.viewport = vp
        return mode is not None

    def _ai_ease_step(self, ai_rect, mask_scale, ai_all, grow, land):
        """One step of the eased AI depth (AI_EASE_FS); land: straight onto the target."""
        now = self._ease_t
        if self.ease_t0 is None:
            self.ease_t0 = now
        dt = min(0.02, max(0.0, now - self.ease_at))      # (after a quiet time or a stall: one frame's step)
        self.ease_at = now
        land = land or not self.ease_synced or self.ai_land_all
        k = 1.0 if land else 1.0 - math.exp(-dt * self.FADE_RATE / self.ai_ease_s)
        w, h = self.W // 2, self.H // 2
        b = self._ai_box(ai_rect, grow)
        vbox = (b[0] / w, b[1] / h, (b[0] + b[2]) / w, (b[1] + b[3]) / h) if b else (2.0, 2.0, -1.0, -1.0)
        p = self.ai_ease_prog
        self._set(p, "ai_rect", tuple(float(v) for v in ai_rect))
        self._set(p, "mask_scale", tuple(float(v) for v in mask_scale))
        self._set(p, "ai_all", float(ai_all))
        self._set(p, "vbox", vbox)
        self._set(p, "k", float(k))
        self._set(p, "now", float(now - self.ease_t0))
        self._set(p, "hold", self.EASE_HOLD)
        self._set(p, "land_all", 1.0 if land else 0.0)
        self._set(p, "fit_on", 1.0 if self.ai_fit else 0.0)
        self._set(p, "guide_on", 1.0 if self.guide_on else 0.0)
        self._set(p, "bgr_src", float(self.bgr_src))
        self._set(p, "trust", self.FIT_TRUST)
        if self.guide_on:
            self.guide_tex.use(8)
        src, dst = self.ease_cur, 1 - self.ease_cur
        self.ctx.disable(moderngl.BLEND)          # (left on by the pointer's drawing it mixed the numbers up)
        self.ease_a[src].use(14)
        self.ease_b[src].use(15)
        self.ease_fbos[dst].use()
        self.ai_ease_vao.render(moderngl.TRIANGLE_STRIP)
        self.ease_cur = dst
        self.ease_a[dst].use(14)
        self.ease_synced = True
        self.ease_passes += 1

    def _update_depth(self, gain, ai_range, ai_rect, ai_on, mask_scale):
        """Redo the depth and range maps where something they depend on has changed. Returns
        None (nothing redone), "all", or the boxes (map px) that were redone."""
        guide = self.guide_on and self.line_up and ai_on
        # AI depth's weight drifts a little all the time; steps too small to see (0.05 px) would
        # otherwise mean a new map for every frame
        ai_range = round(ai_range * 60.0) / 60.0
        gain = round(gain, 3)
        ai_all = round(float(self.ai_all), 3)
        # (a drift changes depth only inside its own box: set_drift lists it; its size still
        # counts for the reach below)
        key = (gain, ai_range, tuple(ai_rect), ai_on, tuple(mask_scale), self.dots_state, guide, ai_all)
        reach = min(64, int(math.ceil(self._most(gain, ai_range, ai_on) / 2.0)) + 3)
        whole = self.depth_dirty or key != self.depth_key or reach != self.reach
        # lined up with the picture: a new picture needs a new map. That, a new AI map and a new
        # photo mask change depth only inside the AI's area.
        ai_part = ai_on and (self.ai_dirty or self.ai_touch or bool(guide and self.screen_dirty))
        hit = self._fit_changed(ai_on, ai_rect)
        ease = self._ease_mode(ai_on, ai_part or key != self.depth_key or hit, ai_rect)
        if not whole and not self.depth_rects and not ai_part and not ease:
            return None
        fresh = self.screen_dirty
        boxes, self.depth_rects = self.depth_rects, []
        if ai_part and not whole:
            w2, h2 = self.W // 2, self.H // 2
            self._add_rect(boxes, (math.floor(ai_rect[0] * w2) - 1, math.floor(ai_rect[1] * h2) - 1,
                                   math.ceil(ai_rect[2] * w2) + 1, math.ceil(ai_rect[3] * h2) + 1))
        if ease and not whole and self.ease_box:
            self._add_rect(boxes, self.ease_box)
        if ai_on:
            self.ai_touch = False
        self.depth_dirty, self.depth_key, self.screen_dirty = False, key, False
        self.depth_passes += 1
        on, scale, shape, kind = self.dots_state
        x0, y0, x1, y1 = ai_rect
        tw, th = self.ai_tex.size
        grow = (self.grow * (x1 - x0) / tw, self.grow * (y1 - y0) / th) if ai_on else (0.0, 0.0)
        ukey = (key, tw, th, self.bgr_src, self.grow)
        if ukey != self.depth_ukey:                # the shaders' settings: sent only when they change
            self.depth_ukey = ukey
            for d in (self.ai_prog, self.depth_prog, self.depth_ease_prog, self.ai_ease_prog):
                self._set(d, "gain", float(gain))
                self._set(d, "ai_range", float(ai_range))
                self._set(d, "ai_rect", tuple(float(v) for v in ai_rect))
                self._set(d, "ai_on", 1.0 if ai_on else 0.0)
                self._set(d, "ai_all", ai_all)
                self._set(d, "mask_scale", tuple(float(v) for v in mask_scale))
                self._set(d, "dots_on", on)
                self._set(d, "plain_scale", scale)
                self._set(d, "shape", shape)
                self._set(d, "shape_kind", kind)
                self._set(d, "bgr_src", self.bgr_src)
                self._set(d, "guide_on", 1.0 if guide else 0.0)
                self._set(d, "grow", grow)
        if reach != self.reach:
            self.reach = reach
            self.range_prog["reach"] = reach
        prev, vp = self.ctx.fbo, self.ctx.viewport
        S = moderngl.TRIANGLE_STRIP
        self.ctx.disable(moderngl.BLEND)
        self.screen_tex.use(0)
        self.layout_tex.use(1)
        self.ai_tex.use(2)
        self.mask_tex.use(3)
        self.plain_tex.use(4)
        if guide:
            self.guide_tex.use(8)
        self.ai_half.use(9)
        self.range_cols.use(12)
        ai_key = (tuple(ai_rect), guide, round(gain * ai_range))
        if ai_on and (self.ai_dirty or ai_key != self.ai_key or (guide and fresh)):      # the costly part
            self.ai_dirty, self.ai_key = False, ai_key
            self.ai_passes += 1
            box = self._ai_box(ai_rect, grow)
            if box:                                # only where the depth map reads it
                self.ai_fbo.use()
                self.ai_fbo.scissor = box
                self.ai_vao.render(S)
                self.ai_fbo.scissor = None
        if ease and ai_on:
            self._ai_ease_step(ai_rect, mask_scale, ai_all, grow, ease == "land")
        dvao = self.depth_ease_vao if ease == "ease" else self.depth_vao
        if whole:
            self.depth_fbo.use()
            dvao.render(S)
            self.depth_tex.use(6)
            self.cols_fbo.use()
            self.cols_vao.render(S)
            self.range_fbo.use()
            self.range_vao.render(S)
            out = "all"
        else:
            # depth changed only inside these boxes (a drifting part, layers on their way): the
            # same numbers as a whole pass gives there; everything else stays as it is
            self.depth_fbo.use()
            for l, t, r, b in boxes:
                self.depth_fbo.scissor = (l, t, r - l, b - t)
                dvao.render(S)
            self.depth_fbo.scissor = None
            self.depth_tex.use(6)
            tiles = [(l, r, (l - reach) // 8, (t - 1) // 8, -(-(r + reach) // 8), b // 8 + 1)
                     for l, t, r, b in boxes]
            self.cols_fbo.use()
            for l, r, tx0, ty0, tx1, ty1 in tiles:
                self.cols_fbo.scissor = (l, max(0, ty0), r - l, ty1 - max(0, ty0))
                self.cols_vao.render(S)
            self.cols_fbo.scissor = None
            self.range_fbo.use()
            for l, r, tx0, ty0, tx1, ty1 in tiles:
                self.range_fbo.scissor = (max(0, tx0), max(0, ty0), tx1 - max(0, tx0), ty1 - max(0, ty0))
                self.range_vao.render(S)
            self.range_fbo.scissor = None
            out = boxes
        prev.use()
        self.ctx.viewport = vp
        return out

    def set_keep_ratio(self, keep):
        """keep=True: each half is the desktop scaled evenly (16:9 kept), black bars
        above and below. keep=False: squeezed sideways to fill the half."""
        self.yscale = 0.5 if keep else 1.0
        self.ytop = (self.H - self.H * self.yscale) / 2.0       # output px
        self.warp["box"] = (self.ytop / self.H, self.yscale)
        self.box = (self.ytop / self.H, self.yscale)

    def use_shared_screen(self, tex):
        """Draw from a texture that the GPU capture fills directly (true RGBA order)."""
        self.screen_tex.release()
        self.screen_tex = tex
        self.bgr_src = 0.0
        self.warp["bgr_src"] = 0.0

    # ------------------------------------------------------------ uploads
    def upload_screen(self, frame_bgra):
        self.screen_tex.write(frame_bgra)
        self.screen_dirty = True

    # ------------------------------------------------------------ copy for analysis
    def request_small(self, frame_no):
        """Start an asynchronous read-back of a half-size RGB copy of the desktop.
        Returns False if all read-back buffers are still busy."""
        fast = bool(self.fast_read and self.mapped_pbos)
        if len(self.small_queue) >= len(self.small_pbos):
            return False
        busy = {(e[0], e[3]) for e in self.small_queue} | {(c[1], True) for c in self.copying}
        i = self.small_next
        if fast:                  # the mapped buffer must not be in use by a copy still queued
            i = next((k for k in range(3) if (k, True) not in busy), None)
            if i is None:
                return False
        else:
            while (i, False) in busy:
                i = (i + 1) % len(self.small_pbos)
            self.small_next = (i + 1) % len(self.small_pbos)
        self.small_fbo.use()
        self.screen_tex.use(0)
        self.down["bgr_src"] = self.bgr_src
        self.down_vao.render(moderngl.TRIANGLE_STRIP)
        self.small_fbo.read_into(self.mapped_pbos[i][0] if fast else self.small_pbos[i], components=3)
        self.ctx.screen.use()
        fence = self.gl_sync["glFenceSync"](GL_SYNC_GPU_COMMANDS_COMPLETE, 0) if self.gl_sync else None
        self.small_queue.append((i, frame_no, fence, fast))
        return True

    def fetch_small(self, frame_no):
        """The oldest copy the GPU has finished, or None (never waits, except as a last resort
        when a copy is 30 frames old). (H/2, W/2, 3) uint8 RGB, top row first."""
        if self.copying and self.copying[0][0].done():
            return self.copying.pop(0)[2]                   # copied out on the helper thread
        if not self.small_queue:
            return None
        i, asked, fence, fast = self.small_queue[0]
        if frame_no - asked < 2:
            return None
        if fence is not None:
            f = self.gl_sync
            r = f["glClientWaitSync"](fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0)
            if r == GL_TIMEOUT_EXPIRED and frame_no - asked < 30:
                return None
            if r == GL_TIMEOUT_EXPIRED and fast:       # a mapped buffer has no built-in wait: wait here
                f["glClientWaitSync"](fence, GL_SYNC_FLUSH_COMMANDS_BIT, 200_000_000)
            f["glDeleteSync"](fence)
        self.small_queue.pop(0)
        w, h = self.small_wh
        if fast:
            if self._copier is None:
                from concurrent.futures import ThreadPoolExecutor
                self._copier = ThreadPoolExecutor(1)
            out = self.mapped_out[self.mapped_next]          # 5 kept arrays in turn (no fresh 1.5 MB)
            self.mapped_next = (self.mapped_next + 1) % len(self.mapped_out)
            fut = self._copier.submit(chip_copy, out.reshape(-1), self.mapped_pbos[i][1])
            self.copying.append((fut, i, out))
            return None                                       # handed over on a later call
        return np.frombuffer(self.small_pbos[i].read(), np.uint8).reshape(h, w, 3)

    def request_region(self, rect, frame_no):
        """Start an asynchronous full-size RGB copy of rect (l, t, r, b desktop px). False if one
        is still under way or the rect is empty."""
        if self.region_req is not None:
            return False
        l, t = max(0, int(rect[0])), max(0, int(rect[1]))
        r, b = min(self.W, int(rect[2])), min(self.H, int(rect[3]))
        w, h = r - l, b - t
        if w < 4 or h < 4:
            return False
        prev, vp = self.ctx.fbo, self.ctx.viewport
        self.region_fbo.use()
        self.ctx.viewport = (0, 0, w, h)
        self.screen_tex.use(0)
        self._set(self.region_prog, "bgr_src", self.bgr_src)
        self._set(self.region_prog, "off", (float(l), float(t)))
        self.region_vao.render(moderngl.TRIANGLE_STRIP)
        self.region_fbo.read_into(self.region_pbo, viewport=(0, 0, w, h), components=3, alignment=1)
        (prev or self.ctx.screen).use()
        self.ctx.viewport = vp
        fence = self.gl_sync["glFenceSync"](GL_SYNC_GPU_COMMANDS_COMPLETE, 0) if self.gl_sync else None
        self.region_req = ((l, t, r, b), w, h, frame_no, fence)
        return True

    def fetch_region(self, frame_no):
        """(rect, (h, w, 3) uint8 RGB, top row first) once the copy is done, else None. Never
        waits: after 30 frames a copy still not done is dropped."""
        req = self.region_req
        if req is None:
            return None
        rect, w, h, asked, fence = req
        if frame_no - asked < 1:
            return None
        if fence is not None:
            f = self.gl_sync
            res = f["glClientWaitSync"](fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0)
            if res == GL_TIMEOUT_EXPIRED:
                if frame_no - asked < 30:
                    return None
                f["glDeleteSync"](fence)
                self.region_req = None
                return None
            f["glDeleteSync"](fence)
        elif frame_no - asked < 3:
            return None
        self.region_req = None
        img = np.frombuffer(self.region_pbo.read(size=w * h * 3), np.uint8).reshape(h, w, 3)
        return rect, img

    def read_screen_full(self):
        """Full-size RGB copy of the captured desktop (tests and snapshots only)."""
        fbo = self.ctx.simple_framebuffer((self.W, self.H))
        fbo.use()
        self.screen_tex.use(0)
        self.down["bgr_src"] = self.bgr_src
        self.down_vao.render(moderngl.TRIANGLE_STRIP)
        img = np.frombuffer(fbo.read(components=3), np.uint8).reshape(self.H, self.W, 3).copy()
        self.ctx.screen.use()
        fbo.release()
        return img

    FADE_TAIL = 2.5      # fades run this many times layer_fade_s, then land exactly (0.03% left)
    FADE_RATE = 4.7      # ~95% of the way in layer_fade_s
    FADE_MIN_STEP = 0.004

    def _ease_pass(self, k, rect=None, region=None):
        """One fade step into the other copy (k = 1: land on the newest map), or with rect
        (l, t, r, b in map px): land inside that box only, in the copy that is shown.
        region: boxes (map px) to do the step in; None = the whole map."""
        prev, vp = self.ctx.fbo, self.ctx.viewport
        self.ctx.disable(moderngl.BLEND)
        self.layout_tgt.use(10)
        src = self.layout_tex
        if rect is None:
            i = 1 - self.layout_pair.index(src)
            src.use(11)
            fbo = self.layout_fbos[i]
            fbo.use()
            self.ease_prog["k"] = float(k)
            if region is None:
                self.ease_vao.render(moderngl.TRIANGLE_STRIP)
                self._touch()
                whole = (0, 0) + tuple(src.size)   # (a step outside _fade_step: track all of it)
                self.fade_rects, self.pair_stale = [whole], [whole]
            else:
                for l, t, r, b in region:
                    fbo.scissor = (l, t, r - l, b - t)
                    self.ease_vao.render(moderngl.TRIANGLE_STRIP)
                fbo.scissor = None
            self.layout_tex = self.layout_pair[i]
        else:
            # k = 1 doesn't read the old value, so the shown copy can be written in place
            l, t, r, b = rect
            w, h = src.size
            l, t, r, b = max(0, l), max(0, t), min(w, r), min(h, b)
            if r > l and b > t:
                self.layout_pair[1 - self.layout_pair.index(src)].use(11)
                fbo = self.layout_fbos[self.layout_pair.index(src)]
                fbo.use()
                fbo.scissor = (l, t, r - l, b - t)
                self.ease_prog["k"] = 1.0
                self.ease_vao.render(moderngl.TRIANGLE_STRIP)
                fbo.scissor = None
        prev.use()
        self.ctx.viewport = vp

    # A fade works only where the map can still change. The rest is exactly on the
    # newest map in both copies, and a step leaves such a point exactly as it is (0 * k = 0), so
    # leaving it out gives the same numbers. Kept up to date:
    #   fade_rects  where the newest map differs from the one before it, since the last landing
    #   unproven    boxes that landed; the graphics chip is counting the points not exactly there
    #               (LANDED_FS). None: the boxes are dropped. Some: they go back to fade_rects.
    #   pair_stale  where the copy that isn't shown differs from the shown one (the last step's boxes)
    def _changed_box(self, m):
        """Where m differs from the map uploaded before it: None, a box, or "all" (first map)."""
        p = self._tgt
        if p is None or p.shape != m.shape:
            self._tgt = m.copy()
            return "all"
        d = m != p
        rows = np.flatnonzero(d.any(axis=1))
        if len(rows) == 0:
            return None
        cols = np.flatnonzero(d.any(axis=0))
        np.copyto(p, m)
        return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)

    def _moving(self):
        """Boxes whose points may not be exactly on the newest map."""
        out = list(self.fade_rects)
        for _, boxes in self.unproven:
            for b in boxes:
                self._add_rect(out, b)
        return out

    def _poll_landed(self):
        """Takes the answers of finished "exactly landed?" counts (never waits)."""
        if not self.unproven:
            return
        f, keep = self.gl_query, []
        for q, boxes in self.unproven:
            got = ctypes.c_uint(0)
            f["glGetQueryObjectuiv"](q, GL_QUERY_RESULT_AVAILABLE, ctypes.byref(got))
            if not got.value:
                keep.append((q, boxes))
                continue
            f["glGetQueryObjectuiv"](q, GL_QUERY_RESULT, ctypes.byref(got))
            f["glDeleteQueries"](1, ctypes.byref(ctypes.c_uint(q)))
            if got.value:                          # some point is a hair off: it stays in the fades
                for b in boxes:
                    self._add_rect(self.fade_rects, b)
        self.unproven = keep

    def _fade_step(self, k, land=False):
        """One step (or the landing) where the map can still change."""
        self._poll_landed()
        moving = self._moving()
        region = list(moving)
        for b in self.pair_stale:
            self._add_rect(region, b)
        if not region:
            return
        self._ease_pass(k, region=region)
        self.pair_stale = list(moving)             # the other copy now differs where values moved
        for b in moving:
            self._touch(b)
        if not land:
            return
        if not self.gl_query:                      # can't be checked: the boxes stay in the fades
            return
        # landed: once the chip confirms every point is exactly there, the boxes are left alone
        for q, _ in self.unproven:
            self.gl_query["glDeleteQueries"](1, ctypes.byref(ctypes.c_uint(q)))
        self.unproven, self.fade_rects = [], []
        if not moving:
            return
        prev, vp = self.ctx.fbo, self.ctx.viewport
        q = ctypes.c_uint(0)
        f = self.gl_query
        f["glGenQueries"](1, ctypes.byref(q))
        self.layout_tgt.use(10)
        self.layout_tex.use(11)
        self.check_fbo.use()
        f["glBeginQuery"](GL_ANY_SAMPLES_PASSED, q.value)
        for l, t, r, b in moving:
            self.check_fbo.scissor = (l, t, r - l, b - t)
            self.landed_vao.render(moderngl.TRIANGLE_STRIP)
        f["glEndQuery"](GL_ANY_SAMPLES_PASSED)
        self.check_fbo.scissor = None
        prev.use()
        self.ctx.viewport = vp
        self.unproven = [(q.value, moving)]

    def upload_layout(self, m, fade=0.0, snaps=None, now=0.0):
        """m: the newest layout map. fade (s) > 0 and snaps a list of boxes (map px): the map
        that is shown eases toward m, except inside those boxes, where it lands at once (a window
        moved there, or the page scrolled). snaps None or fade 0: all of it lands at once."""
        m = np.ascontiguousarray(m, np.float32)
        box = self._changed_box(m)
        if box == "all":
            self.layout_tgt.write(m)
            self._add_rect(self.fade_rects, (0, 0, m.shape[1], m.shape[0]))
        elif box:
            l, t, r, b = box
            self.layout_tgt.write(np.ascontiguousarray(m[t:b, l:r]), viewport=(l, t, r - l, b - t))
            self._add_rect(self.fade_rects, box)
        top = max(float(m.max()), -float(m.min()))
        if fade <= 0.0 or snaps is None:
            self._fade_step(1.0, land=True)
            self.layout_top, self.fade_until = top, 0.0
            return
        # landing in place takes its numbers from the copy that isn't shown: outside these boxes
        # both copies are exactly on the map already and it changes nothing
        live = self._moving()
        for b in self.pair_stale:
            self._add_rect(live, b)
        for rect in snaps:
            for L, T, R, B in live:
                part = (max(rect[0], L), max(rect[1], T), min(rect[2], R), min(rect[3], B))
                if part[2] > part[0] and part[3] > part[1]:
                    self._ease_pass(1.0, part)
                    self._add_rect(self.pair_stale, part)
                    self._add_rect(self.fade_rects, part)     # (may be a hair off the map: stays tracked)
                    self._touch(part)
        if not self.fade_until:
            self.fade_at = now
        self.fade_s, self.fade_until, self.fade_top = fade, now + self.FADE_TAIL * fade, top
        self.layout_top = max(self.layout_top, top)   # the largest depth on the way decides the reach

    def step_layout(self, now):
        """Call once per drawn frame: moves a running layer fade one step on. Returns True while
        a fade runs."""
        if not self.fade_until:
            self._poll_landed()
            return False
        if now >= self.fade_until:
            self._fade_step(1.0, land=True)
            self.layout_top, self.fade_until = self.fade_top, 0.0
            return False
        dt = now - self.fade_at
        if dt >= self.FADE_MIN_STEP:
            self.fade_at = now
            self.fade_steps += 1
            self._fade_step(1.0 - math.exp(-dt * self.FADE_RATE / self.fade_s))
        return True

    def _resize(self, name, arr, comps, dtype, twin=False):
        """twin: the new picture goes into a second texture and the two swap places, so the write
        never waits for the chip to finish drawing from the one in use (AI maps, 11
        background runs: 0.4-0.6 ms a write, against 0.6-3.1 ms into the texture in use)."""
        h, w = arr.shape[:2]
        tex = getattr(self, name)
        if twin:
            twins = self.__dict__.setdefault("_twins", {})
            other = twins.get(name)
            twins[name] = tex
            if other is None:
                other = self.ctx.texture((w, h), comps, dtype=dtype)
                other.filter = (moderngl.LINEAR, moderngl.LINEAR)
                other.repeat_x = other.repeat_y = False
            tex = other
            setattr(self, name, tex)
        if tex.size != (w, h):
            tex.release()
            tex = self.ctx.texture((w, h), comps, dtype=dtype)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            setattr(self, name, tex)
        tex.write(np.ascontiguousarray(arr))
        return tex

    def upload_ai(self, a, guide=None):
        """guide: (h, w, 3) uint8 RGB, the picture this depth map was made from (same size)."""
        self.guide_on = guide is not None
        self.ai_dirty = True
        if guide is not None:
            self._resize("guide_tex", guide, 3, "f1", twin=True)
        self._resize("ai_tex", a.astype(np.float32, copy=False), 1, "f4", twin=True)
        self.ai_touch = self.warp_all = True       # (depth changes only inside the AI's area)
        self.ai_ver = getattr(self, "ai_ver", 0) + 1

    def _same_again(self, name, m):
        """True if m holds exactly what was uploaded under this name last time (the analysis sends
        its maps after every look, changed or not: ~9 a second on a page that stands still)."""
        last = self.__dict__.setdefault("_uploaded", {})
        old = last.get(name)
        if old is not None and old.dtype == m.dtype and old.shape == m.shape and np.array_equal(old, m):
            return True
        last[name] = m.copy()
        return False

    def upload_mask(self, m):
        if self._same_again("mask", m):
            return
        kind = "f1" if m.dtype == np.uint8 else "f4"      # uint8 0/1 (exact areas) or float 0..1 (old blocks)
        if self.mask_tex.dtype != kind:
            self.mask_tex.release()
            self.mask_tex = self.ctx.texture((1, 1), 1, dtype=kind)
        self._resize("mask_tex", m * 255 if kind == "f1" else m.astype(np.float32), 1, kind)
        self.mask_ver = getattr(self, "mask_ver", 0) + 1
        self.ai_touch = self.warp_all = True       # (the mask counts only inside the AI's area)

    def upload_plain(self, m):
        if self._same_again("plain", m):
            return
        self._resize("plain_tex", m.astype(np.float32), 1, "f4")
        # the shaders read this map only for the stereo dots, and inside a drift that moves text only
        if self.dots_state[0]:
            self._touch()
        elif self.drift_state[2]:
            for rect, px in self._drift_boxes(self.drift_state):
                l, t, r, b = rect
                self._touch((l / 2.0 - 1.0, t / 2.0 - 1.0, r / 2.0 + 1.0, b / 2.0 + 1.0))

    @staticmethod
    def _f32(v):
        """The number as the graphics chip holds it (32-bit)."""
        return float(np.float32(v))

    def set_dots(self, on, opacity, plain_scale, shape, kind=0):
        """shape: (centre x, centre y, radius, extra disparity) in source px, or None."""
        f = self._f32
        state = (1.0 if on else 0.0, tuple(f(v) for v in plain_scale),
                 tuple(f(v) for v in shape) if shape else (0.0, 0.0, 0.0, 0.0), float(kind))
        sent = (state, f(opacity))
        if sent == getattr(self, "dots_sent", None):       # called every frame: nothing new, nothing sent
            return
        self.dots_sent = sent
        w = self.warp
        w["dots_on"] = state[0]
        w["dots_opacity"] = float(opacity)
        w["plain_scale"] = state[1]
        w["shape"] = state[2]
        w["shape_kind"] = float(kind)
        self.dots_opacity = float(opacity)
        self.dots_state = state

    @staticmethod
    def _drift_boxes(state):
        """The drifts of a drift_state that are on: [(rect, px)]."""
        if state is None:
            return []
        return [(r, p) for r, p in ((state[0], state[1]), (state[3], state[4]), (state[5], state[6]), (state[8], state[9]), (state[10], state[11])) if p != 0.0]

    def set_drift(self, rect, px, text_only=False, rect2=None, px2=0.0, rect3=None, px3=0.0, band3=None,
                  rect4=None, px4=0.0, rect5=None, px5=0.0):
        """Drifting page parts (drift.py): rect (l, t, r, b) in source px or None; px = extra
        disparity now, screen px, not scaled by gain. rect2/px2: the second drift (drift_sides)."""
        if rect is None or px == 0.0:
            rect, px = (0.0, 0.0, 0.0, 0.0), 0.0
        if rect2 is None or px2 == 0.0:
            rect2, px2 = (0.0, 0.0, 0.0, 0.0), 0.0
        if rect3 is None or px3 == 0.0:
            rect3, px3, band3 = (0.0, 0.0, 0.0, 0.0), 0.0, None
        if rect4 is None or px4 == 0.0:
            rect4, px4 = (0.0, 0.0, 0.0, 0.0), 0.0
        if rect5 is None or px5 == 0.0:
            rect5, px5 = (0.0, 0.0, 0.0, 0.0), 0.0
        state = (tuple(float(v) for v in rect), round(float(px), 4), 1.0 if text_only else 0.0,
                 tuple(float(v) for v in rect2), round(float(px2), 4),
                 tuple(float(v) for v in rect3), round(float(px3), 4),
                 tuple(float(v) for v in band3) if band3 else (0.0, 0.0),
                 tuple(float(v) for v in rect4), round(float(px4), 4),
                 tuple(float(v) for v in rect5), round(float(px5), 4))
        old = getattr(self, "drift_state", None)
        if state == old:
            return
        self.drift_state = state
        # (DEPTH_EASE_FS is DEPTH_FS while new AI depth glides in: it needs the drifts too)
        for prog in (self.warp, self.depth_prog, self.depth_ease_prog):
            self._set(prog, "drift_rect", state[0])
            self._set(prog, "drift_px", state[1])
            self._set(prog, "drift_text", state[2])
            self._set(prog, "drift_rect2", state[3])
            self._set(prog, "drift_px2", state[4])
            self._set(prog, "drift_rect3", state[5])
            self._set(prog, "drift_px3", state[6])
            self._set(prog, "drift_band3", state[7])
            self._set(prog, "drift_rect4", state[8])
            self._set(prog, "drift_px4", state[9])
            self._set(prog, "drift_rect5", state[10])
            self._set(prog, "drift_px5", state[11])
        # depth changed inside the old and the new box of each drift that changed, nowhere else
        for i in (0, 3, 5, 8, 10):
            if old is not None and old[i:i + 2] == state[i:i + 2] and old[2] == state[2] and old[7] == state[7]:
                continue
            for st in (old, state):
                if st is not None and st[i + 1] != 0.0:
                    l, t, r, b = st[i]
                    self._touch((l / 2.0 - 1.0, t / 2.0 - 1.0, r / 2.0 + 1.0, b / 2.0 + 1.0))

    def set_spread(self, shifts):
        """shift_spread: up to 8 (rect, px[, band]) items, rect in source px, band (lo, hi) of
        AI depth or None (words); empty = none."""
        rects = [(0.0, 0.0, 0.0, 0.0)] * 8
        pxs = [0.0] * 8
        bands = [(0.0, 0.0)] * 8
        for i, it in enumerate(list(shifts)[:8]):
            rect, px = it[0], it[1]
            band = it[2] if len(it) > 2 else None
            if rect is not None and px != 0.0:
                rects[i] = tuple(float(v) for v in rect)
                pxs[i] = round(float(px), 4)
                bands[i] = tuple(float(v) for v in band) if band else (0.0, 0.0)
        state = (tuple(rects), tuple(pxs), tuple(bands))
        old = getattr(self, "spread_state", None)
        if state == old:
            return
        self.spread_state = state
        for prog in (self.warp, self.depth_prog, self.depth_ease_prog):
            self._set(prog, "spread_on", 1.0 if any(pxs) else 0.0)
            if "spread_rect" in prog:
                prog["spread_rect"].value = list(rects)
                prog["spread_px"].value = list(pxs)
            if "spread_band" in prog:
                prog["spread_band"].value = list(bands)
        # depth changed inside the old and the new box of each slot that changed, nowhere else
        for i in range(8):
            if old is not None and old[0][i] == rects[i] and old[1][i] == pxs[i] and old[2][i] == bands[i]:
                continue
            for st in (old, state):
                if st is not None and st[1][i] != 0.0:
                    l, t, r, b = st[0][i]
                    self._touch((l / 2.0 - 1.0, t / 2.0 - 1.0, r / 2.0 + 1.0, b / 2.0 + 1.0))

    def upload_cursor(self, rgba):
        self.sprite_ver += 1
        self._resize("cursor_tex", rgba, 4, "f1")
        self.cursor_size = (rgba.shape[1], rgba.shape[0])

    def upload_flash(self, rgba):
        self.sprite_ver += 1
        self._resize("flash_tex", rgba, 4, "f1")
        self.flash_size = (rgba.shape[1], rgba.shape[0])

    def upload_eyes(self, rgba):
        self.sprite_ver += 1
        self._resize("eyes_tex", rgba, 4, "f1")
        self.eyes_size = (rgba.shape[1], rgba.shape[0])

    def upload_hud(self, rgba):
        self.sprite_ver += 1
        self._resize("hud_tex", rgba, 4, "f1")
        self.hud_size = (rgba.shape[1], rgba.shape[0])

    # ------------------------------------------------------------ drawing
    # The picture of both eyes (without pointer, HUD and lens) is kept from frame to frame
    # (scene_tex). A frame draws anew only what can look different:
    #   nothing   the desktop picture and all depth are as they were: the kept picture is copied
    #   a part    depth changed inside boxes (a drifting page part, layers on their way): the
    #             pixels that can read those boxes are drawn again, the same way as always
    #   all       a new desktop picture or a new setting. When that happens frame after frame
    #             (a video and nothing else), the picture is drawn straight to the screen, as before.
    DIRECT_AFTER = 4     # whole-picture frames in a row before drawing straight to the screen

    def set_tilt(self, px):
        """Tilt training: the right half's centre sits px output px lower than the left one's (whole
        px, so text stays sharp). 0 = level: everything is drawn as without it."""
        px = int(px)
        self.tilt_y = (-(px // 2), px - px // 2)

    def _picture_rows(self):
        """The rows that hold the picture (the rest are the black bars): (x, y, w, h), y from the bottom."""
        r0 = max(0, int(math.floor(self.ytop - 0.5)))
        r1 = min(self.H, int(math.ceil(self.ytop + self.H * self.yscale + 0.5)))
        return (0, self.H - r1, self.W, r1 - r0)

    def _scene_boxes(self, boxes, reach, most):
        """Depth changed inside boxes (map px): the parts of the output picture that can look
        different, in both eyes, as (x, y, w, h) with y from the bottom.
        Sideways a pixel reads depth at most 3 x the largest depth + 12 screen px from itself (the
        walk, the step search, the mirrored gap and the rim check of CLEAN_FS), and its tile's
        range reads `reach` map px; up and down one map row. Whole tiles, like the range map."""
        grow = max(reach, int(math.ceil(1.5 * most)) + 7)
        hw = self.W // 2
        out = []
        for l, t, r, b in boxes:
            x0 = max(0, ((l - grow) // 8) * 8)
            x1 = min(hw, -(-(r + grow) // 8) * 8)
            r0 = max(0, int(math.floor(self.ytop + ((t - 1) // 8) * 16 * self.yscale)) - 1)
            r1 = min(self.H, int(math.ceil(self.ytop + (b // 8 + 1) * 16 * self.yscale)) + 1)
            if x1 > x0 and r1 > r0:
                out.append((x0, self.H - r1, x1 - x0, r1 - r0))
                out.append((x0 + hw, self.H - r1, x1 - x0, r1 - r0))
        return out

    def _scene_pass(self, fbo, origin, boxes=None):
        """Draws the picture into fbo (already in use): its picture rows, or only inside boxes."""
        clean, view_sign, gain, ai_range, ai_rect, ai_on, mask_scale, sparse = self.scene_args
        self.ctx.disable(moderngl.BLEND)
        self.screen_tex.use(0)
        self.layout_tex.use(1)
        self.ai_tex.use(2)
        self.mask_tex.use(3)
        self.plain_tex.use(4)
        self.dot_tex.use(5)
        if clean:
            self.depth_tex.use(6)
            self.range_tex.use(7)
            c = self.clean_prog
            c["view_sign"] = float(view_sign)
            c["bgr_src"] = self.bgr_src
            c["box"] = self.box
            c["dots_on"], c["plain_scale"] = self.dots_state[0], self.dots_state[1]
            c["dots_opacity"] = self.dots_opacity
            self._set(c, "even_text", float(self.even_text))
            vao = self.clean_vao
        else:
            w = self.warp
            self._set(w, "even_text", float(self.even_text))
            w["view_sign"] = float(view_sign)
            w["gain"] = float(gain)
            w["ai_range"] = float(ai_range)
            w["ai_rect"] = tuple(float(v) for v in ai_rect)
            w["ai_on"] = 1.0 if ai_on else 0.0
            w["mask_scale"] = tuple(float(v) for v in mask_scale)
            w["sparse"] = float(sparse)          # 0..1 (soft_switch fades it)
            self._set(w, "ai_all", float(self.ai_all))
            vao = self.warp_vao
            if self.sparse_easing:                 # ai_ease_s: the same settings, eased AI depth
                we = self.warp_ease
                for name in self._warp_names:
                    we[name] = w[name].value
                self._set(we, "ease_a", 14)
                self._set(we, "ease_c", 15)
                self.ease_c[self.ease_cur].use(15)   # (15 is the ease state's own unit: free while drawing)
                vao = self.warp_ease_vao
        for x, y, w_, h_ in (boxes if boxes is not None else [self._picture_rows()]):
            fbo.scissor = (x + origin[0], y + origin[1], w_, h_)
            vao.render(moderngl.TRIANGLE_STRIP)
        fbo.scissor = None

    def _draw_kept(self, boxes=None):
        prev, vp = self.ctx.fbo, self.ctx.viewport
        self.scene_fbo.use()
        self._scene_pass(self.scene_fbo, (0, 0), boxes)
        prev.use()
        self.ctx.viewport = vp
        self.scene_ok = True

    def prepare_scene(self, view_sign, gain, ai_range, ai_rect, ai_on, mask_scale, sparse):
        """Brings the picture up to date; puts nothing on the screen yet (present_scene does).
        Returns 0: the same picture as the last frame; 1: a part was drawn anew; 2: all of it."""
        clean = bool(self.clean and not sparse)      # sparse depth sits on edges only: no surfaces to keep whole
        gain, ai_range, ai_on = float(gain), float(ai_range), bool(ai_on)
        if clean:
            got = self._update_depth(gain, ai_range, ai_rect, ai_on, mask_scale)
            self.warp_all, self.warp_rects = False, []
            key = (True, float(view_sign), self.bgr_src, self.box, self.dots_state[0], self.dots_state[1],
                   self.dots_opacity, float(self.even_text))
            reach = self.reach
            most = self._most(round(gain, 3), round(ai_range * 60.0) / 60.0, ai_on)
        else:
            eased = self._sparse_ease(ai_rect, ai_on, mask_scale)
            got = "all" if (self.warp_all or eased) else (self.warp_rects or None)
            self.warp_all, self.warp_rects = False, []
            self.depth_dirty, self.depth_rects = True, []     # the depth map is not kept up meanwhile
            key = (False, float(view_sign), gain, ai_range, tuple(float(v) for v in ai_rect), ai_on,
                   tuple(float(v) for v in mask_scale), float(sparse), float(self.ai_all),
                   float(self.even_text), self.dots_state, self.dots_opacity, self.bgr_src, self.box)
            # (a shift's step changes depth only inside its boxes, which set_drift lists, as in the clean
            # drawing: its size is not in the key, or every step would draw the whole picture)
            most = self._most(gain, ai_range, ai_on)
            most, self.sparse_most = max(most, self.sparse_most), most     # (as far as it reached before, too)
            reach = min(64, int(math.ceil(most / 2.0)) + 3)
        self.scene_args = (clean, view_sign, gain, ai_range, ai_rect, ai_on, mask_scale, sparse)
        whole = (not self.screen_same) or key != self.scene_key or got == "all"
        self.screen_same, self.scene_key = False, key
        if whole:
            self.full_streak += 1
            if self.full_streak >= self.DIRECT_AFTER:
                self.scene_direct, self.scene_ok = True, False
            else:
                self.scene_direct = False
                self._draw_kept()
            status = 2
        else:
            self.full_streak, self.scene_direct = 0, False
            if not self.scene_ok:
                if got:
                    self._draw_kept()
                    status = 2
                else:        # the screen shows this very picture (drawn straight): the kept one is
                    status = 0   # made when a frame has to be shown (present_scene)
            elif got:
                self._draw_kept(self._scene_boxes(got, reach, most))
                status = 1
            else:
                status = 0
        self.scene_stats[status] += 1
        return status

    def present_scene(self):
        """Puts the picture on the framebuffer in use (the screen): black bars, and the picture
        rows copied from the kept picture (or drawn straight, see DIRECT_AFTER)."""
        fbo, vp = self.ctx.fbo, self.ctx.viewport
        rows = self._picture_rows()
        if rows[3] < self.H:
            fbo.clear(0.0, 0.0, 0.0, 1.0)
        tilted = self.tilt_y != (0, 0)
        if self.scene_direct and not tilted:
            self._scene_pass(fbo, (vp[0], vp[1]))
            return
        if not self.scene_ok:
            self._draw_kept()
        self.ctx.disable(moderngl.BLEND)
        self.scene_tex.use(13)
        if tilted:                   # each half copied on its own, moved up or down
            hw = self.W // 2
            for i, dy in enumerate(self.tilt_y):
                self.copy_prog["origin"] = (int(vp[0]), int(vp[1]) - dy)
                y0, y1 = max(0, rows[1] - dy), min(self.H, rows[1] - dy + rows[3])
                fbo.scissor = (i * hw + vp[0], y0 + vp[1], hw, y1 - y0)
                self.copy_vao.render(moderngl.TRIANGLE_STRIP)
            fbo.scissor = None
            return
        self.copy_prog["origin"] = (int(vp[0]), int(vp[1]))
        fbo.scissor = (rows[0] + vp[0], rows[1] + vp[1], rows[2], rows[3])
        self.copy_vao.render(moderngl.TRIANGLE_STRIP)
        fbo.scissor = None

    def draw_scene(self, view_sign, gain, ai_range, ai_rect, ai_on, mask_scale, sparse):
        self.prepare_scene(view_sign, gain, ai_range, ai_rect, ai_on, mask_scale, sparse)
        self.present_scene()

    def _eye_rects(self, sx, sy, w_src, h_src, disparity, view_sign):
        """A sprite at source position (sx, sy) (top-left), size in source px, placed
        in both halves with the given disparity. Returns two output-pixel rects."""
        x_half = sx / 2.0
        wo = w_src / 2.0
        y = self.ytop + sy * self.yscale
        ho = h_src * self.yscale
        rects = []
        for left in (True, False):
            e = view_sign if left else -view_sign
            x = x_half + e * disparity / 2.0 + (0.0 if left else self.W / 2.0)
            ty = y + self.tilt_y[0 if left else 1]
            rects.append((x, ty, x + wo, ty + ho))
        return rects

    def draw_sprite(self, tex, sx, sy, w_src, h_src, disparity, view_sign, opacity=1.0):
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        tex.use(0)
        self.sprite["mode"] = 0
        self.sprite["opacity"] = float(opacity)
        for r in self._eye_rects(sx, sy, w_src, h_src, disparity, view_sign):
            self.sprite["rect"] = r
            self.sprite_vao.render(moderngl.TRIANGLE_STRIP)

    def draw_lens(self, src, caret, zoom, disparity, view_sign, opacity):
        """Typing lens: the screen area src = (x0, y0, w, h) (screen px) drawn at true width
        x zoom (each eye's half normally squeezes it to half width), just above the caret's
        line (below it if there is no room above), in both eyes with the given disparity."""
        x0, y0, sw, sh = src
        l, t, r, b = caret
        wo, ho = sw * zoom, sh * zoom
        gap = 6.0
        top = self.ytop + t * self.yscale - gap - ho
        if top < self.ytop + 2.0:
            top = self.ytop + b * self.yscale + gap
        # centred over the area it shows, kept inside one eye's half (same for both eyes,
        # so the edge clamp never changes the depth)
        cx = (x0 + sw / 2.0) / 2.0
        xl = min(max(cx - wo / 2.0, 6.0), self.W / 2.0 - 6.0 - wo)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.screen_tex.use(0)
        self.sprite["src_rect"] = (x0 / self.W, y0 / self.H, (x0 + sw) / self.W, (y0 + sh) / self.H)
        self.sprite["bgr"] = self.bgr_src
        for left in (True, False):
            e = view_sign if left else -view_sign
            # whole pixels: at zoom 1 each screen pixel lands on exactly one output pixel (sharp text)
            x = float(round(xl + e * disparity / 2.0 + (0.0 if left else self.W / 2.0)))
            ty = float(round(top)) + self.tilt_y[0 if left else 1]
            self.sprite["mode"] = 3                     # thin grey frame
            self.sprite["dot_color"] = (0.55, 0.55, 0.55)
            self.sprite["opacity"] = float(opacity)
            self.sprite["rect"] = (x - 2.0, ty - 2.0, x + wo + 2.0, ty + ho + 2.0)
            self.sprite_vao.render(moderngl.TRIANGLE_STRIP)
            self.sprite["mode"] = 2
            self.sprite["rect"] = (x, ty, x + wo, ty + ho)
            self.sprite_vao.render(moderngl.TRIANGLE_STRIP)
        self.sprite["mode"] = 0

    def draw_frame(self, opacity, rgb, thick):
        """A thin line around the picture, the same in both eyes (no depth, no hint where)."""
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.sprite["mode"] = 3
        self.sprite["opacity"] = float(opacity)
        self.sprite["dot_color"] = rgb
        w = self.W / 2.0
        for x, dy in zip((0.0, w), self.tilt_y):
            y0, y1 = self.ytop + dy, self.ytop + self.H * self.yscale + dy
            for rect in ((x, y0, x + w, y0 + thick), (x, y1 - thick, x + w, y1),
                         (x, y0 + thick, x + thick, y1 - thick), (x + w - thick, y0 + thick, x + w, y1 - thick)):
                self.sprite["rect"] = rect
                self.sprite_vao.render(moderngl.TRIANGLE_STRIP)
        self.sprite["mode"] = 0

    def draw_dot(self, sx, sy, radius, disparity, view_sign, rgb, opacity):
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.sprite["mode"] = 1
        self.sprite["opacity"] = float(opacity)
        self.sprite["dot_color"] = tuple(float(c) for c in rgb)
        ry = radius * 0.5 / self.yscale    # keep the dot round on screen
        for r in self._eye_rects(sx - radius, sy - ry, 2 * radius, 2 * ry, disparity, view_sign):
            self.sprite["rect"] = r
            self.sprite_vao.render(moderngl.TRIANGLE_STRIP)

    def read_pixels(self):
        data = self.ctx.screen.read(viewport=(0, 1, self.W, self.H), components=3)
        return np.frombuffer(data, np.uint8).reshape(self.H, self.W, 3)[::-1]
