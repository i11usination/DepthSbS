"""Old and new edge drawing against the right answer (off-screen, safe while DepthSbS runs).

Scenes are built from layers (background + front things) whose true depth is known, so the
correct picture for each eye can be drawn exactly. The app then gets only the flat picture and
a depth map, like in real use, and its two eye pictures are compared with the correct ones:
  front   pixels that belong to a front thing (should stay whole)
  back    background that the flat picture does show
  gap     background hidden in the flat picture (has to be made up)
Numbers: average error in brightness levels (0-255) in a band around the depth edges.
Scenes: page = text boxes on a page; photo = shapes cut from one photo over another, with
the exact depth map; photo-ai = the same with the depth map as coarse and soft as the AI's.

Usage: python tools/test_edges.py OUTDIR   (photos: the Windows wallpapers)"""
import ctypes
import glob
import os
import sys

import glfw
import moderngl
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs.main import save_png  # noqa: E402
from depthsbs.renderer import Renderer  # noqa: E402

W, H = 1920, 1080
GAINS = (0.4, 1.0, 1.5, 3.0)


def make_renderer():
    glfw.init()
    glfw.window_hint(glfw.VISIBLE, False)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(W, H + 1, "t", None, None)
    glfw.make_context_current(win)
    ctx = moderngl.create_context()
    r = Renderer(ctx, (W, H))
    fbo = ctx.simple_framebuffer((W, H))
    fbo.use()
    return ctx, r, fbo


def load_photo(path):
    """JPEG -> (H, W, 3) uint8, cropped to fill the screen (GDI+, no extra packages)."""
    g = ctypes.windll.gdiplus
    tok = ctypes.c_void_p()

    class In(ctypes.Structure):
        _fields_ = [("v", ctypes.c_uint32), ("cb", ctypes.c_void_p), ("a", ctypes.c_int), ("b", ctypes.c_int)]
    g.GdiplusStartup(ctypes.byref(tok), ctypes.byref(In(1, None, 0, 0)), None)
    img, bmp, gr = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    assert g.GdipLoadImageFromFile(ctypes.c_wchar_p(path), ctypes.byref(img)) == 0, path
    w, h = ctypes.c_uint(), ctypes.c_uint()
    g.GdipGetImageWidth(img, ctypes.byref(w))
    g.GdipGetImageHeight(img, ctypes.byref(h))
    k = max(W / w.value, H / h.value)
    buf = (ctypes.c_ubyte * (W * H * 4))()
    g.GdipCreateBitmapFromScan0(W, H, W * 4, 0x26200A, buf, ctypes.byref(bmp))
    g.GdipGetImageGraphicsContext(bmp, ctypes.byref(gr))
    g.GdipSetInterpolationMode(gr, 7)
    iw, ih = int(round(w.value * k)), int(round(h.value * k))
    g.GdipDrawImageRectI(gr, img, (W - iw) // 2, (H - ih) // 2, iw, ih)
    g.GdipDeleteGraphics(gr)
    out = np.frombuffer(buf, np.uint8).reshape(H, W, 4)[..., 2::-1].copy()
    g.GdipDisposeImage(img)
    g.GdipDisposeImage(bmp)
    return out


def photos(n=4):
    fs = sorted(glob.glob(r"C:\Windows\Web\**\*.jpg", recursive=True), key=lambda f: -os.path.getsize(f))
    seen, out = set(), []
    for f in fs:
        key = os.path.basename(os.path.dirname(f)), os.path.basename(f)[:5]
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out[:n]


def text_layer(rng, x0, y0, x1, y1, pad, ink, dst, alpha=None):
    """Letter-like strokes from pad px inside the box, filling whole lines."""
    for y in range(y0 + pad, y1 - pad - 14, 24):
        x = x0 + pad
        while x < x1 - pad - 10:
            w = int(rng.integers(5, 11))
            if rng.random() < 0.85 or x == x0 + pad:
                dst[y:y + 14, x:x + 2] = ink                           # stem
                dst[y + int(rng.integers(0, 12)):, :][:2, x:x + w] = ink  # bar
                if rng.random() < 0.5:
                    dst[y + 4:y + 14, x + w - 2:x + w] = ink
            x += w + 3


def blur(a, s):
    k = np.arange(-int(3 * s) - 1, int(3 * s) + 2)
    g = np.exp(-k ** 2 / (2.0 * s * s))
    g /= g.sum()
    p = len(k) // 2
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, p, "edge"), g, "valid"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, p, "edge"), g, "valid"), 1, a).astype(np.float32)


def scene_page():
    """Boxes of text, 1 to 6 levels in front of a page; letters start 6 px inside their box."""
    rng = np.random.default_rng(3)
    back = np.full((H, W, 3), 250, np.uint8)
    text_layer(rng, 0, 0, W, 90, 10, 60, back)
    layers = []
    for i in range(6):
        x0, y0 = 120 + 600 * (i % 3), 140 + 460 * (i // 3)
        pic, al = np.full((H, W, 3), 250, np.uint8), np.zeros((H, W), np.uint8)
        al[y0:y0 + 380, x0:x0 + 480] = 255
        text_layer(rng, x0, y0, x0 + 480, y0 + 380, 6, 20, pic)
        layers.append((pic, al, 0.5 * (i + 1)))
    return back, 0.0, layers


def scene_photo(a, b):
    yy, xx = np.mgrid[0:H, 0:W]
    person = ((xx - 520) / 95.0) ** 2 + ((yy - 330) / 120.0) ** 2 < 1
    person |= (((xx - 520) / 230.0) ** 2 + ((yy - 830) / 400.0) ** 2 < 1)
    thin = np.zeros((H, W), bool)
    for i in range(5):                                                  # branches / fingers, 8-40 px wide
        thin |= (np.abs(xx - 1000 - 110 * i - 0.25 * (yy - 300)) < 4 + 4 * i) & (yy > 150) & (yy < 620)
    ball = (xx - 1400) ** 2 + (yy - 820) ** 2 < 170 ** 2
    layers = [(b, (m * 255).astype(np.uint8), d) for m, d in ((ball, 0.5), (thin, 1.5), (person, 3.0))]
    return a, -3.0, layers


def flat(back, layers):
    out = back.copy()
    for pic, al, _ in layers:
        out[al > 0] = pic[al > 0]
    return out


def depth_map(back_d, layers):
    m = np.full((H, W), back_d, np.float32)
    for _, al, d in layers:
        m[al > 0] = d
    return m


class Bench:
    def __init__(self):
        self.ctx, self.r, self.fbo = make_renderer()

    def draw(self, rgb, m_half, gain, clean, ai=None, guide=None):
        r = self.r
        r.clean = clean
        r.upload_screen(np.dstack([rgb[..., ::-1], np.full((H, W), 255, np.uint8)]).tobytes())
        r.upload_layout(m_half)
        if ai is not None:
            r.upload_ai(ai, guide)
            r.upload_mask(np.ones((4, 4), np.float32))
        self.fbo.use()
        r.draw_scene(1.0, gain, 6.0, (0, 0, 1, 1), ai is not None, (1.0, 1.0), False)
        return np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1].astype(np.int16)

    def truth(self, back, back_d, layers, gain):
        """The correct pictures, and per pixel: depth, and the source x it comes from."""
        const = lambda d: np.full((H // 2, W // 2), d, np.float32)
        out = self.draw(back, const(back_d), gain, False)
        owner = np.zeros((H, W), np.int16)
        for i, (pic, al, d) in enumerate(layers):
            p = self.draw(pic, const(d), gain, False)
            a = self.draw(np.repeat(al[..., None], 3, 2), const(d), gain, False)[..., :1] > 127
            out = np.where(a, p, out)
            owner[a[..., 0]] = i + 1
        hidden = np.zeros((H, W, 3), np.uint8)                          # source pixels covered by a front thing
        for _, al, _ in layers:
            hidden[al > 0] = 255
        hid = self.draw(hidden, const(back_d), gain, False)[..., 0] > 127
        return out, owner, hid


def guide_of(rgb):
    """The picture as the model gets it (see Analyzer._run_ai)."""
    h = rgb.astype(np.uint16)
    h = (h[0::2, 0::2] + h[1::2, 0::2] + h[0::2, 1::2] + h[1::2, 1::2]) // 4
    xi, yi = np.linspace(0, W // 2 - 2, 448).astype(int), np.linspace(0, H // 2 - 2, 252).astype(int)
    return ((h[yi][:, xi] + h[yi + 1][:, xi + 1]) // 2).astype(np.uint8)


def band(owner, n):
    """Output pixels within n px (sideways) of a change of layer."""
    e = np.zeros((H, W), bool)
    e[:, 1:] = owner[:, 1:] != owner[:, :-1]
    out = e.copy()
    for k in range(1, n + 1):
        out[:, k:] |= e[:, :-k]
        out[:, :-k] |= e[:, k:]
    return out


def score(got, want, owner, hid, n):
    b = band(owner, n)
    b[:270] = b[810:] = False                                           # black bars
    err = np.abs(got - want).mean(axis=2)
    f = lambda m: float(err[m].mean()) if m.any() else 0.0
    return f(b & (owner > 0)), f(b & (owner == 0) & ~hid), f(b & (owner == 0) & hid), f(b)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    b = Bench()
    print("GPU:", b.ctx.info["GL_RENDERER"])
    ph = [load_photo(f) for f in photos(4)]
    scenes = [("page", scene_page(), False)]
    for i in range(0, len(ph) - 1, 2):
        sc = scene_photo(ph[i], ph[i + 1])
        scenes += [("photo%d" % (i // 2 + 1), sc, False), ("photo%d-ai" % (i // 2 + 1), sc, True)]
    print("%-10s %5s | %-31s | %-31s" % ("", "", "old: front  back   gap   all", "new: front  back   gap   all"))
    for name, (back, bd, layers), soft in scenes:
        rgb = flat(back, layers)
        m = depth_map(bd, layers)
        half = m[::2, ::2]
        for g in GAINS:
            want, owner, hid = b.truth(back, bd, layers, g)
            res = []
            for clean in (False, True):
                if soft:                                                # 448x252 like the model, edges soft
                    ai = blur(m[2::4, 2::4][:, :][np.ix_(np.linspace(0, H // 4 - 1, 252).astype(int),
                                                        np.linspace(0, W // 4 - 1, 448).astype(int))], 0.9) / 6.0 + 0.5
                    got = b.draw(rgb, np.zeros((H // 2, W // 2), np.float32), g, clean, ai, guide_of(rgb) if clean else None)
                else:
                    got = b.draw(rgb, half, g, clean)
                res.append(score(got, want, owner, hid, int(6 * g / 2) + 6))
                if g in (1.5, 3.0):
                    save_png(os.path.join(out, "%s_x%g_%s.png" % (name, g, "new" if clean else "old")),
                             got.astype(np.uint8))
            if g in (1.5, 3.0):
                save_png(os.path.join(out, "%s_x%g_true.png" % (name, g)), want.astype(np.uint8))
            print("%-10s x%-4g |     %6.1f %6.1f %6.1f %6.1f |     %6.1f %6.1f %6.1f %6.1f" % ((name, g) + res[0] + res[1]),
                  flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
