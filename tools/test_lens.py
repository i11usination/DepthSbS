"""Off-screen check of the typing lens (hidden window; safe while DepthSbS runs).
1. LensView: the strip stays put while typing along a line, re-centres near its edge and
   on a new line, fades in and out.
2. Rendering: a synthetic page with a text line; the lens must show that line at true
   width (pixel-exact at zoom 1) above it in both eyes, with the requested disparity.
3. Caret finder on whatever window is in front right now (read-only).
Usage: python tools/test_lens.py out.png"""
import os
import sys

import glfw
import moderngl
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depthsbs.main import save_png  # noqa: E402
from depthsbs.renderer import Renderer  # noqa: E402
from depthsbs.typing_lens import LensView, _Msaa, find_caret  # noqa: E402

W, H = 1920, 1080
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS" if cond else "FAIL"), name, info)


# ---- 1. placement
lv = LensView((W, H))
v = None
for _ in range(20):
    v = lv.update((400, 500, 401, 520), True, 1 / 72, 900, 1.0)
check("fades in", v is not None and v[2] > 0.9, v and round(v[2], 2))
x0 = v[0][0]
v = lv.update((460, 500, 461, 520), True, 1 / 72, 900, 1.0)
check("typing along the line: strip stays put", v[0][0] == x0, (x0, v[0][0]))
v = lv.update((400 + 0.9 * 900, 500, 401 + 0.9 * 900, 520), True, 1 / 72, 900, 1.0)
check("near right edge: re-centres", v[0][0] > x0, (x0, v[0][0]))
v = lv.update((300, 540, 301, 560), True, 1 / 72, 900, 1.0)
check("new line: re-centres", abs(v[0][0] - (300 - 270)) < 1, v[0][0])
for _ in range(60):
    v = lv.update(None, True, 1 / 72, 900, 1.0)
check("fades out after typing stops", v is None)
v = lv.update((1900, 1060, 1901, 1078), True, 1.0, 900, 1.5)
check("zoom 1.5 strip fits one eye's half", v[0][2] * 1.5 <= W / 2 - 24, v[0][2])
check("source stays on screen", v[0][0] + v[0][2] <= W and v[0][1] + v[0][3] <= H, v[0])

# ---- 2. rendering
rng = np.random.default_rng(3)
img = np.full((H, W, 3), 250, np.uint8)
line_y0, line_y1 = 600, 620
img[line_y0:line_y1, 200:1700] = (rng.random((20, 1500, 1)) > 0.6) * 255  # "text": black/white specks
img[line_y0:line_y1, 200:1700] = 255 - img[line_y0:line_y1, 200:1700]
bgra = np.dstack([img[..., ::-1], np.full((H, W), 255, np.uint8)])
glfw.init()
glfw.window_hint(glfw.VISIBLE, False)
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
win = glfw.create_window(W, H + 1, "t", None, None)
glfw.make_context_current(win)
ctx = moderngl.create_context()
r = Renderer(ctx, (W, H))
r.set_keep_ratio(False)
r.upload_screen(bgra.tobytes())
fbo = ctx.simple_framebuffer((W, H))
fbo.use()
r.draw_scene(1.0, 1.0, 0.0, (0, 0, 1, 1), False, (1.0, 1.0), False)
caret = (700, line_y0, 701, line_y1)
lv = LensView((W, H))
for _ in range(30):
    v = lv.update(caret, True, 1 / 72, 900, 1.0)
src, c, alpha = v
before = np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1].copy()
disp = 6.0
r.draw_lens(src, c, 1.0, disp, 1.0, 1.0)
out = np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1]
save_png(sys.argv[1] if len(sys.argv) > 1 else "lens.png", out)
x0, y0, sw, sh = (int(a) for a in src)
want = img[y0:y0 + sh, x0:x0 + sw]
# where did the strip land? search rows above the line in the left eye for an exact match
top = int(round(line_y0 - 6 - sh))
found = None
for xl in range(0, W // 2 - sw + 1):
    if np.array_equal(out[top:top + sh, xl:xl + 8], want[:, :8]) and np.array_equal(out[top:top + sh, xl:xl + sw], want):
        found = xl
        break
check("left eye: line shown pixel-exact at true width, above the line", found is not None, found)
if found is not None:
    fr = None
    for xr in range(W // 2, W - sw + 1):
        if np.array_equal(out[top:top + sh, xr:xr + sw], want):
            fr = xr
            break
    shift = (found + W // 2) - fr if fr is not None else None
    check("right eye too, shifted by the disparity (6 px)", fr is not None and abs(shift - disp) <= 1, shift)
check("the typed line itself is not covered", np.array_equal(out[line_y0:line_y1], before[line_y0:line_y1]))

# ---- 3. caret finder (read-only, whatever is in front now)
c, how = find_caret(_Msaa(), None)
print("INFO caret in the window in front right now:", c, "via", how)
print("ALL PASS" if ok else "SOME FAILED")
