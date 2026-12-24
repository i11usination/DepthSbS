"""Zero-copy screen capture: Desktop Duplication -> Direct3D 11 texture -> OpenGL texture.

The captured screen never leaves the GPU. Each new desktop frame is copied GPU-to-GPU
into a texture that OpenGL shares with Direct3D through the WGL_NV_DX_interop2 extension
(supported by Intel, NVIDIA and AMD drivers). This replaces the old path
(GPU -> CPU copy in dxcam, about 16 ms, then CPU -> GPU upload, about 6 ms per frame).

Three shared textures take turns: a new frame goes into the one OpenGL used longest
ago, so handing it back to Direct3D never waits for drawing still in progress.

Needs the OpenGL context to be current and to run on the same GPU as the display
(e.g. an integrated Intel GPU). If anything is missing, `GpuCapture(...)` raises and
the caller falls back to the CPU path.

COM note: dxcam's own release() calls Release() and then lets comtypes release the same
pointer again (a crash at exit). Here pointers are only ever dropped, never released by hand.
"""
import collections
import ctypes
import os
import time
from ctypes import wintypes

GL_TEXTURE_2D = 0x0DE1
WGL_ACCESS_READ_ONLY_NV = 0x0000
D3D11_BIND_SHADER_RESOURCE = 0x8
D3D11_BIND_RENDER_TARGET = 0x20
N_TEX = 3

_gl = ctypes.WinDLL("opengl32")
_gl.wglGetProcAddress.restype = ctypes.c_void_p
_gl.wglGetProcAddress.argtypes = [ctypes.c_char_p]
_gl.wglGetCurrentDC.restype = wintypes.HDC


def _wgl(name, restype, *argtypes):
    p = _gl.wglGetProcAddress(name.encode())
    if not p:
        raise RuntimeError("OpenGL driver lacks %s" % name)
    return ctypes.WINFUNCTYPE(restype, *argtypes)(p)


def interop_supported():
    try:
        get = _wgl("wglGetExtensionsStringARB", ctypes.c_char_p, wintypes.HDC)
        ext = (get(_gl.wglGetCurrentDC()) or b"").decode()
        return "WGL_NV_DX_interop2" in ext
    except Exception:
        return False


def _primary_output():
    """dxcam's device list and the primary monitor's output (device 0 drives the display)."""
    import dxcam
    factory = getattr(dxcam, "__factory")   # dxcam's single factory instance (a second one is refused)
    dev_idx = 0
    outs = factory.outputs[dev_idx]
    for i, out in enumerate(outs):
        meta = factory.output_metadata.get(out.devicename)
        if meta and meta[1]:
            return factory.devices[dev_idx], out
    return factory.devices[dev_idx], outs[0]


def _vcall(obj, index, restype, *argtypes):
    """A COM method by its vtable slot (comtypes' definitions in dxcam leave some without arguments)."""
    p = ctypes.cast(obj, ctypes.c_void_p).value
    vtbl = ctypes.cast(p, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    f = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])
    return lambda *a: f(p, *a)


class _InfoProxy:
    """Stands in for dxcam's duplicator so the frame info of each AcquireNextFrame is kept."""
    def __init__(self, real, timeout_ms=None):
        self.real = real
        self.info = None
        self.timeout_ms = timeout_ms   # set: wait up to this long for a frame (GIL released) instead of 0

    def AcquireNextFrame(self, timeout, pinfo, pres):
        r = self.real.AcquireNextFrame(timeout if self.timeout_ms is None else self.timeout_ms, pinfo, pres)
        self.info = pinfo._obj
        return r

    def __getattr__(self, name):
        return getattr(self.real, name)


class GpuCapture:
    def __init__(self, ctx):
        import moderngl
        from dxcam._libs.d3d11 import (D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
                                       DXGI_FORMAT_B8G8R8A8_UNORM, ID3D11Resource, ID3D11Texture2D)
        from dxcam.core.dxgi_duplicator import DXGIDuplicator
        if not interop_supported():
            raise RuntimeError("WGL_NV_DX_interop2 not available")
        self.ctx = ctx
        self.dev, out = _primary_output()
        out.update_desc()
        self.W, self.H = out.resolution
        self.dup = DXGIDuplicator(output=out, device=self.dev)
        self._ID3D11Resource = ID3D11Resource

        self._open = _wgl("wglDXOpenDeviceNV", wintypes.HANDLE, ctypes.c_void_p)
        self._close = _wgl("wglDXCloseDeviceNV", wintypes.BOOL, wintypes.HANDLE)
        self._register = _wgl("wglDXRegisterObjectNV", wintypes.HANDLE, wintypes.HANDLE, ctypes.c_void_p,
                              ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
        self._unregister = _wgl("wglDXUnregisterObjectNV", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)
        self._lock = _wgl("wglDXLockObjectsNV", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                          ctypes.POINTER(wintypes.HANDLE))
        self._unlock = _wgl("wglDXUnlockObjectsNV", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                            ctypes.POINTER(wintypes.HANDLE))
        self.h_dev = self._open(ctypes.cast(self.dev.device, ctypes.c_void_p))
        if not self.h_dev:
            raise RuntimeError("wglDXOpenDeviceNV failed")

        desc = D3D11_TEXTURE2D_DESC()
        desc.Width, desc.Height = self.W, self.H
        desc.MipLevels = desc.ArraySize = 1
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM
        desc.SampleDesc.Count, desc.SampleDesc.Quality = 1, 0
        desc.Usage = D3D11_USAGE_DEFAULT
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET
        desc.CPUAccessFlags = desc.MiscFlags = 0
        self.slots = []   # (d3d texture, its ID3D11Resource, gl name, interop handle array, moderngl texture)
        for _ in range(N_TEX):
            tex = ctypes.POINTER(ID3D11Texture2D)()
            self.dev.device.CreateTexture2D(ctypes.byref(desc), None, ctypes.byref(tex))
            name = ctypes.c_uint(0)
            _gl.glGenTextures(1, ctypes.byref(name))
            h = self._register(self.h_dev, ctypes.cast(tex, ctypes.c_void_p), name.value,
                               GL_TEXTURE_2D, WGL_ACCESS_READ_ONLY_NV)
            if not h:
                raise RuntimeError("wglDXRegisterObjectNV failed (error %d)" % ctypes.GetLastError())
            objs = (wintypes.HANDLE * 1)(h)
            if not self._lock(self.h_dev, 1, objs):
                raise RuntimeError("wglDXLockObjectsNV failed")
            mt = ctx.external_texture(name.value, (self.W, self.H), 4, 0, "f1")
            mt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            mt.repeat_x = mt.repeat_y = False
            self.slots.append([tex, tex.QueryInterface(ID3D11Resource), name.value, objs, mt, True])
        self.cur = 0
        self.pending = None   # slot holding a frame copied last call, locked for OpenGL next call
        self.latest_frame_ticks = None
        self.skip_pointer = False   # setting capture_skip_pointer
        self.stats = bool(os.environ.get("DEPTHSBS_CAPSTATS"))
        self._rects = (wintypes.RECT * 512)()
        self._proxy = None
        self.timing = collections.defaultdict(float)   # seconds per step, summed (for the log)

    @property
    def texture(self):
        """The moderngl texture holding the newest frame (changes after each new frame)."""
        return self.slots[self.cur][4]

    def _change(self):
        """How much of the picture this frame changed, from Windows' own list of changed areas:
        (changed rects, moved rects, changed share of the screen), or None if unknown."""
        dup = self.dup
        if not isinstance(dup.duplicator, _InfoProxy):        # (dxcam makes a new one after mode changes)
            self._proxy = _InfoProxy(dup.duplicator)
            dup.duplicator = self._proxy
            self._dirty = _vcall(self._proxy.real, 9, ctypes.c_long, wintypes.UINT, ctypes.c_void_p,
                                 ctypes.POINTER(wintypes.UINT))
            self._moves = _vcall(self._proxy.real, 10, ctypes.c_long, wintypes.UINT, ctypes.c_void_p,
                                 ctypes.POINTER(wintypes.UINT))
            return None
        info = self._proxy.info
        if info is None:
            return None
        if info.TotalMetadataBufferSize == 0:
            return (0, 0, 0.0)
        need = wintypes.UINT(0)
        if self._moves(ctypes.sizeof(self._rects), ctypes.addressof(self._rects), ctypes.byref(need)) != 0:
            return None
        n_move = need.value // 24
        if self._dirty(ctypes.sizeof(self._rects), ctypes.addressof(self._rects), ctypes.byref(need)) != 0:
            return None
        n = need.value // ctypes.sizeof(wintypes.RECT)
        area = sum((r.right - r.left) * (r.bottom - r.top) for r in self._rects[:n])
        return (n, n_move, area / float(self.W * self.H))

    def grab(self):
        """Copy the newest desktop frame into the next shared texture, GPU to GPU; it is
        handed to OpenGL on the following call (one frame later, so nothing waits).
        Returns True if a new frame became available (then `texture` points at it). Raises
        RuntimeError if capture was lost (screen mode change, secure desktop); the caller
        then makes a new GpuCapture."""
        t = self.timing
        t0 = time.perf_counter()
        ready = False
        if self.pending is not None:
            # the copy started last frame has finished on the GPU by now, so locking is cheap
            slot = self.slots[self.pending]
            if self._lock(self.h_dev, 1, slot[3]):
                slot[5] = True
                self.cur = self.pending
                ready = True
            self.pending = None
        t1 = time.perf_counter()
        t["lock"] += t1 - t0
        if not self.dup.update_frame():
            raise RuntimeError("desktop duplication lost")
        t2 = time.perf_counter()
        t["acquire"] += t2 - t1
        if not self.dup.updated:
            return ready
        if self.stats:    # DEPTHSBS_CAPSTATS=1: how much of the screen Windows says changed
            ch = self._change()
            if self.stats and ch is not None:
                t["stat_known_per_1000"] += 1
                t["stat_nochange_per_1000"] += ch[0] == 0 and ch[1] == 0
                t["stat_moves_per_1000"] += ch[1] > 0
                t["stat_area_permille"] += ch[2]
                t["stat_full_per_1000"] += ch[2] > 0.95
        if self.skip_pointer and self.dup.accumulated_frames == 0:
            # only the mouse pointer moved (it is not part of the captured picture; the overlay
            # draws its own): same picture, so no copy, no lock and no new frame downstream
            t["pointer_only_per_1000"] += 1
            self.dup.release_frame()
            return ready
        nxt = (self.cur + 1) % N_TEX
        slot = self.slots[nxt]
        try:
            if slot[5]:
                self._unlock(self.h_dev, 1, slot[3])
                slot[5] = False
            t3 = time.perf_counter()
            t["unlock"] += t3 - t2
            src = self.dup.texture.QueryInterface(self._ID3D11Resource)
            self.dev.im_context.CopyResource(slot[1], src)
            del src
            self.dev.im_context.Flush()
            self.latest_frame_ticks = self.dup.latest_frame_ticks
            self.pending = nxt
        finally:
            t4 = time.perf_counter()
            self.dup.release_frame()
            t["release"] += time.perf_counter() - t4
        t["copy"] += t4 - t3
        t["frames"] += 1
        return ready

    def close(self):
        try:
            self.dup.release_frame()
        except Exception:
            pass
        for slot in self.slots:
            try:
                if slot[5]:
                    self._unlock(self.h_dev, 1, slot[3])
                self._unregister(self.h_dev, slot[3][0])
                _gl.glDeleteTextures(1, ctypes.byref(ctypes.c_uint(slot[2])))
            except Exception:
                pass
        try:
            self._close(self.h_dev)
        except Exception:
            pass
        self.slots = []
        self._proxy = None   # (holds the duplication too: Windows allows one per screen)
        self.dup = None   # dropped, not released by hand (see COM note above)


# Setting skip_same. Every time the overlay shows a frame, Windows hands the capture
# a "new" desktop frame, although the overlay is not in it: 9 of 10 captured frames were exact
# repeats, each copied, locked and drawn again. Here two captured frames are compared on the
# graphics chip, every colour value of every pixel; `discard` leaves nothing to count when they
# are equal. (One pass over all of it, ~0.9 ms on the Intel chip: most frames tested are repeats,
# where a quick look at a sample first would only add a second wait for the answer.)
SAME_VS = """
#version 330
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""
SAME_FS = """
#version 330
uniform sampler2D a;
uniform sampler2D b;
out vec4 c;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    if (texelFetch(a, p, 0).rgb == texelFetch(b, p, 0).rgb) discard;
    c = vec4(1.0);
}
"""


#  (video playing, the chip busy): the answer took 6-12 ms, not 0.9 ms, and
# while the capture thread waited for it through moderngl it kept Python's lock (measured: another
# thread ran 9 times slower) and one processor core fully busy (70 of 71 ms). 19% of that run the
# drawing thread could not run: more hitches than before skip_same. So:
#  - the answer is asked for directly (ctypes: Python's lock is free meanwhile) about once a
#    millisecond, sleeping in between (the core stays free);
#  - while every frame differs from the one before (video, scrolling) the test is given up: it is
#    made SAME_PROBE_S apart only and taken up again after SAME_BACK such tests in a row found equal
#    pictures. A frame that is not tested is handed over, as before skip_same.
SAME_GIVE_UP = 6          # tests in a row that found a difference
SAME_PROBE_S = 0.2
SAME_BACK = 3
SAME_OLD_WAIT = os.environ.get("DEPTHSBS_SAME_OLD") == "1"      # for back-to-back measurements only
SAME_BOTH = os.environ.get("DEPTHSBS_SAME_BOTH") == "1"         # check: every answer is asked for both ways


def _raw_query(glfw):
    """Occlusion-query calls made directly; None if unavailable (then moderngl's are used)."""
    try:
        u = ctypes.c_uint
        f = {}
        for name, args in (("glGenQueries", (ctypes.c_int, ctypes.POINTER(u))), ("glBeginQuery", (u, u)),
                           ("glEndQuery", (u,)), ("glGetQueryObjectuiv", (u, u, ctypes.POINTER(u))),
                           ("glFlush", ())):
            ptr = glfw.get_proc_address(name)
            if not ptr:
                return None
            f[name] = ctypes.WINFUNCTYPE(None, *args)(ptr)
        qid = u(0)
        f["glGenQueries"](1, ctypes.byref(qid))
        f["id"] = qid.value
        return f if qid.value else None
    except Exception:
        return None


def make_same_test(mg, moderngl, size, tex_of, glfw=None):
    """Returns same(i, j): are the pictures i and j (tex_of(i) gives the texture) exactly equal?
    Made and called on the thread that owns the OpenGL context mg. Waits for the answer (~1 ms on
    an idle chip, 6-12 ms on a busy one); with glfw given, without holding Python's lock."""
    import numpy as np
    raw = _raw_query(glfw) if glfw is not None and not SAME_OLD_WAIT else None
    ANY, AVAILABLE, RESULT = 0x8C2F, 0x8867, 0x8866      # GL_ANY_SAMPLES_PASSED, GL_QUERY_RESULT(_AVAILABLE)
    W, H = size
    quad = mg.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
    prog = mg.program(vertex_shader=SAME_VS, fragment_shader=SAME_FS)
    vao = mg.vertex_array(prog, [(quad, "2f", "pos")])
    prog["a"], prog["b"] = 0, 1
    fbo = mg.framebuffer([mg.renderbuffer((W, H), 1)])
    q = mg.query(samples=True)

    def same(i, j):
        fbo.use()
        tex_of(i).use(0)
        tex_of(j).use(1)
        if raw is None:
            with q:
                vao.render(moderngl.TRIANGLE_STRIP)
            return not q.samples
        raw["glBeginQuery"](ANY, raw["id"])
        vao.render(moderngl.TRIANGLE_STRIP)
        raw["glEndQuery"](ANY)
        raw["glFlush"]()
        out = ctypes.c_uint(0)
        t_end = time.perf_counter() + 0.25
        while True:
            raw["glGetQueryObjectuiv"](raw["id"], AVAILABLE, ctypes.byref(out))
            if out.value or time.perf_counter() > t_end:
                break
            time.sleep(0.0005)
        raw["glGetQueryObjectuiv"](raw["id"], RESULT, ctypes.byref(out))    # (waits if it still isn't there)
        if SAME_BOTH:
            with q:
                vao.render(moderngl.TRIANGLE_STRIP)
            same.both[0] += 1
            same.both[1] += (not q.samples) != (not out.value)
            same.both[2] += not out.value
        return not out.value
    same.direct = raw is not None
    same.both = [0, 0, 0]        # answers checked both ways, of them disagreeing, of them "equal"
    return same


class ThreadedCapture:
    """Setting capture_thread: the same zero-copy capture, run on its own thread with
    its own hidden OpenGL context that shares textures with the drawing context.

    On an integrated graphics chip the interop lock that hands a copied frame to OpenGL took ~6 ms of every
    ~14 ms frame (it waits inside the driver, not for the copy). Here that wait happens on the
    capture thread; the drawing thread only picks up the newest finished frame (~0.1 ms).
    Same pictures, no added delay: a frame is handed over as soon as it is locked.

    Slots: the frame being drawn (`using`), the newest one handed over but not yet picked up
    (`pub`) and a free one the next copy goes into. Before a slot is reused, the capture thread
    waits on a fence the drawing thread set at the start of its latest frame, so no picture is
    overwritten while the GPU may still draw from it."""

    def __init__(self, ctx, share_win):
        import glfw
        import threading
        import moderngl
        self.ctx = ctx
        glfw.default_window_hints()
        for k, v in ((glfw.VISIBLE, False), (glfw.FOCUSED, False), (glfw.FOCUS_ON_SHOW, False),
                     (glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3),
                     (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)):
            glfw.window_hint(k, v)
        self.win = glfw.create_window(16, 16, "DepthSbS capture", None, share_win)
        glfw.default_window_hints()
        if not self.win:
            raise RuntimeError("no shared context for the capture thread")
        g = glfw.get_proc_address
        W = ctypes.WINFUNCTYPE
        self._fence = W(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint)(g("glFenceSync"))
        self._wait = W(None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64)(g("glWaitSync"))
        self._cwait = W(ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64)(g("glClientWaitSync"))
        self._delete = W(None, ctypes.c_void_p)(g("glDeleteSync"))
        self._flush = W(None)(g("glFlush"))
        self.lock = threading.Lock()
        self.skip_pointer = False
        self.skip_same = False               # setting skip_same: a frame equal to the last one is not handed over
        self.can_compare = False             # the equal-frame test could be set up
        self.give_up = True                  # (see SAME_GIVE_UP; tests switch it off to check the dropping alone)
        self.seen_at = time.perf_counter()   # when Windows last delivered a desktop frame (equal ones too)
        self.last = None                     # slot of the newest frame handed over
        self.latest_frame_ticks = None
        self.timing = collections.defaultdict(float)
        self.using, self.pub, self.done = None, None, []    # done: drawing-thread fences, oldest first
        self.err, self.stop = None, False
        self.cap = None
        ready = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(ready, glfw, moderngl), daemon=True,
                                       name="capture")
        self.thread.start()
        ready.wait(10)
        if self.cap is None:
            self.close()
            raise RuntimeError(self.err or "capture thread did not start")
        self.W, self.H = self.cap.W, self.cap.H
        self.texs = []
        for s in self.cap.slots:
            t = ctx.external_texture(s[2], (self.W, self.H), 4, 0, "f1")
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            self.texs.append(t)
        self.cur = 0

    @property
    def texture(self):
        return self.texs[self.cur]

    def grab(self):
        """Drawing thread, once a frame: True if a newer frame is now in `texture`."""
        if self.err:
            raise RuntimeError(self.err)
        f = self._fence(0x9117, 0)             # everything drawn so far (earlier frames' slots)
        self._flush()
        with self.lock:
            self.done.append(f)
            pub, self.pub = self.pub, None
            if pub is not None:
                self.using = pub[0]
        if pub is None:
            return False
        self._wait(pub[1], 0, 0xFFFFFFFFFFFFFFFF)   # the GPU waits for the lock, this thread doesn't
        self._delete(pub[1])
        self.cur = pub[0]
        return True

    def _run(self, ready, glfw, moderngl):
        try:
            glfw.make_context_current(self.win)
            mg = moderngl.create_context()
            c = GpuCapture(mg)
            c.dup.duplicator = c._proxy = _InfoProxy(c.dup.duplicator, timeout_ms=16)   # sleep until a frame comes
            self.timing = c.timing
            self.cap = c
        except Exception as e:
            self.err = "capture thread: %r" % (e,)
            ready.set()
            return
        same = None
        try:
            same = make_same_test(mg, moderngl, (c.W, c.H), lambda i: c.slots[i][4], glfw)
            self.can_compare = True
            self.timing["compare_direct"] = 1.0 if same.direct else 0.0
        except Exception as e:               # no test: every frame is handed over, as before
            self.timing["compare_unavailable"] = 1.0
        ready.set()
        t = c.timing
        differ_run, probe_at, equal_probes = 0, 0.0, 0       # (see SAME_GIVE_UP)
        try:
            while not self.stop:
                t0 = time.perf_counter()
                if not c.dup.update_frame():
                    raise RuntimeError("desktop duplication lost")
                if not c.dup.updated:
                    self._trim(keep=1)
                    if time.perf_counter() - t0 < 0.001:
                        time.sleep(0.002)       # (returned at once, e.g. no desktop: don't spin)
                    continue
                self.seen_at = time.perf_counter()
                if self.skip_pointer and c.dup.accumulated_frames == 0:
                    t["pointer_only_per_1000"] += 1
                    c.dup.release_frame()
                    continue
                with self.lock:
                    busy = {self.using, self.pub[0] if self.pub else None}
                    newest = self.done[-1] if self.done else None
                k = next(i for i in range(len(c.slots)) if i not in busy)
                if newest is not None:          # the GPU is done with every earlier frame's drawing
                    self._cwait(newest, 0, 100_000_000)
                self._trim(keep=1)
                slot = c.slots[k]
                t1 = time.perf_counter()
                if slot[5]:
                    c._unlock(c.h_dev, 1, slot[3])
                    slot[5] = False
                t2 = time.perf_counter()
                src = c.dup.texture.QueryInterface(c._ID3D11Resource)
                c.dev.im_context.CopyResource(slot[1], src)
                del src
                c.dev.im_context.Flush()
                c.dup.release_frame()
                t3 = time.perf_counter()
                cpu3 = time.thread_time()
                if not c._lock(c.h_dev, 1, slot[3]):
                    continue
                slot[5] = True
                t_lk = time.perf_counter()
                t["lock_busy"] += time.thread_time() - cpu3      # processor time this thread used while it waited
                given_up = differ_run >= SAME_GIVE_UP and self.give_up and not SAME_OLD_WAIT
                if (self.skip_same and same is not None and self.last is not None and self.last != k
                        and (not given_up or t_lk >= probe_at)):
                    # the newest frame handed over is still in its slot (in use or waiting): an
                    # exact repeat of it is dropped here, and its slot is free for the next copy
                    t5 = time.perf_counter()
                    equal = same(k, self.last)
                    t["compare"] += time.perf_counter() - t5
                    t["compares"] += 1
                    if SAME_BOTH:
                        t["both_ways"], t["both_ways_disagree"], t["both_ways_equal"] = same.both
                    if given_up:                    # one of the few tests made while given up
                        probe_at = t_lk + SAME_PROBE_S
                        equal_probes = equal_probes + 1 if equal else 0
                        if equal_probes >= SAME_BACK:
                            differ_run = 0
                    elif equal:
                        differ_run = 0
                    else:
                        differ_run += 1
                        if differ_run >= SAME_GIVE_UP:
                            probe_at, equal_probes = t_lk + SAME_PROBE_S, 0
                            t["given_up"] += 1
                    if equal:
                        t["same_per_1000"] += 1
                        t["acquire"] += t1 - t0
                        t["unlock"] += t2 - t1
                        t["copy"] += t3 - t2
                        t["lock"] += t_lk - t3
                        continue
                f = self._fence(0x9117, 0)
                self._flush()
                t4 = time.perf_counter()
                with self.lock:
                    old, self.pub = self.pub, (k, f)
                self.last = k
                if old is not None:
                    self._delete(old[1])        # never picked up: a newer frame replaced it
                t["acquire"] += t1 - t0
                t["unlock"] += t2 - t1
                t["copy"] += t3 - t2
                t["lock"] += t_lk - t3
                t["frames"] += 1
        except Exception as e:
            self.err = "capture thread: %r" % (e,)
        finally:
            try:
                c.close()
            except Exception:
                pass

    def _trim(self, keep):
        """Deletes the drawing thread's older fences (only this thread deletes them)."""
        with self.lock:
            old, self.done = self.done[:-keep], self.done[-keep:]
        for f in old:
            self._delete(f)

    def close(self):
        import glfw
        self.stop = True
        if getattr(self, "thread", None) is not None:
            self.thread.join(2.0)
        self.cap = None
        with self.lock:
            fences = self.done + ([self.pub[1]] if self.pub else [])
            self.done, self.pub = [], None
        for f in fences:
            try:
                self._delete(f)
            except Exception:
                pass
        if getattr(self, "win", None):
            glfw.destroy_window(self.win)
            self.win = None
