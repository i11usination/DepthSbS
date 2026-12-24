"""Audio devices (WASAPI shared mode only; never changes Windows settings)."""
import threading

import numpy as np
import sounddevice as sd


def wasapi_index():
    for i, h in enumerate(sd.query_hostapis()):
        if "WASAPI" in h["name"]:
            return i
    raise RuntimeError("Windows WASAPI audio not found")


def refresh():
    """Read Windows' device list again: the sound library reads it once, when it starts. Every open stream
    ends with this, so not while another part of the program plays."""
    if Player.count:
        return
    try:
        sd._terminate()
    except Exception:
        pass
    sd._initialize()


def outputs(include_cable=False):
    """[(index, name, samplerate)] of usable WASAPI outputs (no hands-free headset mode)."""
    api = wasapi_index()
    res = []
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] != api or d["max_output_channels"] < 2:
            continue
        n = d["name"]
        if "Hands-Free" in n:
            continue
        if not include_cable and "CABLE" in n.upper():
            continue
        res.append((i, n, int(d["default_samplerate"])))
    return res


def default_output():
    api = sd.query_hostapis(wasapi_index())
    return api["default_output_device"]


def find_cable_input():
    """The VB-CABLE recording side ('CABLE Output'), WASAPI. None if not installed."""
    api = wasapi_index()
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d["max_input_channels"] >= 2 and "CABLE OUTPUT" in d["name"].upper():
            return i, d["name"]
    return None


def is_bluetooth(name):
    n = name.lower()
    return any(k in n for k in ("bluetooth", "buds", "airpods", "bt ", "wh-", "wf-", "stereo)"))


class Player:
    """Keeps one output stream open (plays silence between sounds) so Bluetooth
    earbuds never fade in or clip the start of a test sound."""
    count = 0                                      # how many are open

    def __init__(self, device, fs):
        self.fs = fs
        self.lock = threading.Lock()
        self.buf, self.pos = None, 0
        self.stream = sd.OutputStream(device=device, samplerate=fs, channels=2, dtype="float32",
                                      latency="low", callback=self._cb)
        self.stream.start()
        self.open = True
        Player.count += 1

    def _cb(self, out, frames, t, status):
        with self.lock:
            if self.buf is None:
                out.fill(0)
                return
            n = min(frames, len(self.buf) - self.pos)
            out[:n] = self.buf[self.pos:self.pos + n]
            out[n:] = 0
            self.pos += n
            if self.pos >= len(self.buf):
                self.buf = None

    def play(self, audio):
        with self.lock:
            self.buf, self.pos = np.ascontiguousarray(audio, dtype=np.float32), 0

    def stop(self):
        with self.lock:
            self.buf = None

    def busy(self):
        with self.lock:
            return self.buf is not None

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        if self.open:
            self.open = False
            Player.count -= 1


class Ring:
    """Stereo ring buffer between the processing thread and the output callback."""

    def __init__(self, cap):
        self.buf = np.zeros((cap, 2), np.float32)
        self.cap, self.r, self.w = cap, 0, 0
        self.lock = threading.Lock()

    def fill(self):
        return self.w - self.r

    def write(self, x):
        with self.lock:
            n = len(x)
            if self.w - self.r + n > self.cap:          # overflow: drop oldest
                self.r = self.w + n - self.cap
            i = self.w % self.cap
            k = min(n, self.cap - i)
            self.buf[i:i + k] = x[:k]
            self.buf[:n - k] = x[k:]
            self.w += n

    def skip(self, n):
        """Drop the n oldest samples (keeps at least 0)."""
        with self.lock:
            self.r = min(self.w, self.r + max(0, n))

    def read(self, out):
        with self.lock:
            n = min(len(out), self.w - self.r)
            i = self.r % self.cap
            k = min(n, self.cap - i)
            out[:k] = self.buf[i:i + k]
            out[k:n] = self.buf[:n - k]
            out[n:] = 0
            self.r += n
            return n
