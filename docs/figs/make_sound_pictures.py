"""Real sound pictures for the AudioSbS guide, made with the app's own engine (nothing is played):
song.png (what the player sends), left.png / right.png (what each ear gets), compared.png (where the two
ears differ). Pitch goes up, time goes right, 0-2 kHz, the same 4 s in each.
Usage: python docs/figs/make_sound_pictures.py"""
import math
import os
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from audiosbs.engine import BLOCK, GhostEngine  # noqa: E402

FS = 48000


def tune(secs=6.0):
    """A plain melody with a bass line, notes with a few overtones."""
    t = np.arange(int(FS * secs)) / FS
    mel = [64, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 64, 67, 69, 67, 64]
    bass = [40, 40, 45, 45, 41, 41, 43, 43]
    y = np.zeros_like(t)
    for notes, dur, amp in ((mel, 0.375, 0.25), (bass, 0.75, 0.18)):
        for i, m in enumerate(notes * 4):
            a, b = int(i * dur * FS), int((i + 1) * dur * FS)
            if a >= len(t):
                break
            b = min(b, len(t))
            f = 440 * 2 ** ((m - 69) / 12)
            tt = t[a:b] - t[a]
            env = np.minimum(1, tt / 0.01) * np.exp(-tt * 2.5)
            for h, ha in ((1, 1.0), (2, 0.5), (3, 0.25)):
                y[a:b] += amp * ha * env * np.sin(2 * np.pi * f * h * tt)
    return np.stack([y, y], axis=1).astype(np.float32)


def stft(x, n=4096, hop=256):
    w = np.hanning(n)
    frames = [np.fft.rfft(w * x[i:i + n]) for i in range(0, len(x) - n, hop)]
    return np.array(frames).T          # bins x frames


def png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def paint(v, path, colour):
    """v: bins x frames in 0..1, low pitch at the bottom."""
    v = np.clip(v, 0, 1)[::-1]
    bg = np.array([250, 250, 250], float)
    col = np.array(colour, float)
    rgb = (bg + (col - bg) * v[..., None]).astype(np.uint8)
    rgb = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)       # crisper when scaled
    png(path, np.ascontiguousarray(rgb))


def main():
    x = tune()
    e = GhostEngine(FS, seed=3)
    e.force = dict(psi=(math.pi, math.pi), x=0.0, mode="gaptest")   # plain ghost: no reveals, no stressor
    e.drop_on = False
    y = np.concatenate([e.process(x[i:i + BLOCK]) for i in range(0, len(x) - BLOCK + 1, BLOCK)])
    a = int(1.5 * FS)                                            # skip the start-up
    seg = slice(a, a + 4 * FS)
    n = 4096
    top = int(2000 / (FS / n))                                   # 0..2 kHz
    S = stft(x[seg, 0])[:top]
    L = stft(y[seg, 0])[:top]
    R = stft(y[seg, 1])[:top]

    def level(M):
        d = 20 * np.log10(np.abs(M) + 1e-9)
        return (d - (d.max() - 45)) / 45                        # 45 dB shown
    paint(level(S), os.path.join(HERE, "song.png"), (20, 40, 90))
    paint(level(L), os.path.join(HERE, "left.png"), (60, 60, 60))
    paint(level(R), os.path.join(HERE, "right.png"), (60, 60, 60))
    diff = (1 - np.cos(np.angle(L) - np.angle(R))) / 2           # 0 = ears match, 1 = half a wave apart
    k = np.ones(5) / 5
    diff = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, diff)
    paint((diff - 0.15) / 0.6, os.path.join(HERE, "compared.png"), (220, 80, 50))
    print("ok", S.shape)


if __name__ == "__main__":
    main()
