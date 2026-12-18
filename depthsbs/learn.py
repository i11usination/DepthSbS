"""Learn free-viewing: a step-by-step window for parallel or cross viewing.

Two random-dot pictures are shown side by side. Seen with both eyes merged (parallel: eyes
relaxed as if looking far behind the screen; cross: eyes crossed in front of it), a shape floats
out of the dots. Each picture alone shows only dots, so naming the shape proves the merge worked.
The pictures start close together and move apart level by level, up to the distance DepthSbS
itself uses (half the screen width).
"""
import ctypes
import random
import tkinter as tk

import numpy as np

LEVELS = 6
NEEDED = 2          # right answers in a row to go up a level
CELL = 3            # screen px per dot
SHIFT = 3           # dots the shape is shifted between the pictures

SHAPES = ("circle", "square", "triangle", "cross")

TIPS = {
    True: ("Parallel viewing: each eye looks at its own picture, straight ahead.\n"
           "1. Sit at your normal distance. Look at the two white dots above the pictures.\n"
           "2. Relax your eyes as if looking at something far behind the screen. The dots go blurry\n"
           "   and drift; let them drift until you see THREE dots. Keep looking at the middle one.\n"
           "3. Without moving your eyes, notice the picture under it. Give it a few seconds:\n"
           "   it turns sharp and a shape floats out of the dots. Click the shape you see.\n"
           "No three dots: move closer to the screen, or press 'I can't see it' for an easier step."),
    False: ("Cross viewing: the right eye looks at the left picture, the left eye at the right one.\n"
            "1. Hold a fingertip halfway between your eyes and the screen, between the two pictures.\n"
            "2. Look at the fingertip. Behind it the two white dots double; move the finger closer or\n"
            "   further until you see THREE dots. Keep your eyes where they are and lower the finger.\n"
            "3. Notice the middle picture. Give it a few seconds: it turns sharp and a shape floats\n"
            "   out of the dots. Click the shape you see.\n"
            "No three dots: sit further back, or press 'I can't see it' for an easier step."),
}


def px_per_cm():
    """Screen pixels per centimetre, from what Windows reports (38 if it reports nothing)."""
    try:
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        dc = user32.GetDC(0)
        mm, px = gdi32.GetDeviceCaps(dc, 4), gdi32.GetDeviceCaps(dc, 8)   # HORZSIZE, HORZRES
        user32.ReleaseDC(0, dc)
        if mm > 100 and px > 0:
            return px / (mm / 10.0)
    except Exception:
        pass
    return 38.0


def shape_mask(name, n, rng):
    """Boolean (n, n) mask of a shape filling about the middle half of the picture."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = (n - 1) / 2.0 + rng.uniform(-n * 0.05, n * 0.05)
    r = n * 0.27
    if name == "circle":
        return (xx - c) ** 2 + (yy - c) ** 2 <= r * r
    if name == "square":
        return (abs(xx - c) <= r * 0.85) & (abs(yy - c) <= r * 0.85)
    if name == "triangle":
        top, bottom = c - r, c + r * 0.8
        half = (yy - top) / (bottom - top) * r * 1.1
        return (yy >= top) & (yy <= bottom) & (abs(xx - c) <= half)
    w = r * 0.32                                            # cross
    return ((abs(xx - c) <= w) & (abs(yy - c) <= r)) | ((abs(yy - c) <= w) & (abs(xx - c) <= r))


def stereo_pair(name, n, parallel, rng):
    """(left picture, right picture) as uint8 (n, n) arrays of dots, the shape floating in front."""
    left_eye = (rng.random((n, n)) < 0.5)
    mask = shape_mask(name, n, rng)
    right_eye = left_eye.copy()
    ys, xs = np.nonzero(mask)
    keep = xs - SHIFT >= 0
    fresh = rng.random((n, n)) < 0.5
    right_eye[mask] = fresh[mask]                           # the uncovered strip gets new dots
    right_eye[ys[keep], xs[keep] - SHIFT] = left_eye[ys[keep], xs[keep]]
    a, b = (left_eye, right_eye) if parallel else (right_eye, left_eye)
    return a, b


def to_photo(dots, root):
    big = np.repeat(np.repeat(np.where(dots, 230, 40).astype(np.uint8), CELL, 0), CELL, 1)
    h, w = big.shape
    rgb = np.repeat(big[:, :, None], 3, axis=2)
    data = b"P6 %d %d 255 " % (w, h) + rgb.tobytes()
    return tk.PhotoImage(master=root, data=data, format="PPM")


class LearnWindow:
    """learn = LearnWindow(root, parallel=True, on_close=callback(reached_level, finished))."""

    def __init__(self, root, parallel=True, on_close=None):
        self.parallel, self.on_close = parallel, on_close
        self.rng = np.random.default_rng()
        self.level, self.streak, self.best = 0, 0, 0
        self.answer = None
        self.win = tk.Toplevel(root)
        self.win.title("Learn %s viewing" % ("parallel" if parallel else "cross"))
        self.win.configure(bg="#202020")
        self.win.state("zoomed")
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.win.bind("<Escape>", lambda e: self.close())
        top = tk.Frame(self.win, bg="#202020")
        top.pack(side="top", fill="x", padx=16, pady=8)
        self.status = tk.Label(top, bg="#202020", fg="white", font=("Segoe UI", 13, "bold"), anchor="w")
        self.status.pack(fill="x")
        tk.Label(top, text=TIPS[parallel], bg="#202020", fg="#d0d0d0", justify="left", anchor="w",
                 font=("Segoe UI", 10)).pack(fill="x")
        bottom = tk.Frame(self.win, bg="#202020")
        bottom.pack(side="bottom", fill="x", padx=16, pady=12)
        for i, s in enumerate(SHAPES):
            tk.Button(bottom, text="%d  %s" % (i + 1, s), width=12,
                      command=lambda s=s: self.pick(s)).pack(side="left", padx=4)
            self.win.bind(str(i + 1), lambda e, s=s: self.pick(s))
        tk.Button(bottom, text="I can't see it", command=self.easier).pack(side="left", padx=16)
        tk.Button(bottom, text="Close", command=self.close).pack(side="right")
        self.feedback = tk.Label(bottom, bg="#202020", fg="#ffd27f", font=("Segoe UI", 11))
        self.feedback.pack(side="left", padx=16)
        self.canvas = tk.Canvas(self.win, bg="#202020", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.start_px = 3.5 * px_per_cm()                 # well inside the distance between the eyes: easy
        self.win.after(100, self.new_round)

    def separation(self):
        """Centre-to-centre distance of the two pictures at this level, screen px."""
        full = self.win.winfo_screenwidth() / 2.0         # what DepthSbS uses
        start = min(self.start_px, full * 0.5)
        return start + (full - start) * self.level / (LEVELS - 1)

    def new_round(self):
        c = self.canvas
        c.delete("all")
        W, H = max(c.winfo_width(), 400), max(c.winfo_height(), 300)
        sep = self.separation()
        side = int(min(sep * 0.85, H * 0.7, 480))
        n = max(30, side // CELL)
        self.answer = random.choice(SHAPES)
        a, b = stereo_pair(self.answer, n, self.parallel, self.rng)
        self.imgs = [to_photo(a, self.win), to_photo(b, self.win)]
        cx, cy = W / 2.0, H / 2.0 + 20
        for k, img in zip((-1, 1), self.imgs):
            x = cx + k * sep / 2.0
            c.create_image(x, cy, image=img)
            c.create_oval(x - 7, cy - side / 2 - 34, x + 7, cy - side / 2 - 20, fill="white", outline="")
        self.status.config(text="Level %d of %d   (pictures %.1f cm apart; DepthSbS uses %.1f cm)" % (
            self.level + 1, LEVELS, sep / px_per_cm(), self.win.winfo_screenwidth() / 2.0 / px_per_cm()))

    def pick(self, shape):
        if shape == self.answer:
            self.streak += 1
            if self.streak >= NEEDED:
                self.streak = 0
                self.best = max(self.best, self.level + 1)
                if self.level == LEVELS - 1:
                    self.feedback.config(text="Done: full distance reached. Close this and start 3D.")
                    self.finished = True
                    return
                self.level += 1
                self.feedback.config(text="Correct. Next level: pictures further apart.")
            else:
                self.feedback.config(text="Correct. One more to go up a level.")
        else:
            self.streak = 0
            self.feedback.config(text="Wrong: it was a %s." % self.answer)
        self.new_round()

    def easier(self):
        self.streak = 0
        if self.level > 0:
            self.level -= 1
            self.feedback.config(text="Easier level: pictures closer together.")
        else:
            self.feedback.config(text="Easiest level. Move closer to the screen; see the steps above.")
        self.new_round()

    finished = False

    def close(self):
        self.win.destroy()
        if self.on_close:
            self.on_close(self.best, self.finished)
