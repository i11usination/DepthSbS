"""Front/side figures for the DepthSbS guide: the UI template, the modes, slow drifts vs quick shifts,
word and picture shifts. Writes ui_front_side.svg, ui_modes.svg, shifts.svg, word_picture.svg here.
Depths are drawn exaggerated for paper; colours go from far (pale blue) to near (coral)."""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = 'font-family="Segoe UI, Arial, sans-serif"'
C = {0: "#d9dee5", 1: "#a9bfdf", 2: "#6f95cf", "lift": "#e9a03b", "ptr": "#e0502f",
     "sky": "#cfe3f3", "hill": "#7fa36a", "person": "#e0502f", "ink": "#1d1d1f", "grey": "#555"}

# the template: name, x0, x1, y0, y1, level, colour
UI = [("desktop", 10, 290, 30, 270, 0, C[0]),
      ("window", 35, 265, 50, 250, 1, C[1]),
      ("title", 35, 265, 50, 72, 2, C[2]),
      ("para1", 50, 250, 84, 122, 2, C[2]),
      ("picture", 50, 145, 132, 208, 2, C["hill"]),
      ("para2", 155, 250, 132, 208, 2, C[2]),
      ("button", 175, 250, 218, 240, 3.5, C["lift"])]
PTR = (228, 226, 4.7)


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {FONT}>\n'
            + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, size=10.5, anchor="middle", fill=C["ink"], weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}">{s}</text>')


def lines(x0, x1, y0, y1, step=7, fill="#3a3a3a"):
    out, y = [], y0 + 5
    while y + 3 < y1 - 3:
        out.append(f'<rect x="{x0 + 6}" y="{y}" width="{x1 - x0 - 12 - (14 if y + step + 3 >= y1 - 3 else 0)}" '
                   f'height="2.6" fill="{fill}" fill-opacity="0.55"/>')
        y += step
    return out


def pointer(x, y, s=1.0, fill=C["ptr"]):
    p = [(0, 0), (0, 15), (4, 11), (7, 18), (9.5, 17), (6.5, 10.5), (11.5, 10.5)]
    pts = " ".join(f"{x + a * s:.1f},{y + b * s:.1f}" for a, b in p)
    return f'<polygon points="{pts}" fill="{fill}" stroke="#fff" stroke-width="0.8"/>'


def picture_front(x0, x1, y0, y1, person_col=None):
    w, h = x1 - x0, y1 - y0
    px, py = x0 + w * 0.62, y0 + h * 0.42
    out = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="{C["sky"]}"/>',
           f'<path d="M{x0} {y1} L{x0} {y0 + h * .62} Q {x0 + w * .3} {y0 + h * .38} {x0 + w * .6} {y0 + h * .66} '
           f'T {x1} {y0 + h * .58} L{x1} {y1} Z" fill="{C["hill"]}"/>']
    col = person_col or "#33475b"
    out += [f'<circle cx="{px}" cy="{py}" r="{h * .09:.1f}" fill="{col}"/>',
            f'<rect x="{px - w * .07:.1f}" y="{py + h * .1:.1f}" width="{w * .14:.1f}" height="{y1 - py - h * .1:.1f}" '
            f'rx="3" fill="{col}"/>']
    return out


def picture_profile(t):
    """AI depth inside the picture, top (t=0) to bottom (1): sky far, hill, a person near in the middle."""
    hill = 0.35 if t > 0.55 else 0.0
    person = 0.8 if 0.3 < t < 1.0 else 0.0
    return max(hill, person * (0.7 + 0.3 * math.sin(math.pi * min(1, (t - 0.3) / 0.7))))


def fig_front_side():
    b = [text(150, 18, "front: what you see", 11.5, weight="600"),
         text(445, 18, "side: the same screen seen from the right", 11.5, weight="600")]
    for name, x0, x1, y0, y1, lv, col in UI:
        if name == "picture":
            b += picture_front(x0, x1, y0, y1)
            continue
        b.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{col}" '
                 f'fill-opacity="{0.55 if name in ("para1", "para2") else 1}" stroke="#fff" stroke-width="1"/>')
        if name in ("para1", "para2"):
            b += lines(x0, x1, y0, y1)
        if name == "title":
            b.append(text(150, 65, "Notes", 11, fill="#fff", weight="600"))
        if name == "button":
            b.append(text(205, 233, "Save", 10.5, fill="#fff", weight="600"))
    b.append(pointer(PTR[0], PTR[1]))
    # side view
    sx, step = 345, 26
    b.append(f'<line x1="{sx}" y1="26" x2="{sx}" y2="274" stroke="#999" stroke-dasharray="3 3"/>')
    b.append(text(sx, 286, "screen", 9.5, fill=C["grey"]))
    for name, x0, x1, y0, y1, lv, col in UI:
        x = sx + lv * step
        if name == "picture":
            pts = []
            for i in range(41):
                t = i / 40
                pts.append(f"{x + picture_profile(t) * 34:.1f},{y0 + t * (y1 - y0):.1f}")
            b.append(f'<polyline points="{x},{y0} {" ".join(pts)} {x},{y1}" fill="{C["hill"]}" fill-opacity="0.5" '
                     f'stroke="{C["hill"]}" stroke-width="2"/>')
            continue
        b.append(f'<rect x="{x - 2.5}" y="{y0}" width="5" height="{y1 - y0}" fill="{col}"/>')
    b.append(pointer(sx + PTR[2] * step - 3, PTR[1]))
    # eye and arrow
    b.append('<ellipse cx="540" cy="150" rx="10" ry="6" fill="none" stroke="#1d1d1f" stroke-width="1.5"/>'
             '<circle cx="536" cy="150" r="2.6" fill="#1d1d1f"/>')
    b.append(f'<line x1="{sx + 24}" y1="285" x2="{sx + 120}" y2="285" stroke="#555" marker-end="url(#ar)"/>')
    b.append(text(sx + 128, 289, "toward you", 9.5, "start", C["grey"]))
    b.insert(0, '<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
                '<path d="M0 0 L8 4 L0 8 Z" fill="#555"/></marker></defs>')
    # legend
    leg = [("desktop", C[0]), ("window", C[1]), ("parts of the page", C[2]), ("photo (AI depth)", C["hill"]),
           ("under the mouse", C["lift"]), ("pointer", C["ptr"])]
    x = 10
    for lab, col in leg:
        b.append(f'<rect x="{x}" y="300" width="11" height="11" fill="{col}"/>')
        b.append(text(x + 15, 309.5, lab, 9.8, "start"))
        x += 22 + len(lab) * 5.6
    return svg(560, 318, b)


MODES = [("HEAVY x3", 3.0, "#e0502f", "plain"), ("SPARSE x1.5", 1.5, "#e9a03b", "edges"),
         ("AI EVERYWHERE x1.5", 1.5, "#3b6fd8", "round"), ("FINE x0.4", 0.4, "#33475b", "plain")]


def fig_modes():
    b, base, pw = [], 9.0, 140
    for k, (name, mult, col, kind) in enumerate(MODES):
        ox = k * pw
        b.append(f'<rect x="{ox + 4}" y="4" width="{pw - 8}" height="20" fill="{col}"/>')
        b.append(text(ox + pw / 2, 18, name, 10.5, fill="#fff", weight="600"))
        sx = ox + 14
        b.append(f'<line x1="{sx}" y1="30" x2="{sx}" y2="154" stroke="#999" stroke-dasharray="3 3"/>')

        def Y(y):
            return 30 + (y - 30) * 0.5
        for name_, x0, x1, y0, y1, lv, c in UI:
            x = sx + lv * base * mult
            ya, yb = Y(y0), Y(y1)
            if name_ == "picture":
                pts = []
                for i in range(41):
                    t = i / 40
                    d = picture_profile(t) * 12 * mult
                    if kind == "edges":       # only the outlines carry depth
                        dd = picture_profile(min(1, t + 0.04)) - picture_profile(max(0, t - 0.04))
                        d = abs(dd) * 12 * mult * 1.6
                    pts.append(f"{x + d:.1f},{ya + t * (yb - ya):.1f}")
                b.append(f'<polyline points="{x},{ya} {" ".join(pts)} {x},{yb}" fill="{C["hill"]}" '
                         f'fill-opacity="0.5" stroke="{C["hill"]}" stroke-width="1.6"/>')
                continue
            if kind == "round" and name_ != "desktop":
                bul = (yb - ya) * 0.07 + 1.5
                b.append(f'<path d="M{x} {ya} Q {x + bul * 2:.1f} {(ya + yb) / 2:.1f} {x} {yb}" fill="none" '
                         f'stroke="{c}" stroke-width="4"/>')
            else:
                b.append(f'<rect x="{x - 2}" y="{ya}" width="4" height="{yb - ya}" fill="{c}"/>')
        b.append(pointer(sx + PTR[2] * base * mult + 4, Y(PTR[1]) - 3, 0.7))   # clear of the lift mark
    b.append(text(280, 172, "the same page seen from the side in each mode (screen = dashed line, you are to the right)",
                  9.8, fill=C["grey"]))
    return svg(560, 178, b)


def fig_shifts():
    x0, pps, H = 70, 22.0, 176
    b = ['<defs><marker id="ar2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
         '<path d="M0 0 L8 4 L0 8 Z" fill="#555"/></marker></defs>']

    def X(t):
        return x0 + t * pps
    # row 1: slow drift
    base1, amp1 = 62, 36
    b.append(text(4, 30, "slow drift", 11, "start", weight="600"))
    b.append(text(4, 44, "one part", 9.5, "start", C["grey"]))
    b.append(f'<line x1="{X(0)}" y1="{base1}" x2="{X(20)}" y2="{base1}" stroke="#bbb"/>')
    seg = [(0, 0), (1, 0), (3, 1), (9, 1), (11, 0), (15, 0), (17, -0.6), (20, -0.6)]
    pts = []
    for (ta, da), (tb, db) in zip(seg, seg[1:]):
        for i in range(11):
            u = i / 10
            s = u * u * u * (u * (6 * u - 15) + 10)
            pts.append(f"{X(ta + (tb - ta) * u):.1f},{base1 - (da + (db - da) * s) * amp1:.1f}")
    b.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#3b6fd8" stroke-width="2.5"/>')
    b.append(text(X(2), base1 - amp1 - 4, "2 s in", 9.5, fill=C["grey"]))
    b.append(text(X(6), base1 - amp1 - 4, "holds 3-8 s", 9.5, fill=C["grey"]))
    b.append(text(X(13), base1 + 14, "pause", 9.5, fill=C["grey"]))
    b.append(text(X(18.5), base1 + 34, "next part, going back", 9.5, fill=C["grey"]))
    # row 2: quick shifts
    base2, amp2 = 128, 12
    b.append(text(4, 104, "quick shifts", 11, "start", weight="600"))
    b.append(text(4, 118, "a new part", 9.5, "start", C["grey"]))
    b.append(text(4, 130, "each time", 9.5, "start", C["grey"]))
    b.append(f'<line x1="{X(0)}" y1="{base2}" x2="{X(20)}" y2="{base2}" stroke="#bbb"/>')
    t, k = 0.6, 0
    cols = ["#e0502f", "#e9a03b"]
    signs = [1, -1, 1, 1, -1, 1, -1, 1, 1]
    holds = [1.4, 1.8, 1.1, 1.6, 1.3, 1.9, 1.2, 1.5, 1.4]
    while t < 19:
        a = amp2 * (2.2 if k % 4 == 3 else 1.0) * signs[k % len(signs)]
        h = holds[k % len(holds)]
        pts = [(t, 0), (t + 0.4, 1), (t + 0.4 + h, 1), (t + 0.8 + h, 0)]
        s = " ".join(f"{X(p):.1f},{base2 - v * a:.1f}" for p, v in pts)
        b.append(f'<polyline points="{s}" fill="none" stroke="{cols[k % 2]}" stroke-width="2.5"/>')
        t += 0.8 + h + 0.15
        k += 1
    b.append(text(X(9.5), base2 + 28, "fade in 0.4 s, hold 1-2 s, then the next one somewhere else; "
                  "one near where you work, one away", 9.5, fill=C["grey"]))
    b.append(f'<line x1="{X(0)}" y1="{H - 4}" x2="{X(20)}" y2="{H - 4}" stroke="#555" marker-end="url(#ar2)"/>')
    b.append(text(X(20) + 4, H, "20 s", 9.5, "start", C["grey"]))
    return svg(560, H + 4, b)


def fig_word_picture():
    b = [text(140, 16, "word shift", 11.5, weight="600"), text(420, 16, "picture shift", 11.5, weight="600")]
    # word shift: front
    fx0, fx1, fy0, fy1 = 10, 170, 30, 140
    b.append(f'<rect x="{fx0}" y="{fy0}" width="{fx1 - fx0}" height="{fy1 - fy0}" fill="{C[2]}" fill-opacity="0.25"/>')
    y, row = fy0 + 10, 0
    words = [[30, 22, 40, 28, 18], [24, 36, 20, 30, 26], [40, 18, 26, 34], [22, 30, 28, 20, 24], [34, 26, 38]]
    hot = (2, 1)
    for r, ws in enumerate(words):
        x = fx0 + 8
        for i, w in enumerate(ws):
            if x + w > fx1 - 6:
                break
            col = C["ptr"] if (r, i) == hot else "#3a3a3a"
            op = 1 if (r, i) == hot else 0.55
            b.append(f'<rect x="{x}" y="{y}" width="{w}" height="6" rx="1" fill="{col}" fill-opacity="{op}"/>')
            x += w + 6
        y += 20
    hy = fy0 + 10 + hot[0] * 20 + 3
    b.append(text(90, 156, "one word comes forward or goes back", 9.5, fill=C["grey"]))
    # word shift: side
    sx = 215
    b.append(f'<line x1="{sx - 25}" y1="26" x2="{sx - 25}" y2="144" stroke="#999" stroke-dasharray="3 3"/>')
    b.append(f'<rect x="{sx - 2}" y="{fy0}" width="4" height="{fy1 - fy0}" fill="{C[2]}"/>')
    b.append(f'<rect x="{sx + 9}" y="{hy - 4}" width="4" height="8" fill="{C["ptr"]}"/>')
    b.append(f'<rect x="{sx - 2}" y="{hy - 4}" width="4" height="8" fill="#fff" stroke="{C["ptr"]}" '
             f'stroke-dasharray="2 1.5" stroke-width="0.8"/>')
    b.append(text(sx + 18, hy + 3, "the word", 9.5, "start", C["ptr"]))
    b.append(text(sx + 4, 156, "side view", 9.5, fill=C["grey"]))
    # picture shift: front
    px0, px1, py0, py1 = 300, 440, 30, 140
    b += picture_front(px0, px1, py0, py1, person_col=C["ptr"])
    b.append(text(370, 156, "everything at one depth moves together", 9.5, fill=C["grey"]))
    # picture shift: side
    sx2 = 470
    b.append(f'<line x1="{sx2}" y1="26" x2="{sx2}" y2="144" stroke="#999" stroke-dasharray="3 3"/>')
    pts, ptsm = [], []
    for i in range(41):
        t = i / 40
        d = picture_profile(t)
        yy = py0 + t * (py1 - py0)
        pts.append(f"{sx2 + 8 + d * 30:.1f},{yy:.1f}")
        ptsm.append(f"{sx2 + 8 + d * 30 + (8 if d > 0.5 else 0):.1f},{yy:.1f}")
    b.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#999" stroke-dasharray="3 2" stroke-width="1.3"/>')
    b.append(f'<polyline points="{" ".join(ptsm)}" fill="none" stroke="{C["hill"]}" stroke-width="2"/>')
    seg = [p for p, q in zip(ptsm, range(41)) if picture_profile(q / 40) > 0.5]
    b.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="{C["ptr"]}" stroke-width="3"/>')
    b.append(text(sx2 + 15, 38, "sky", 9.5, "start", C["grey"]))
    b.append(text(sx2 + 52, 92, "person", 9.5, "start", C["ptr"]))
    b.append(text(sx2 + 30, 156, "side view", 9.5, fill=C["grey"]))
    return svg(560, 162, b)


if __name__ == "__main__":
    for name, fn in [("ui_front_side.svg", fig_front_side), ("ui_modes.svg", fig_modes),
                     ("shifts.svg", fig_shifts), ("word_picture.svg", fig_word_picture)]:
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
            f.write(fn())
        print("wrote", name)
