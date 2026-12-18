"""panels.svg: 'spot the difference'. Two random dot grids, identical except where a musical note is hidden:
there the right grid flips. Each grid alone is random; the note exists only in the differences."""
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
COLS, ROWS, CELL = 14, 14, 16
NOTE = {(7, r) for r in range(2, 10)} | {(8, 2), (9, 3), (10, 4)} | {(5, 9), (6, 9), (5, 10), (6, 10), (7, 10), (6, 11), (5, 11)}


def grid(x0, y0, flip, mark):
    rnd = random.Random(42)
    out = []
    for r in range(ROWS):
        for c in range(COLS):
            on = rnd.random() < 0.5
            hit = (c, r) in NOTE
            if flip and hit:
                on = not on
            col = "#e0502f" if (mark and hit) else "#33475b"
            if on or (mark and hit):
                op = "1"
                out.append('<rect x="%d" y="%d" width="%d" height="%d" rx="2" fill="%s" fill-opacity="%s"/>'
                           % (x0 + c * CELL, y0 + r * CELL, CELL - 3, CELL - 3, col, op))
    return "".join(out)


W = COLS * CELL
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" font-family="Segoe UI, Arial">'
       % (3 * W + 80, W + 40, 3 * W + 80, W + 40)]
for i, (lab, flip, mark) in enumerate((("left ear", False, False), ("right ear", True, False),
                                         ("the differences", True, True))):
    x0 = i * (W + 40)
    svg.append('<text x="%d" y="16" font-size="13" text-anchor="middle">%s</text>' % (x0 + W // 2, lab))
    if i < 2:
        svg.append(grid(x0, 26, flip, False))
    else:
        svg.append(grid(x0, 26, True, True).replace('fill="#33475b"', 'fill="#d5dbe1"'))
svg.append("</svg>")
open(os.path.join(HERE, "panels.svg"), "w", encoding="utf-8").write("".join(svg))
print("ok")
