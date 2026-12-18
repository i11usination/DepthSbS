"""App icons for DepthSbS.exe and AudioSbS.exe (no Pillow needed).

The icons are SVG, drawn per size (small sizes get thicker, fewer parts so they stay readable at 16 px).
Headless Chrome rasterizes each one on a canvas and prints the PNGs as base64 into the page; this
script packs them into multi-size .ico files and writes preview.png (both icons, every size, 16 px
also shown enlarged).

Run: venv\\Scripts\\python.exe docs\\icons\\make_icons.py"""
import base64
import os
import re
import struct
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [256, 64, 48, 32, 24, 16]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def depth_svg(n):
    """Two side-by-side halves, each with a near dot shifted toward the middle: depth from two pictures."""
    small = n <= 24
    bg = '<rect x="4" y="4" width="248" height="248" rx="52" fill="#1f2a44"/>'
    if small:
        bg = '<rect x="0" y="0" width="256" height="256" rx="40" fill="#1f2a44"/>'
    pw, ph, gap = (96, 150, 20) if not small else (104, 168, 16)
    x1 = 128 - gap / 2 - pw
    x2 = 128 + gap / 2
    y = 128 - ph / 2
    r = 30 if not small else 40
    shift = 14 if not small else 10
    parts = [bg]
    for x, dx in ((x1, shift), (x2, -shift)):
        parts.append(f'<rect x="{x}" y="{y}" width="{pw}" height="{ph}" rx="{14 if not small else 10}" fill="#cfe0f5"/>')
        if not small:
            parts.append(f'<rect x="{x + 14}" y="{y + ph - 40}" width="{pw - 28}" height="10" rx="5" fill="#8fb0e0"/>')
            parts.append(f'<rect x="{x + 14}" y="{y + ph - 24}" width="{pw - 44}" height="10" rx="5" fill="#8fb0e0"/>')
        cy = y + (ph * 0.40 if not small else ph / 2)
        parts.append(f'<circle cx="{x + pw / 2 + dx}" cy="{cy}" r="{r}" fill="#ff6a45"/>')
    return parts


def audio_svg(n):
    """A soft note-dot between two pairs of sound arcs facing out: the sound sits between the two ears."""
    small = n <= 24
    bg = '<rect x="4" y="4" width="248" height="248" rx="52" fill="#2c2350"/>'
    if small:
        bg = '<rect x="0" y="0" width="256" height="256" rx="40" fill="#2c2350"/>'
    parts = [bg]
    r = 34 if not small else 46
    parts.append(f'<circle cx="128" cy="128" r="{r}" fill="#f4f1ff"/>')
    arcs = [(70, 16), (108, 16)] if not small else [(96, 30)]
    for rad, w in arcs:
        for side in (-1, 1):
            a0, a1 = (150, 210) if side < 0 else (-30, 30)
            import math
            p0 = (128 + rad * math.cos(math.radians(a0)), 128 + rad * math.sin(math.radians(a0)))
            p1 = (128 + rad * math.cos(math.radians(a1)), 128 + rad * math.sin(math.radians(a1)))
            sweep = 1
            parts.append(f'<path d="M{p0[0]:.1f} {p0[1]:.1f} A {rad} {rad} 0 0 {sweep} {p1[0]:.1f} {p1[1]:.1f}" '
                         f'fill="none" stroke="#9f8cff" stroke-width="{w}" stroke-linecap="round"/>')
    return parts


def svg(parts):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
            + "".join(parts) + "</svg>")


def page():
    items = []
    for name, fn in (("depth", depth_svg), ("audio", audio_svg)):
        for n in SIZES:
            items.append((name, n, svg(fn(n))))
    js_items = ",".join('["%s",%d,"%s"]' % (a, n, base64.b64encode(s.encode()).decode()) for a, n, s in items)
    return """<!DOCTYPE html><html><body><pre id="out"></pre><script>
const items=[%s]; const out=[]; let left=items.length; const imgs={};
function done(){
  // preview: each icon at 256, 64, 48, 32, 24, 16, and 16 enlarged x6 (pixels kept sharp)
  const c=document.createElement('canvas'); c.width=1000; c.height=600; const g=c.getContext('2d');
  g.fillStyle='#ffffff'; g.fillRect(0,0,1000,600); g.imageSmoothingEnabled=false;
  ['depth','audio'].forEach((nm,row)=>{ let x=20; const y=20+row*290;
    [256,64,48,32,24,16].forEach(n=>{ g.drawImage(imgs[nm+n],x,y+(256-n)); x+=n+24; });
    g.drawImage(imgs[nm+16],x+10,y+256-96,96,96); });
  out.push('preview:'+c.toDataURL('image/png').split(',')[1]);
  document.getElementById('out').textContent=out.join('\\n');
}
items.forEach(([nm,n,b64])=>{ const im=new Image(); im.onload=()=>{
  const c=document.createElement('canvas'); c.width=n; c.height=n; const g=c.getContext('2d');
  g.drawImage(im,0,0,n,n); out.push(nm+'_'+n+':'+c.toDataURL('image/png').split(',')[1]);
  const keep=new Image(); keep.onload=()=>{ imgs[nm+n]=keep; if(--left===0) done(); }; keep.src=c.toDataURL('image/png');
 }; im.src='data:image/svg+xml;base64,'+b64; });
</script></body></html>""" % js_items


def ico(pngs):
    """pngs: [(size, png bytes)] -> .ico bytes with PNG entries (Windows Vista and later)."""
    head = struct.pack("<HHH", 0, 1, len(pngs))
    off = 6 + 16 * len(pngs)
    dirs, data = b"", b""
    for n, b in pngs:
        dirs += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(b), off + len(data))
        data += b
    return head + dirs + data


def main():
    html = os.path.join(HERE, "_icons.html")
    with open(html, "w", encoding="utf-8") as f:
        f.write(page())
    dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=5000",
                          "--dump-dom", "file:///" + html.replace("\\", "/")],
                         capture_output=True, text=True, timeout=120).stdout
    os.remove(html)
    got = dict(re.findall(r"(\w+):([A-Za-z0-9+/=]+)", dom.split('<pre id="out">')[1].split("</pre>")[0]))
    for name, exe in (("depth", "DepthSbS"), ("audio", "AudioSbS")):
        pngs = [(n, base64.b64decode(got["%s_%d" % (name, n)])) for n in SIZES]
        with open(os.path.join(HERE, exe + ".ico"), "wb") as f:
            f.write(ico(pngs))
        print("wrote", exe + ".ico", [n for n, _ in pngs])
    with open(os.path.join(HERE, "preview.png"), "wb") as f:
        f.write(base64.b64decode(got["preview"]))
    print("wrote preview.png")


if __name__ == "__main__":
    main()
