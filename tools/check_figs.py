"""Flag text in the guide figures that overlaps other text, crosses a shape's outline, or runs past the figure.
Builds one page with every SVG (figure files + inline ones in both guides), runs it in headless Chrome,
prints one line per problem. Run after changing any figure; exit 1 when something is flagged.
Usage: python tools/check_figs.py"""
import os
import re
import subprocess
import sys
import tempfile

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
OUT = os.path.join(tempfile.gettempdir(), "depthsbs_figcheck.html")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

svgs = []
for f in sorted(os.listdir(os.path.join(DOCS, "figs"))):
    if f.endswith(".svg"):
        s = open(os.path.join(DOCS, "figs", f), encoding="utf-8").read()
        s = re.sub(r"<\?xml[^>]*>", "", s)
        svgs.append((f, s))
for g in ("guide.html", "audiosbs_guide.html"):
    h = open(os.path.join(DOCS, g), encoding="utf-8").read()
    for i, m in enumerate(re.finditer(r"<svg.*?</svg>", h, re.S)):
        line = h.count("\n", 0, m.start()) + 1
        svgs.append(("%s:%d" % (g, line), m.group(0)))

JS = r"""
function pts(el){const n=el.getTotalLength?el.getTotalLength():0;const out=[];if(!n)return out;
 const m=el.getScreenCTM();const k=Math.max(8,Math.ceil(n/1.5));
 for(let i=0;i<=k;i++){const p=el.getPointAtLength(n*i/k);out.push([m.a*p.x+m.c*p.y+m.e,m.b*p.x+m.d*p.y+m.f]);}return out;}
function inside(p,r,pad){return p[0]>r.left+pad&&p[0]<r.right-pad&&p[1]>r.top+pad&&p[1]<r.bottom-pad;}
const res=[];
document.querySelectorAll('div.fig').forEach(div=>{
 const name=div.dataset.name; const svg=div.querySelector('svg'); if(!svg)return;
 const sr=svg.getBoundingClientRect();
 const texts=[...svg.querySelectorAll('text')].filter(t=>t.textContent.trim());
 const tr=texts.map(t=>{const r=t.getBoundingClientRect();
   // glyph box: shrink the line box to the ink area (roughly cap height + descender)
   const fs=parseFloat(getComputedStyle(t).fontSize)*(sr.width/(svg.viewBox.baseVal.width||sr.width));
   return {t:t.textContent.trim().slice(0,30),r:{left:r.left+1,right:r.right-1,top:r.top+r.height*0.22,bottom:r.bottom-r.height*0.12}};});
 for(let i=0;i<tr.length;i++){const a=tr[i].r;
  if(a.left<sr.left-1||a.right>sr.right+1||a.top<sr.top-1||a.bottom>sr.bottom+1)res.push(name+' | CLIPPED | '+tr[i].t);
  for(let j=i+1;j<tr.length;j++){const b=tr[j].r;
   const w=Math.min(a.right,b.right)-Math.max(a.left,b.left), h=Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top);
   if(w>1&&h>1)res.push(name+' | TEXT/TEXT | '+tr[i].t+'  x  '+tr[j].t);}}
 svg.querySelectorAll('line,polyline,polygon,path,rect,circle,ellipse').forEach(el=>{
  const cs=getComputedStyle(el); if(cs.visibility==='hidden'||cs.display==='none')return;
  if(el.closest('defs,clipPath,mask,pattern,marker'))return;
  const op=parseFloat(cs.opacity)*Math.max(cs.stroke!=='none'?parseFloat(cs.strokeOpacity):0,cs.fill!=='none'?parseFloat(cs.fillOpacity):0);
  if(op<0.15)return;
  const P=pts(el); if(!P.length)return;
  const bb=el.getBoundingClientRect(); if(bb.width>sr.width*0.97&&bb.height>sr.height*0.97)return;  // background
  tr.forEach(x=>{const hit=P.filter(p=>inside(p,x.r,1)).length; if(hit>=2)res.push(name+' | TEXT/'+el.tagName+' | '+x.t+'  ('+hit+' pts)');});
 });
});
document.body.setAttribute('data-res',JSON.stringify(res));
"""
page = ["<!DOCTYPE html><html><head><meta charset='utf-8'><style>body{font-family:'Segoe UI';width:900px}"
        "div.fig svg{width:880px;height:auto}</style></head><body>"]
for name, s in svgs:
    page.append("<div class='fig' data-name='%s'>%s</div>" % (name, s))
page.append("<script>window.onload=()=>{%s}</script></body></html>" % JS)
open(OUT, "w", encoding="utf-8").write("\n".join(page))

dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                      "--virtual-time-budget=4000", "--dump-dom", "file:///" + OUT.replace("\\", "/")],
                     capture_output=True, text=True, encoding="utf-8").stdout
m = re.search(r'data-res="([^"]*)"', dom)
import html
import json
res = json.loads(html.unescape(m.group(1))) if m else ["NO RESULT"]
print(len(svgs), "figures checked,", len(res), "flags")
for r in res:
    print(r)
sys.exit(1 if res else 0)
