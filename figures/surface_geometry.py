"""Draw Figures 1 and 2 of the surface-geometry paper from aggregate values only.

usage: python3 -I -B figures/surface_geometry.py OUTPUT_DIR [--fonts REGULAR_TTF BOLD_TTF]
Without fonts the script writes SVG files only.
"""
import argparse
import csv
from html import escape
from pathlib import Path

NAVY, TEXT, GRID = "#142f41", "#405868", "#d0dce1"
GREEN, RED = "#006c70", "#a74426"


class Drawing:
    def __init__(self, height, fonts):
        self.height, self.fonts = height, fonts
        self.xml = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}">',
                    '<rect width="100%" height="100%" fill="white"/>']
        if fonts:
            from PIL import Image, ImageDraw, ImageFont
            self.image = Image.new("RGB", (2400, height * 2), "white")
            self.draw = ImageDraw.Draw(self.image)
            self.font = ImageFont.truetype

    def line(self, pts, colour, w=3):
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.xml.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{w}"/>')
        if self.fonts:
            self.draw.line([(2*x, 2*y) for x, y in pts], fill=colour, width=w*2)

    def dot(self, x, y, colour, r=8, square=False):
        a,b = x-r,y-r
        shape = (f'rect x="{a}" y="{b}" width="{2*r}" height="{2*r}"' if square
                 else f'circle cx="{x}" cy="{y}" r="{r}"')
        self.xml.append(f'<{shape} fill="{colour}"/>')
        if self.fonts:
            fn = self.draw.rectangle if square else self.draw.ellipse
            fn((2*a, 2*b, 2*(x+r), 2*(y+r)), fill=colour)

    def text(self, x, y, value, size=28, colour=NAVY, bold=False, align="start"):
        weight = 700 if bold else 400
        self.xml.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" '
                        f'font-weight="{weight}" text-anchor="{align}" fill="{colour}">{escape(value)}</text>')
        if self.fonts:
            font = self.font(str(self.fonts[int(bold)]), 2*size)
            anchor = {"start":"ls", "middle":"ms", "end":"rs"}[align]
            self.draw.text((2*x, 2*y), value, font=font, fill=colour, anchor=anchor)

    def save(self, path):
        path.with_suffix(".svg").write_text(chr(10).join(self.xml+["</svg>"]) + chr(10))
        if self.fonts:
            self.image.save(path.with_suffix(".png"), dpi=(370,370))


def geometry(folder, fonts):
    d = Drawing(546, fonts)
    for i, label in enumerate(["Sheet and tangent", "Local surface trace", "Volume scores"]):
        x = 20 + i*400
        d.text(x, 40, "ABC"[i], 31, GREEN, True)
        d.text(x+45, 40, label, 30, NAVY, True)
        cx = x+178
        def arc(u):
            return 295 - .0032*u*u
        d.line([(x,69),(x+356,69),(x+356,420),(x,420),(x,69)], GRID, 2)
        for k in range(-150,151,30):
            d.line([(cx+k,70),(cx+k,419)],"#eef2f4",1)
            d.line([(x+1,245+k),(x+355,245+k)],"#eef2f4",1)
        for gap in (-108,0,98):
            curve = [(cx+u,arc(u)+gap) for u in range(-175,176)]
            d.line(curve,"#dde5e7" if gap else "#bbd6d5",15)
            d.line(curve,"#a3b3bd" if gap else GREEN,3)
        if i==0:
            for u in range(-170,170,22):
                d.line([(cx+u,295),(cx+u+14,295)],RED,5)
            d.line([(cx,242),(cx,348)],NAVY,4)
            for k in range(-8,9):
                d.dot(cx,295+k*6,NAVY,3)
            d.dot(cx,295,NAVY,9)
            d.text(cx,466,"Same centre and normal",28,TEXT,align="middle")
            d.text(cx,506,"17 shared central samples",26,TEXT,align="middle")
        elif i==1:
            for u in range(-140,141,28):
                h = 43/(1+(.0064*u)**2)**.5
                dx = h*.0064*u
                d.line([(cx+u-dx,arc(u)-h),(cx+u+dx,arc(u)+h)],GREEN,3)
                for k in (-1,1):
                    d.dot(cx+u+k*dx,arc(u)+k*h,GREEN,4)
            d.dot(cx-56,arc(-56),RED,10)
            d.text(cx,466,"Trace from a local seed",28,TEXT,align="middle")
            d.text(cx,506,"Read along each normal",26,TEXT,align="middle")
        else:
            for u in range(-145,146,12):
                if 48 < u < 92:
                    continue
                q = (1+(.0064*u)**2)**.5
                for k in range(-2,3):
                    a,b = cx+u+k*8*.0064*u/q,arc(u)+k*8/q
                    d.dot(8*round(a/8),8*round(b/8),NAVY if -106<u<-15 or u>110 else "#518d91",3.5,True)
            d.line([(cx+70,192),(cx+70,257)],TEXT,2)
            d.text(cx+70,180,"Gap",26,TEXT,align="middle")
            d.text(cx,466,"Write at five offsets",28,TEXT,align="middle")
            d.text(cx,506,"Keep a separate write mask",26,TEXT,align="middle")
    d.save(folder / "figure1")


def local_rows():
    """AUCs rounded as printed in the figure, from the replication output table."""
    path = Path(__file__).resolve().parents[1] / "surface-geometry/expected/estimates.csv"
    with path.open(encoding="utf-8", newline="") as f:
        data = {(r["table"], r["scroll"], r["metric"]): r for r in csv.DictReader(f)}
    rows = []
    for sc in ("0841", "1447"):
        for method, key in [("Surface", ("4", "surface")), ("Tangent", ("4", "tangent")),
                            ("Vb", ("S5", "Vb")), ("PVOL", ("5", "PVOL"))]:
            r = data[(key[0], sc, key[1])]
            row = {"scroll": sc, "method": method}
            row.update({k: f"{float(r[c]):.3f}" for k, c in [("auc", "estimate"), ("low", "lower"), ("high", "upper")]})
            row["written"] = data[("5", sc, "written")]["estimate"] if method == "PVOL" else ""
            rows.append(row)
    return rows


def results(folder, fonts):
    d = Drawing(815, fonts)
    rows = local_rows()
    d.text(20,40,"A   AUC on matched points",33,NAVY,True)
    def x(v):
        return 354 + (float(v)-.5)*1340
    for j in range(5):
        a = x(.5+j/10)
        d.line([(a,122),(a,494)],GRID if j else "#81959d",2)
        d.text(a,533,f"{.5+j/10:.1f}",26,TEXT,align="middle")
    for sc,colour,shift,count,at in [("0841",GREEN,-14,3000,350),("1447",RED,14,861,810)]:
        second = sc=="1447"
        d.dot(at,86,colour,10,second)
        d.text(at+23,96,f"PHerc. {int(sc)}  (n = {count:,})",29,colour,True)
        for j, method in enumerate(["Surface", "Tangent", "Vb", "PVOL"]):
            line, = [r for r in rows if r["scroll"]==sc and r["method"]==method]
            y=shift+[162,249,366,453][j]
            if not second:
                d.text(20,y-shift+9,["Sheet","Tangent","Seeded tracing","Volume scoring"][j],29,NAVY)
            lo, mid, hi = [x(line[key]) for key in ["low","auc","high"]]
            d.line([(lo,y),(hi,y)],colour,5)
            for a in (lo,hi):
                d.line([(a,y-9),(a,y+9)],colour,4)
            d.dot(mid,y,colour,10,second)
            d.text(1148,y+9,line["auc"],28,colour,True,"end")
        y = 677 + 77*second
        d.text(20,y+10,"PHerc. "+str(int(sc)),29,NAVY)
        d.line([(275,y),(905,y)],"#e5ebee",25)
        end=275+630*int(line["written"])/count
        d.line([(275,y),(end,y)],colour,25)
        d.text(1148,y+10,f'{int(line["written"]):,}  ({int(line["written"])/count:.1%})',28,colour,True,"end")
    d.line([(20,307),(1160,307)],GRID,2)
    d.text(20,606,"B   Points with at least one recorded volume score",33,NAVY,True)
    d.save(folder / "figure2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fonts", type=Path, nargs=2, metavar=("REGULAR", "BOLD"),
                        help="Also write PNGs with Pillow and two local TrueType fonts")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    geometry(args.folder, args.fonts)
    results(args.folder, args.fonts)
