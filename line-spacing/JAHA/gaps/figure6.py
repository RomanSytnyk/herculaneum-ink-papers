"""Typeset the two recorded field measurements with LaTeX, without altering the source maps."""

import csv, subprocess, shutil
from pathlib import Path

p = Path(__file__).resolve().parent
with (p / "expected/trials.csv").open() as source:
    trials = list(csv.DictReader(source))
out = p / "figures-out"
out.mkdir(exist_ok=True)
body = [
    r"""\documentclass{article}
\usepackage[paperwidth=160mm,paperheight=65mm,margin=0mm]{geometry}
\usepackage{graphicx,fontspec,color}
\setmainfont{Arial}
\definecolor{blue}{rgb}{.03,.28,.46}
\definecolor{rust}{rgb}{.65,.21,.03}
\definecolor{edge}{rgb}{.68,.7,.71}
\pagestyle{empty}
\setlength{\parindent}{0pt}\setlength{\unitlength}{1mm}
\begin{document}
\noindent\begin{picture}(160,64)(0,0)
"""
]


def put(x, y, text):
    body.append(r"\put(%.4f,%.4f){%s}" % (x, y, text))


def rule(x, y, w, h, color="edge"):
    put(x, y, r"\color{%s}\rule{%.4fmm}{%.4fmm}" % (color, w, h))


def label(x, y, t, size=8.5):
    put(x, y, r"\makebox(0,0){\fontsize{%.2f}{10}\selectfont %s}" % (size, t))


for a, area, upper in [(0, 8, 198), (1, 10, 224)]:
    (v,) = [
        r
        for r in trials
        if r["test"] == "2"
        and r["tolerance_mm"] == "1.5"
        and int(r["area"]) == area
        and int(r["upper_px"]) == upper
        and int(r["hidden"]) == 3 - a
    ]
    x = 4.1 + a * 80
    w = 34.5
    h = w * 4 / 3
    bottom = 6.9
    top = bottom + h
    right = x + 39.4
    title = ["A.  PHerc. 139, w059", "B.  PHerc. 1667, w013"][a]
    label(x + 36.9, 61.1, r"\textbf{" + title + "}", 9.7)
    label(x + w / 2, 56.2, "Ink map")
    label(right + w / 2, 56.2, "Masked map")
    fn = "t2_%02d.png" % area
    shutil.copyfile(p.parent / "audit/stimuli" / fn, out / fn)
    for start in [x, right]:
        put(
            start,
            bottom,
            r"\includegraphics[width=%.3fmm,height=%.3fmm]{%s}" % (w, h, fn),
        )
        for yy in (top, bottom):
            rule(start, yy, w, 0.1)
        for xx in (start, start + w):
            rule(xx, bottom, 0.1, h)

    def y(i):
        return top - (int(i) + 0.5) * h / [660, 565][a]

    u, l = map(y, [v["upper_px"], v["lower_px"]])
    for i in v["hidden_px"].split():
        rule(x - 3.1, y(i) - 0.23, 2.7, 0.46, "rust")
    for yy in [u, l]:
        rule(x - 3.1, yy - 0.17, 2.7, 0.34, "blue")
        rule(x + w + 0.4, yy - 0.17, 3.8, 0.34, "blue")
    rule(right + 0.04, l, w - 0.08, u - l, "white")
    for yy in (u, l):
        rule(right, yy - 0.13, w, 0.26, "blue")
    rule(right + 2.7, l, 0.25, u - l, "blue")
    label(
        right + w / 2 + 1,
        (l + u) / 2,
        r"\color{blue}\textbf{%.2f mm}" % float(v["distance_mm"]),
        9.4,
    )
    start = x + 1
    rule(start, 3.1, w * 10 / 45, 0.55, "black")
    label(start + w * 10 / 45 + 5.9, 3.3, "10 mm", 8)
    label(right + w / 2, 3.4, r"\textbf{%s lines hidden}" % v["hidden"], 8.6)
body.append(r"\end{picture}\end{document}")
(out / "figure6.tex").write_text("\n".join(body))
subprocess.run(["tectonic", "figure6.tex"], cwd=out, check=True)
subprocess.run(
    ["pdftocairo", "-r", "300", "-singlefile", "-png", "figure6.pdf", "figure6"],
    cwd=out,
    check=True,
)
