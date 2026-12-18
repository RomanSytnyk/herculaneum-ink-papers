"""Draw Figures 1 and 2 of the spatial-context paper from the result tables.

usage: python3 -I -B figures/spatial_context.py OUTPUT_DIR [REGULAR_TTF BOLD_TTF]
"""
import csv
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1] / 'spatial-context' / 'expected'
OUT = Path(sys.argv[1])
FONTS = sys.argv[2:4] or ['/System/Library/Fonts/Supplemental/Arial.ttf',
                          '/System/Library/Fonts/Supplemental/Arial Bold.ttf']
FIELDS = 'KWA'
NAMES = {'K': 'w058', 'W': 'w060', 'A': '841'}
navy = '#142F46'; teal = '#007568'; rust = '#B44924'; gray = '#45596C'; grid = '#CCD9E0'; light = '#F1F6F8'


def table(name):
    with (HERE / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def label(region):
    return NAMES[region[0]] + '-' + region[1:]


def font(size, b=False):
    return ImageFont.truetype(FONTS[int(b)], size)


def text(x, y, s, size=34, b=False, c=navy, anchor='lm'):
    f = font(size, b)
    l, u, r, d = g.textbbox((x, y), s, font=f, anchor=anchor)
    assert l >= 0 and u >= 0 and d < im.height and r < im.width, (s, l, u, r, d)
    g.text((x, y), s, font=f, fill=c, anchor=anchor)


def new(w, h):
    global im, g
    im = Image.new('RGB', (w, h), 'white')
    g = ImageDraw.Draw(im)


def save(name):
    with (OUT / (name + '.png')).open('xb') as f:
        im.save(f, format='PNG', dpi=(300, 300))


def dot(x, y, c, r=13):
    g.ellipse((x-r, y-r, x+r, y+r), fill=c, outline='white', width=2)


def rect(x, y, c, r=13):
    g.rectangle((x-r, y-r, x+r, y+r), fill=c, outline='white', width=2)


def box(x, y, w, h, fill):
    g.rectangle((x, y, x+w, y+h), fill=fill)


def line(a, b, c=grid, w=3):
    g.line((a, b), fill=c, width=w)


def signed(q, n=3):
    return (('+' if q > 0 else '')+f'{q:.{n}f}').replace('-', '−')


def by_field(rows):
    return [[r for r in rows if r['region'][0] == t] for t in FIELDS]


def figure1():
    new(1920, 1115)
    rows = by_field([r for r in table('regions.csv') if r['mask'] == 'D'])
    text(18, 42, 'a   Window size', 43, True); text(1010, 42, 'b   Correction within the large window', 43, True)
    text(18, 99, 'AUC for each region with sparse losses', 34, c=gray)
    text(1010, 99, 'Change in AUC relative to the neutral input', 34, c=gray)
    rect(120, 169, rust); text(149, 169, 'Tiled', 32); dot(323, 169, teal); text(351, 169, 'Large', 32)
    text(991, 169, 'Δ', 34, True, anchor='rm')
    text(1380, 169, 'Neutral better', 31, c=gray, anchor='rm'); text(1490, 169, 'Corrected better', 31, c=gray)
    for k, sel in enumerate(rows):
        for j, r in enumerate(sel):
            y = 244+([0, 5, 13][k]+j)*52+k*21
            if j % 2 == 0:
                box(8, y-24, 1898, 48, light)

    def x1(u): return 172+651*u
    def x2(u): return 1438+8370*u
    for func, ticks in [(x1, [0, .25, .5, .75, 1]), (x2, [-.04, -.02, 0, .02, .04])]:
        for x in ticks:
            xx = func(x)
            line((xx, 213), (xx, 1054), navy if x == 0 and func == x2 else grid)
            text(xx, 1083, (f'{x:.2f}' if func == x1 else signed(x, 2)), 32, c=gray, anchor='mm')
    for k, sel in enumerate(rows):
        for j, r in enumerate(sel):
            y = 244+([0, 5, 13][k]+j)*52+k*21
            text(21, y, label(r['region']), 32, True)
            s, m = x1(float(r['tile'])), x1(float(r['corrected']))
            val = float(r['encoder_gain']); x = x2(val)
            line((s, y), (m, y), gray, 4); rect(s, y, rust); dot(m, y, teal)
            text(986, y, signed(float(r['window_gain'])), 31, c=navy, anchor='rm')
            col = rust if val < 0 else teal
            line((x2(0), y), (x, y), col, 7); dot(x, y, col)
            text(1895, y, signed(val), 31, c=navy, anchor='rm')
    save('Figure1')


def figure2():
    new(1920, 1070)
    rows = table('repeats.csv')
    text(18, 41, 'Mask layout at equal loss', 43, True)
    dot(859, 42, teal); text(889, 42, '8 × 8 square', 33)
    rect(1170, 42, rust); text(1200, 42, '64 scattered profiles', 33)
    text(18, 104, 'Change in AUC from the correction, averaged over five new pairs of masks', 34, c=gray)
    s = 0
    for k, sel in enumerate(by_field(rows)):
        for j, r in enumerate(sel):
            y = 188+52*s+k*16; s += 1
            if j % 2 == 0:
                box(8, y-25, 1898, 50, light)
    lim = max(.05, math.ceil(max(abs(float(r[q])) for r in rows for q in ['square', 'scattered'])*20)/20)
    def loc(x): return 883+x/lim*680
    for x in [-lim, -lim/2, 0, lim/2, lim]:
        xx = loc(x)
        line((xx, 142), (xx, 989), navy if x == 0 else grid, 4 if x == 0 else 3)
        text(xx, 1028, signed(x, 3) if x else '0', 32, c=gray, anchor='mm')
    text(1890, 1030, 'Difference', 31, True, anchor='rm')
    s = 0
    for k, sel in enumerate(by_field(rows)):
        for j, r in enumerate(sel):
            y = 188+52*s+k*16; s += 1
            text(21, y, label(r['region']), 33, True)
            m, n = loc(float(r['square'])), loc(float(r['scattered']))
            line((m, y-7), (n, y+7), gray, 4)
            rect(n, y+7, rust, 12); dot(m, y-7, teal, 13)
            text(1890, y, signed(float(r['contrast'])), 32, anchor='rm')
    save('Figure2')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    figure1()
    figure2()
