"""Draw Figures 1 and 2 of the CT Profiles paper. Figure 2 uses ct-profiles/input/partial.json.

usage: python3 -I -B figures/ct_profiles.py OUTPUT_DIR [REGULAR_TTF BOLD_TTF]
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parents[1] / 'ct-profiles' / 'input' / 'partial.json'
OUT = Path(sys.argv[1])
FONTS = sys.argv[2:4] or ['/System/Library/Fonts/Supplemental/Arial.ttf',
                          '/System/Library/Fonts/Supplemental/Arial Bold.ttf']
navy = '#142F46'; teal = '#007568'; rust = '#B44924'; gray = '#45596C'; grid = '#CCD9E0'; light = '#F1F6F8'


def font(size, b=False):
    return ImageFont.truetype(FONTS[int(b)], size)


def new(w, h):
    global im, g
    im = Image.new('RGB', (w, h), 'white')
    g = ImageDraw.Draw(im)


def text(x, y, s, size=30, b=False, c=navy, anchor='lm'):
    f = font(size, b)
    l, u, r, d = g.textbbox((x, y), s, font=f, anchor=anchor)
    assert l >= 0 and u >= 0 and r < im.width and d < im.height, (s, l, u, r, d)
    g.text((x, y), s, font=f, fill=c, anchor=anchor)


def box(x, y, w, h, lines, fill=light, edge=grid, size=28, bold_first=True):
    g.rounded_rectangle((x, y, x + w, y + h), radius=14, fill=fill, outline=edge, width=3)
    step = size + 10
    top = y + h / 2 - step * (len(lines) - 1) / 2
    for i, s in enumerate(lines):
        text(x + w / 2, top + i * step, s, size, bold_first and i == 0, navy if i == 0 else gray, 'mm')


def arrow(a, b, c=gray, w=4):
    g.line((a, b), fill=c, width=w)
    (x0, y0), (x1, y1) = a, b
    import math
    t = math.atan2(y1 - y0, x1 - x0)
    head = [(x1, y1), (x1 - 18 * math.cos(t - 0.45), y1 - 18 * math.sin(t - 0.45)),
            (x1 - 18 * math.cos(t + 0.45), y1 - 18 * math.sin(t + 0.45))]
    g.polygon(head, fill=c)


def save(name):
    with (OUT / (name + '.png')).open('xb') as f:
        im.save(f, format='PNG', dpi=(300, 300))


def figure1():
    new(1920, 980)
    box(30, 150, 380, 120, ['Local CT copy', 'Zarr v2, 128³ chunks'])
    box(30, 330, 380, 120, ['Surface coordinates', 'tifxyz or NPZ'])
    box(520, 210, 400, 180, ['Sampler', '17 depths per pixel', 'mirror, sparse or inventory'], fill='#E6F2F0', edge=teal)
    arrow((410, 210), (518, 270)); arrow((410, 390), (518, 330))
    outs = ['Intensities', 'Support', 'Complete-profile mask', 'Reason flags']
    for i, s in enumerate(outs):
        box(1040, 110 + i * 100, 380, 80, [s], size=27)
    arrow((920, 300), (1038, 300))
    box(1530, 150, 360, 150, ['Repair and joint tables', 'gain of each chunk', 'and of each pair'])
    box(1530, 380, 360, 150, ['Planner', 'best chunk or pair', 'at equal cost'], fill='#E6F2F0', edge=teal)
    arrow((1420, 450), (1528, 250)); arrow((1710, 300), (1710, 378))
    box(1530, 640, 360, 130, ['Fetch chunks', 'outside the tool'], fill='white', edge=gray)
    arrow((1710, 530), (1710, 638))
    box(1040, 640, 380, 130, ['Selective refresh', 'resample affected tiles'], fill='#E6F2F0', edge=teal)
    arrow((1530, 705), (1422, 705)); arrow((1230, 640), (1230, 512))
    box(520, 640, 400, 130, ['Per-depth mask', '1 measured, 0 missing'])
    g.line(((1040, 450), (720, 450), (720, 600)), fill=gray, width=4); arrow((720, 600), (720, 638))
    box(30, 640, 380, 130, ['Villa flat inference', 'proposed mask option'], fill='white', edge=gray)
    arrow((520, 705), (412, 705))
    text(30, 60, 'Inputs', 30, True, gray)
    text(520, 60, 'Sampling', 30, True, gray)
    text(1040, 60, 'Output group', 30, True, gray)
    text(1530, 60, 'Planning', 30, True, gray)
    text(30, 880, 'CT Profiles fills nothing and downloads nothing. Validity comes from the reason flags.', 30, c=gray)
    save('Figure1')


def figure2():
    rows = json.loads(DATA.read_text(encoding='utf-8'))
    names = {'w00': 'PHerc. 841', 'w060': 'PHerc. 1447', '0800': 'PHerc. 800'}
    new(1920, 760)
    text(18, 42, 'Changed scores under two fill rules', 43, True)
    text(18, 100, 'Share of complete pixels whose 8-bit reader-v3 score changed for the same withheld chunk', 32, c=gray)
    g.rectangle((470, 160, 500, 190), fill=rust); text(515, 175, 'Two-dimensional mask', 30)
    g.rectangle((900, 160, 930, 190), fill=teal); text(945, 175, 'Per-depth mask', 30)

    def x(u): return 470 + 1100 * u
    for t in (0, .25, .5, .75, 1):
        g.line((x(t), 230, x(t), 680), fill=grid, width=3)
        text(x(t), 712, f'{100 * t:.0f}%', 30, c=gray, anchor='mm')
    for i, k in enumerate(('w00', 'w060', '0800')):
        r = rows[k]
        y = 280 + i * 140
        text(18, y + 18, names[k], 32, True)
        text(18, y + 58, f"{r['n']:,} complete pixels", 26, c=gray)
        share = r['stock']['changed_tiff'] / r['n']
        g.rectangle((x(0), y, x(share), y + 36), fill=rust)
        text(x(share) + 14, y + 18, f"{r['stock']['changed_tiff']:,} ({100 * share:.1f}%)", 28, True, rust)
        masked = r['masked']['changed_tiff']
        g.rectangle((x(0), y + 50, x(0) + 6, y + 86), fill=teal)
        text(x(0) + 20, y + 68, f'{masked:,} (0.0%)', 28, True, teal)
    save('Figure2')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    figure1()
    figure2()
