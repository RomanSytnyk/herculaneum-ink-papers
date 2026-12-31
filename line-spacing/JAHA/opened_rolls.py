"""Summary of the opened rolls in Section 4.5.

The table belongs to the Ancient Books Website and is not included here. Save
https://ancientbooks.papyrology.org/bookrolls-physical-features/ as an HTML file and run

    python3 -I -B opened_rolls.py PAGE.html
"""
import html
import re
import sys
import numpy as np

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
clean = lambda x: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', x))).strip()
page = open(sys.argv[1], encoding='utf-8', errors='ignore').read()
rows = [[clean(c) for c in re.findall(r'(?s)<t[hd][^>]*>(.*?)</t[hd]>', r)] for r in re.findall(r'(?s)<tr[^>]*>(.*?)</tr>', page)]
rows = [dict(zip(rows[0], r)) for r in rows[1:]]


def typical(text):
    """First number or the middle of a first range. Lower and upper limits are left out."""
    if not text or re.search('[≥≤<>]', text.split('(')[0]):
        return None
    m = re.match(r'^[*~]*\s*(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?', text)
    return None if not m else (float(m[1]) + float(m[2] or m[1])) / 2


for name, unit in (('Line spacing', 'mm'), ('Col to Col width', 'cm')):
    v = np.array([x for r in rows if 'prose' in r['Type'].lower() for x in [typical(r[name])] if x])
    print(f'{name}, prose: {len(v)} rolls, median {np.median(v):.2f} {unit}, 10-90% {np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}')
    if unit == 'mm':
        for roll, x in (('PHerc. 139', 4.897), ('PHerc. 1667', 6.712)):
            print(f'  {roll}, {x:.1f} mm: wider than {100 * (v < x).mean():.0f}% of the rolls')

dated = [(r['Date'],typical(r['Line spacing'])) for r in rows if 'prose' in r['Type'].lower() and typical(r['Line spacing'])]
earlier = [v for date,v in dated if 'BC' in date or int(re.match(r'\d+',date)[0])<=79]
print('Starting by AD 79:',len(earlier),'median',np.median(earlier),'mm. Starting later:',len(dated)-len(earlier))
