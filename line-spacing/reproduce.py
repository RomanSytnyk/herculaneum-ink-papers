"""Recalculate the results of the paper from the data in this folder. No network is needed.

    python3 -I -B reproduce.py                 recalculate and compare with expected/
    python3 -I -B reproduce.py --out results   also keep the tables
    python3 -I -B reproduce.py --paper FILE    also look for the printed numbers in the manuscript
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import spacing as sp

DATA = HERE / 'data'
DOUBLE = {('PHerc0139', 42), ('PHerc0139', 46)}   # traces that repeat a neighbouring sheet


def read(name):
    with (DATA / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def ranks(v):
    v = np.asarray(v, float)
    order = np.sort(v)
    return (np.searchsorted(order, v, 'left') + np.searchsorted(order, v, 'right') - 1) / 2


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def check_files():
    lines = (HERE / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in lines:
        digest, name = line.split('  ', 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise SystemExit('Checksum mismatch: ' + name)
    print(f'Checked {len(lines)} files.')


def areas():
    rows, out = read('areas.csv'), []
    with np.load(DATA / 'areas.npz') as z:
        for i, r in enumerate(rows):
            m = sp.measure(z[f'p{i}'].astype(float), z[f'c{i}'], z[f'q{i}'].astype(float), z[f'd{i}'], int(r['seed']))
            out.append(dict(set=r['set'], scroll=r['scroll'], winding=r['winding'], segment=r['segment'], sheet=r['sheet'], turned=r['turned'],
                            y=r['y'], x=r['x'], spacing=m['spacing'], halves=int(m['halves']), chance=int(m['chance']),
                            turn=int(m['turn']), answer=int(m['answer'])))
    return out


def two_scans():
    out = []
    with np.load(DATA / 'two_scans.npz') as z:
        for r in read('two_scans.csv'):
            e = dict(scroll=r['scroll'], winding=int(r['winding']))
            for k in 'ab':
                w = []
                if f"p{r['id']}{k}" in z:
                    for p, c in zip(z[f"p{r['id']}{k}"], z[f"c{r['id']}{k}"]):
                        ok = np.isfinite(c)
                        w.append((p[ok].astype(float), c[ok]))
                e['spacing_' + k], e['agreement_' + k] = sp.sheet_spacing(w)
            out.append(e)
    return out


def eye(test):
    marks = {}
    for r in read('counts.csv'):
        if int(r['test']) == test and not r['repeat_of']:
            v = sp.fit_grid([float(q) / float(r['px_per_mm']) for q in r['marks_px'].split()])
            marks.setdefault(int(r['sheet']), []).append(v)
    return {s: float(np.median([q for q in v if q])) if sum(q is not None for q in v) >= 2 else None
            for s, v in marks.items()}


def marked_rows(rows):
    """Spacing across the rows from the two ends of each marked line, and the number of rows."""
    if len(rows) < 3:
        return None, None, len(rows)
    q = np.array([[float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')] for r in rows])
    slope = np.median(np.arctan2(q[:, 3] - q[:, 1], q[:, 2] - q[:, 0]))
    y = np.sort(((q[:, 1] + q[:, 3]) * np.cos(slope) - (q[:, 0] + q[:, 2]) * np.sin(slope)) / 2 / float(rows[0]['px_per_mm']))
    y = [part.mean() for part in np.split(y, np.flatnonzero(np.diff(y) >= 2) + 1)]   # pieces of one row
    return sp.fit_grid(y), float(np.median(np.diff(y))) if len(y) > 2 else None, len(y)


def marks():
    group = {}
    for r in read('row_marks.csv'):
        group.setdefault((r['kind'], r['object'], r['segment']), {}).setdefault(r['counter'], []).extend([r] if r['x1'] else [])
    out = []
    for (kind, name, segment), counters in sorted(group.items()):
        v = [marked_rows(counters[c]) for c in 'ABC']
        fit = [q[0] for q in v if q[0]]
        gap = [q[1] for q in v if q[1]]
        # an even grid needs five rows; with fewer rows on a photograph the median gap is used
        value = np.median(fit) if len(fit) >= 2 else np.median(gap) if kind == 'photo' and len(gap) >= 2 else ''
        out.append(dict(kind=kind, object=name, segment=segment, rows=' '.join(str(q[2]) for q in v), spacing=value,
                        spread=100 * (max(fit) / min(fit) - 1) if len(fit) >= 2 else ''))
    return out


def calculate(out):
    N = {}
    A = areas()
    write(out / 'areas.csv', A)
    T = two_scans()
    write(out / 'two_scans.csv', T)

    for s in ('PHerc0139', 'PHerc1667'):
        k = [r for r in T if r['scroll'] == s and (s, r['winding']) not in DOUBLE
             and min(r['agreement_a'], r['agreement_b']) >= .5]
        a, b = (np.array([r['spacing_' + q] for r in k]) for q in 'ab')
        d = b / a - 1
        N[s + ' two scans: sheets'] = len(k)
        N[s + ' two scans: within 5%'] = int((abs(d) <= .05).sum())
        N[s + ' two scans: within 3%'] = int((abs(d) <= .03).sum())
        N[s + ' two scans: median difference %'] = 100 * np.median(abs(d))
        N[s + ' two scans: largest difference %'] = 100 * abs(d).max()
        if s == 'PHerc0139':
            N['PHerc0139 two scans: rank correlation'] = spearman(a, b)
            N['PHerc0139 two scans: SD between windings mm'] = ((a + b) / 2).std(ddof=1)
            N['PHerc0139 two scans: SD of the difference mm'] = (b - a).std(ddof=1)
            ratio = {int(r['winding']): float(r['height_ratio']) for r in read('mesh_ratio.csv') if r['scroll'] == s}
            v = [ratio[r['winding']] for r in k]
            N['PHerc0139 mesh ratio: lowest'], N['PHerc0139 mesh ratio: highest'] = min(v), max(v)
            narrow = {r['winding']: (r['spacing_a'] + r['spacing_b']) / 2 for r in k}

    program = {int(r['sheet']): float(r['spacing']) for r in read('test1_program.csv') if float(r['agreement']) >= .5}
    second = {int(r['sheet']): r for r in A if r['set'] == 'test2'}
    tests, E2 = [], eye(2)
    for t, e in ((1, eye(1)), (2, E2)):
        for s in sorted(e):
            p = program.get(s) if t == 1 else second[s]['spacing']
            answer = s in program if t == 1 else bool(second[s]['answer'])
            tests.append(dict(test=t, sheet=s, turned=second[s]['turned'] if t == 2 else 0,
                              eye=e[s] if e[s] else '', program='' if p is None else p, answer=int(answer)))
        k = [r for r in tests if r['test'] == t and int(r['turned']) == 0 and r['eye'] and r['answer']]
        d = np.array([abs(r['program'] / r['eye'] - 1) for r in k])
        N[f'test {t}: compared sheets'] = len(d)
        N[f'test {t}: within 3%'] = 100 * (d <= .03).mean()
        N[f'test {t}: within 5%'] = 100 * (d <= .05).mean()
        N[f'test {t}: median difference %'] = 100 * np.median(d)
        N[f'test {t}: largest difference %'] = 100 * d.max()
    write(out / 'blind_tests.csv', tests)
    k = [r for r in tests if r['test'] == 2]
    N['test 2: turned areas refused'] = sum(int(r['turned']) and not r['answer'] for r in k)
    blind = [r for r in k if not int(r['turned']) and not r['eye']]
    N['test 2: sheets without visible rows'] = len(blind)
    N['test 2: of these refused'] = sum(not r['answer'] for r in blind)
    N['test 2: visible rows but refused'] = sum(bool(r['eye']) and not r['answer'] for r in k)

    sheets = []
    for s in ('PHerc0139', 'PHerc1667', 'PHerc0172'):
        k = [r for r in A if r['set'] == 'rolls' and r['scroll'] == s and (s, int(r['winding'])) not in DOUBLE]
        by = {}
        for r in k:
            if r['answer']:
                by.setdefault((int(r['winding']), r['segment']), []).append(r['spacing'])
        by = dict(sorted(by.items()))
        value = {k: float(np.median(v)) for k, v in by.items()}
        # a winding of -1 means that the file name has no winding number
        sheets += [dict(scroll=s, winding=w if w >= 0 else '', segment=g, answers=len(by[w, g]), spacing=v)
                   for (w, g), v in value.items()]
        N[s + ': areas'], N[s + ': answered'], N[s + ': sheets with an answer'] = len(k), sum(r['answer'] for r in k), len(value)
        v = np.array(list(value.values()))
        m = {w: q for (w, g), q in value.items() if w >= 0}
        if len(m) != sum(w >= 0 for w, g in value):
            raise SystemExit('Two sheets share a winding number on ' + s)
        N[s + ': median mm'], N[s + ': lowest mm'], N[s + ': highest mm'] = np.median(v), v.min(), v.max()
        if s != 'PHerc1667':
            N[s + ': sheets with a winding number'] = len(m)
            N[s + ': rank correlation with winding'] = spearman(list(m), list(m.values()))
        if s == 'PHerc0139':
            q = np.array([abs(m[w] / narrow[w] - 1) for w in m if w in narrow])
            N['PHerc0139: windings with both results'] = len(q)
            N['PHerc0139: both results, median difference %'], N['PHerc0139: both results, largest difference %'] = 100 * np.median(q), 100 * q.max()
        if s == 'PHerc0172':
            ratio = {int(r['winding']): float(r['height_ratio']) for r in read('mesh_ratio.csv') if r['scroll'] == s}
            w = [q for q in m if q in ratio]
            N['PHerc0172: sheets with a mesh'] = len(w)
            N['PHerc0172: of these with one answer'] = sum(len(v) == 1 for (q, g), v in by.items() if q in ratio)
            N['PHerc0172: correlation on these'] = spearman(w, [m[q] for q in w])
            N['PHerc0172: correlation after stretch correction'] = spearman(w, [m[q] * ratio[q] for q in w])
    write(out / 'sheets.csv', sheets)

    k = marks()
    write(out / 'row_marks.csv', k)
    program = {(r['object'], r['image'], r['rule']): r for r in read('fragments_program.csv')}
    for r in k:
        if r['kind'] == 'photo':
            N[r['object'] + ' photograph mm'] = r['spacing']
            for image in ('ink map from CT', 'letters drawn on the photograph'):
                q = program.get((r['object'], image, 'search'))
                if q and q['spacing']:
                    N[f"{r['object']} {image} mm"] = float(q['spacing'])
                    N[f"{r['object']} {image}: difference %"] = 100 * abs(float(q['spacing']) / r['spacing'] - 1)
    N['photographs: largest spread of counters %'] = max(r['spread'] for r in k if r['kind'] == 'photo' and r['spread'] != '')
    N['turned areas with counted rows'] = sum(r['spacing'] != '' for r in k if r['kind'] == 'trap')
    G, hit, total = {}, 0, 0
    for r in read('gutters.csv'):
        if r['scroll'] == 'PHerc1667':
            G.setdefault(r['segment'], dict(a=[], b=[]))[r['map']].append(float(r['position_mm']))
    for g in G.values():
        for u, v in ((g['a'], g['b']), (g['b'], g['a'])):
            total += len(u)
            hit += sum(any(abs(x - y) <= 4 for y in v) for x in u)
    steps = [y - x for g in G.values() for x, y in zip(g['a'], g['a'][1:])]
    N['PHerc1667 columns: gaps with a partner %'] = 100 * hit / total
    N['PHerc1667 columns: smallest step mm'], N['PHerc1667 columns: largest step mm'] = min(steps), max(steps)
    for t, name in ((0, 'original'), (1, 'turned')):
        q = {}
        for r in read('presence.csv'):
            if int(r['turned']) == t:
                q.setdefault(r['scroll'], []).append(int(r['below_005']) / int(r['windows']))
        for s, v in sorted(q.items()):
            N[f'{s} rhythm found, {name} windows %'] = 100 * np.mean(v)
    write(out / 'summary.csv', [dict(name=k, value=float(v)) for k, v in N.items()])
    return N


def compare(out):
    files = sorted((HERE / 'expected').glob('*.csv'))
    if len(files) != 6:
        raise SystemExit('Expected six reference tables')
    for path in files:
        with path.open(newline='') as f, (out / path.name).open(newline='') as g:
            a, b = list(csv.reader(f)), list(csv.reader(g))
        if len(a) != len(b):
            raise SystemExit('Row count differs in ' + path.name)
        for i, (x, y) in enumerate(zip(a, b), 1):
            for u, v in zip(x, y):
                if u != v:
                    try:
                        close = math.isclose(float(u), float(v), rel_tol=1e-6, abs_tol=1e-6)
                    except ValueError:
                        close = False
                    if not close:
                        raise SystemExit(f'{path.name}, line {i}: expected {u}, got {v}')
    print(f'All {len(files)} tables agree with expected/.')


PRINTED = [
    ('PHerc. Paris 2 Fr. 143 photograph mm', 2, '| 12 | {} |'), ('PHerc. 500 P2 photograph mm', 2, '| 7 | {} | 6.40'),
    ('PHerc. Paris 2 Fr. 47 photograph mm', 2, '| 7 | {} | none'), ('PHerc. 51 Cr4 Fr8 photograph mm', 2, '| 6 | {} |'), ('PHerc. 1667 Cr1 Fr3 photograph mm', 2, '| 3 | {} |'),
    ('PHerc. Paris 2 Fr. 143 ink map from CT: difference %', 1, 'by {}% and'), ('PHerc. 500 P2 ink map from CT: difference %', 1, 'and {}%, but it refused'),
    ('PHerc. Paris 2 Fr. 143 letters drawn on the photograph: difference %', 1, 'within {}% and'), ('PHerc. 500 P2 letters drawn on the photograph: difference %', 1, 'and {}% of the count'),
    ('photographs: largest spread of counters %', 1, 'within {}% of each other'),
    ('PHerc0139 two scans: sheets', 0, 'on all {} windings'), ('PHerc0139 two scans: within 3%', 0, 'within 3% on {}.'),
    ('PHerc0139 two scans: median difference %', 1, 'median difference was {}%'), ('PHerc0139 two scans: largest difference %', 1, 'the largest {}%'),
    ('PHerc1667 two scans: median difference %', 1, 'median difference of {}%'),
    ('PHerc0139 two scans: rank correlation', 2, 'Spearman correlation {}'), ('PHerc0139 two scans: SD between windings mm', 2, 'between windings was {} mm'),
    ('PHerc0139 two scans: SD of the difference mm', 2, 'between the scans was {} mm'), ('PHerc0139 mesh ratio: lowest', 3, 'between {} and'), ('PHerc0139 mesh ratio: highest', 3, 'and {} on these windings'),
    ('test 1: compared sheets', 0, '| Compared sheets | {} |'), ('test 2: compared sheets', 0, 'all {} compared sheets'),
    ('test 1: within 3%', 0, '| Within 3% | {}% |'), ('test 1: within 5%', 0, '| Within 5% | {}% |'),
    ('test 1: median difference %', 2, '| Median difference | {}% |'), ('test 2: median difference %', 1, '| {}% |'),
    ('test 1: largest difference %', 0, '| Largest difference | {}% |'), ('test 2: largest difference %', 1, 'within {}% (Fig. 4B)'),
    ('PHerc0139: median mm', 1, 'median spacing was {} mm'), ('PHerc0139: lowest mm', 1, 'ran from {} to'), ('PHerc0139: highest mm', 1, 'to {} mm. I found no'),
    ('PHerc0139: rank correlation with winding', 2, 'correlation {}, p'), ('PHerc0139: both results, median difference %', 1, 'by {}% in the median'), ('PHerc0139: both results, largest difference %', 1, 'and by {}% at most'),
    ('PHerc0172: areas', 0, 'of {} areas from'), ('PHerc0172: answered', 0, 'answered on {} of'), ('PHerc0172: median mm', 1, 'The median was {} mm'),
    ('PHerc0172: sheets with an answer', 0, 'areas from {} sheets'), ('PHerc0172: sheets with a winding number', 0, 'on the {} sheets that have one'), ('PHerc0172: correlation on these', 2, 'correlation was {}, and'), ('PHerc0172: correlation after stretch correction', 2, 'and {} after I corrected'),
    ('PHerc1667 columns: gaps with a partner %', 0, 'Only {}% of the gaps'), ('PHerc1667 columns: smallest step mm', 0, 'was {} to'), ('PHerc1667 columns: largest step mm', 0, 'to {} mm. The median')]


def check_paper(path, N):
    text = path.read_text(encoding='utf-8')
    missing = [p.format(f'{N[k]:.{d}f}') for k, d, p in PRINTED if p.format(f'{N[k]:.{d}f}') not in text]
    if missing:
        raise SystemExit('Not found in the manuscript: ' + '; '.join(missing))
    print(f'{len(PRINTED)} printed values agree with the manuscript.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--paper', type=Path)
    parser.add_argument('--no-checksums', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.no_checksums:
        check_files()
    with tempfile.TemporaryDirectory() as tmp:
        target = args.out or Path(tmp)
        if args.out:
            target.mkdir(parents=True, exist_ok=False)
        numbers = calculate(target)
        if not args.no_checksums:
            compare(target)
        else:
            for k, v in numbers.items():
                print(f'{k}: {v:.4g}')
    if args.paper:
        check_paper(args.paper, numbers)
    print('PASS')
