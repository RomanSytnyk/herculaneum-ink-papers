"""Additional calculations for Depth_Surface. Use verify.py at the repository root."""
import csv
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEPTH = HERE.parent / 'depth-registration'
SURFACE = HERE.parent / 'surface-geometry'
NORMAL = HERE / 'normalisation'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def acquisition_rows():
    """Recover identifiers, depth pitch and energy from the released object names."""
    sources = [r['key'] for r in read(DEPTH / 'roll/data/chunks.csv')]
    sources += [r['url'] for r in read(DEPTH / 'source/sources.csv')]
    for study in ('p1v2_ct', 'p1447_ct', 'p3s4_meta'):
        path = SURFACE / 'pipeline/data' / (study + '_manifest.json')
        sources += [o['key'] for o in json.loads(path.read_text(encoding='utf-8'))['objects']]
    entries = set()
    for path in set(sources):
        name = re.search(r'PHerc0*(\d+P?\d*)/', path)
        if not name:
            continue
        scan = re.search(r'([\d.]+)um-[\d.]+m-(\d+)keV-volume-(\d{14})\.zarr/', path)
        vol = re.search(r'/volumes/(\d{14})-([\d.]+)um-[\d.]+m-(\d+)keV-masked\.zarr/', path)
        if scan:
            step, energy, uid = scan.groups()
        elif vol:
            uid, step, energy = vol.groups()
        else:
            continue
        entries.add((name[1], uid, f'{float(step):.3f}', energy))
    canvas = {m.groups() for p in sources if 'PHerc0841/' in p
              for m in [re.search(r'-on-(\d{14})-([\d.]+)um\.tifxyz/', p)] if m}
    require(('20260319124803', '2.403') in canvas, 'Missing label canvas')
    canvas_row = ('841', '20260319124803', '2.403', '77')
    require(canvas_row in entries, 'Missing label canvas acquisition')
    entries.remove(canvas_row)
    order = ['139', '343P', '500P2', '841', '1447']
    require(len(entries) == 9 and {s[0] for s in entries} == set(order),
            f'Unexpected scan inventory: {entries}')
    rows, printed = [], []
    for key in order:
        scans = sorted((s for s in entries if s[0] == key), key=lambda s: float(s[2]))
        ids = [s[1] for s in scans]
        for _, uid, step, energy in scans:
            rows.append(dict(papyrus=key, volume=uid, pitch_um=step, energy_keV=energy, role='CT'))
        if key == '841':
            ids.append('label canvas 20260319124803 at 2.403 µm')
            rows.append(dict(papyrus=key, volume='20260319124803', pitch_um='2.403',
                             energy_keV=canvas_row[3], role='label canvas'))
        printed.append(['PHerc. ' + key, '; '.join(ids), '; '.join(f'{v} ({e})' for _, _, v, e in scans)])
    return rows, printed


def flank_checks(data):
    sites = read(DEPTH / 'fragment/sites.csv')
    with np.load(DEPTH / 'fragment/flanks.npz', allow_pickle=False) as f:
        z = np.abs(f['depth'])
        x = f['profiles'].astype(np.float64)
    require(x.shape == (len(sites), 5, 15) and np.isfinite(x).all(), 'Bad flank profiles')
    require((z <= 10).sum() == 5 and (z >= 20).sum() == 8, 'Wrong depth bands')
    u = x[..., z <= 10].mean(-1) - x[..., z >= 20].mean(-1)
    base, inside, fixed, refit, original_at_refit = u.T
    require(np.array_equal(inside, fixed), 'Central addition changed')
    cells = np.array([s['cell'] for s in sites])
    selected = np.array([float(s['margin0']) <= 0 for s in sites])
    decisions = {r['field']: r for r in read(data / 'decisions.csv')}
    signs, sensitivity = [], []
    for key in ('nu', 'nu2'):
        field = np.array([s['field'] == key for s in sites])
        keep = field & selected
        positive = keep & (fixed > base)
        old = positive & (refit < base)
        new = positive & (refit < original_at_refit)
        transitions = [int(x.sum()) for x in
                       (old & new, old & ~new, new & ~old, positive & ~(old | new))]
        require(sum(transitions) == positive.sum(), 'Transition totals')
        signs.append(dict(field=key, selected=keep.sum(), initially_positive=positive.sum(),
                          refitted_negative=old.sum(), common_negative=new.sum(),
                          persisted=transitions[0], disappeared=transitions[1],
                          appeared=transitions[2], nonnegative_in_each=transitions[3]))
        rates, medians = [], []
        for cell in np.unique(cells[keep]):
            this = cells == cell
            require((this & positive).any(), 'No positive response in a selected cell')
            rates.append((old & this).sum() / (positive & this).sum())
            medians.append(np.median((refit - base)[keep & ~this]))
        omitted_rates = (np.sum(rates) - np.array(rates)) / (len(rates) - 1)
        row = decisions[key]
        for metric, value in (('accepted', keep.sum()), ('cells', len(rates)), ('positive', positive.sum()),
                              ('flips', old.sum()), ('matched_flips', new.sum()), ('rate', np.mean(rates)),
                              ('omit_low', min(medians)), ('omit_high', max(medians))):
            require(abs(float(row[metric]) - value) < 1e-7, key + ' ' + metric)
        sensitivity.append(dict(field=key, cells=len(rates), site_rate=old.sum() / positive.sum(),
            equal_cell_rate=np.mean(rates), omit_rate_low=min(omitted_rates), omit_rate_high=max(omitted_rates),
            median_before=np.median((refit - base)[field]), median_after=np.median((refit - base)[keep]),
            omit_median_low=min(medians), omit_median_high=max(medians)))
    shift = [r for r in read(data / 'figure4.csv') if r['width'] == 'shift']
    require([len(shift)] + [sum(float(r[k]) > 0 for r in shift) for k in ('fixed', 'refit')]
            == [30, 30, 16], 'Displacement control')
    return signs, sensitivity


def coverage_rows(path):
    rows = []
    results = read(path / 'estimates.csv')
    for sc in ('0841', '1447'):
        z = {r['metric']:float(r['estimate']) for r in results if r['scroll'] == sc}
        with np.load(SURFACE / 'data' / (sc + '.npz'), allow_pickle=False) as f:
            n, m = (int(f[k].sum()) for k in ('all_pos', 'all_neg'))
            i, j = (int(f[k].sum()) for k in ('written_pos', 'written_neg'))
        require((i,j) == (z['written_positive'],z['written_negative']), 'Class coverage')
        p, q = i / n, j / m
        # A recorded score wins against a missing score. Two missing scores tie.
        within = z['written_PVOL_AUC']
        area = p*q*within + p*(1-q) + 0.5*(1-p)*(1-q)
        require(abs(area - z['PVOL']) < 1e-8, 'AUC identity')
        rows.append(dict(scroll=sc, ink=n, background=m, written_ink=i, written_background=j,
                         ink_coverage=p, background_coverage=q, complete_pairs=i*j, pairs=n*m,
                         pair_coverage=p*q, coverage_term=(p-q)/2, written_auc=within, all_auc=area))
    return rows


def compare_archive(results):
    """Use the original block order, including all cross-segment pairs."""
    for sc in ['0841', '1447']:
        with np.load(SURFACE / 'data' / (sc + '.npz'), allow_pickle=False) as base, \
                np.load(NORMAL / 'counts' / f'blocks_{sc}.npz', allow_pickle=False) as new:
            sizes = np.stack([base['all_pos'], base['all_neg']])
            wins = np.stack([base['all_surface'], base['all_tangent']])
            require(np.array_equal(sizes, new['sizes']), 'Table 7 block sizes')
            for k in (0, 4):
                require(np.array_equal(wins, new['wins2'][k]), 'Table 7 block wins')
    original = {(r['scroll'], r['metric']): r for r in read(results / 'surface-geometry/estimates.csv')
                if r['table'] == '4'}
    for r in read(results / 'depth-surface/normalisation/estimates.csv'):
        if r['mode'] == 'S0':
            metric = 'surface_minus_tangent' if r['metric'] == 'gain' else r['metric']
            ref = original[r['scroll'], metric]
            for k in ('estimate', 'lower', 'upper'):
                require(abs(float(ref[k]) - float(r[k])) < 1e-9, f'Table 7A and 7B differ at {metric} {k}')


def check_paper(paper, metadata, panel):
    text = paper.read_text(encoding='utf-8')
    tables = re.findall(r'(?m)^Table ([1-8])\. ', text)
    require(tables == list('12345678'), 'Expected one caption for each of Tables 1 to 8, in order')
    start = text.index('Table 1.')
    header = text[start:text.index('Table 2.', start)]
    cols = [[c.strip() for c in r.split('|')[1:4]]
            for r in header.splitlines() if r.startswith('| PHerc.')]
    require(cols == metadata, 'Table 1 scan, pitch or energy mismatch')
    body = text[text.index('Table 7.'):text.index('Table 8.')]
    # Compare column labels and cells of panel B independently of its explanatory prose.
    blocks = re.findall(r'(?m)(?:^\|.*\|[ \t]*(?:\n|$))+', body)
    def cells(block):
        return [[c.strip() for c in line.strip().strip('|').split('|')]
                for line in block.splitlines() if line.startswith('|')]
    require(len(blocks) == 2 and cells(blocks[1]) == cells(panel),
            'Table 7B missing or different from paired calculations')
    print(f'{paper.name}: acquisition columns in Table 1 and all cells in Table 7B agree.')


def run(results, panel, paper=None):
    target = results / 'depth-surface'
    compare_archive(results)
    records, printed = acquisition_rows()
    signs, sensitivity = flank_checks(results / 'depth-registration/fragment')
    coverage = coverage_rows(results / 'surface-geometry')
    write(target / 'acquisitions.csv', records)
    write(target / 'signs.csv', signs)
    write(target / 'cells.csv', sensitivity)
    write(target / 'coverage.csv', coverage)
    summary = json.loads((SURFACE / 'pipeline/summary/coverage.json').read_text(encoding='utf-8'))
    y, x, y1, x1 = summary['bounds_y0_x0_y1_x1']
    require((y1-y)*(x1-x) == summary['pixels'] == 168000 and summary['written'] == 148213
            and summary['display_limits'] == [89, 213], 'Coverage example in the earlier report')
    require([sum(r[k] for r in signs) for k in
             ('initially_positive', 'persisted', 'disappeared', 'appeared', 'nonnegative_in_each')]
            == [973, 1, 616, 1, 355], 'Paired sign counts')
    verify_supplement(results)
    if paper:
        check_paper(paper, printed, panel)
    print('Matched 230 blocks across Tables 7A and 7B. Of 617 reversals, 616 disappeared. One new reversal.')



def supplement_rows(results):
    """Render the numeric rows of Tables S1 to S7 from the derived results."""
    d = results / 'depth-surface'
    frag = results / 'depth-registration/fragment'
    fits = {(r['field'], r['case']): float(r['r']) for r in read(frag / 'table_A1.csv')
            if r['scan'] == 'coarse'}
    fields = {'eta':'η', 'iota_tau':'ιτ', 'nu':'ν', 'nu2':'ν₂'}

    def row(*values):
        return '| ' + ' | '.join(str(v) for v in values) + ' |'

    def num(x, n=4):
        return f'{float(x):.{n}f}'.replace('-', '−')

    def interval(r):
        return ('{:+.4f} [{:+.4f}, {:+.4f}]'.format(
            *(float(r[k]) for k in ('estimate', 'lower', 'upper')))).replace('-', '−')

    registration = [row(label, *(num(fits[f, c], 3) for c in 'ABC')) for f, label in fields.items()]
    signs = [row(fields[r['field']], r['initially_positive'], r['persisted'], r['disappeared'],
                 r['appeared'], r['nonnegative_in_each']) for r in read(d / 'signs.csv')]
    cells = [row(fields[r['field']], r['cells'], f"{float(r['site_rate']):.1%}",
                 f"{float(r['equal_cell_rate']):.1%}",
                 f"{float(r['omit_rate_low']):.1%} to {float(r['omit_rate_high']):.1%}")
             for r in read(d / 'cells.csv')]
    a = {(r['scroll'], r['mode'], r['metric']): r for r in read(d / 'normalisation/estimates.csv')}
    scrolls = ('0841','1447')
    auc = [row(int(sc), mode, *(num(a[sc,mode,k]['estimate']) for k in ('surface','tangent')),
               interval(a[sc,mode,'gain'])) for sc in scrolls for mode in ('S0','J0','S1','J1')]
    pairs = {(r['scroll'], r['contrast']): r for r in read(d / 'normalisation/contrasts.csv')}
    contrasts = [row(key.replace('-', ' − '), *(interval(pairs[sc,key]) for sc in scrolls))
                 for first, key in pairs if first == '0841']
    groups = {(r['scroll'], r['padding'], r['mode']): r
              for r in read(NORMAL / 'statistics/descriptive.csv')}
    strata = []
    for sc in scrolls:
        for code, desc in (('at_most_half','Up to half'), ('over_half','Over half')):
            s = groups[sc, code, 'S0']
            strata.append(row(int(sc), desc, s['ink'], s['background'], num(s['gain']),
                              num(groups[sc,code,'J1']['gain']), s['fallback_either']))
    coverage = [row(int(r['scroll']), f"{r['written_ink']}/{r['ink']}",
                    f"{r['written_background']}/{r['background']}",
                    f"{int(r['complete_pairs']):,}/{int(r['pairs']):,}", num(r['written_auc']),
                    num(r['all_auc'])) for r in read(d / 'coverage.csv')]
    return dict(registration=registration, signs=signs, cells=cells, auc=auc,
                contrasts=contrasts, strata=strata, coverage=coverage)


def verify_supplement(results):
    text = (HERE / 'Supplement.md').read_text(encoding='utf-8')
    blocks = re.findall(r'(?m)(?:^\|.*\|[ \t]*(?:\n|$))+', text)
    rows = supplement_rows(results)
    require(len(blocks) == len(rows), 'Unexpected number of supplementary tables')
    for number, (table, lines) in enumerate(zip(blocks, rows.values()), 1):
        require(table.splitlines()[2:] == lines, f'Table S{number} differs from the calculated rows')
    print('Supplementary Tables S1 to S7 agree.')
