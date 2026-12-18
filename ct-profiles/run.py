"""Recalculate the tables and printed values of the CT Profiles paper from the pinned data files.

usage: python3 -I -B run.py [--out DIR] [--paper PATH/TO/CT_Profiles.md]
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
IN = ROOT / 'input'


def require(ok, message):
    if not ok:
        raise SystemExit('FAIL  ' + message)


def check_inputs():
    lines = (ROOT / 'inputs.sha256').read_text(encoding='utf-8').splitlines()
    for line in lines:
        digest, name = line.split('  ', 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, 'checksum of ' + name)
    print(f'Verified {len(lines)} input files.')


def table(name):
    with (IN / (name + '.csv')).open(newline='', encoding='utf-8') as fp:
        return list(csv.DictReader(fp))


def grouped_sum(rows, keys, repeats):
    fields = sorted({r['field'] for r in rows})
    groups = [[r for r in rows if r['field'] == f] for f in fields]
    require(all(len(g) == repeats for g in groups), 'repeat count')
    return {k: sum(mean(float(r[k]) for r in g) for g in groups) for k in keys}


def n(x):
    return f'{x:,}'


def auc(ink, p):
    """Pairwise ROC AUC with half credit for ties."""
    from bisect import bisect_left, bisect_right
    pos = [v for v, k in zip(p, ink) if k]
    neg = sorted(v for v, k in zip(p, ink) if not k)
    return sum(bisect_left(neg, v) + bisect_right(neg, v) for v in pos) / (2 * len(pos) * len(neg))


def compute():
    sampling, timing, export = table('sampling'), table('timing'), table('export')
    pairs, holdout = table('pairs'), table('holdout')
    require((len(sampling), len(timing), len(export), len(pairs), len(holdout)) == (8, 48, 16, 96, 12), 'row counts')
    require(len(table('label_points')) == 354, 'label points')
    partial = json.loads((IN / 'partial.json').read_text(encoding='utf-8'))
    results = json.loads((IN / 'results.json').read_text(encoding='utf-8'))
    magnitude = json.loads((IN / 'magnitude.json').read_text(encoding='utf-8'))
    demo = json.loads((IN / 'demo.json').read_text(encoding='utf-8'))
    out, values = {}, {}

    modes = demo['modes']
    out['table1'] = [['Mirror', n(modes['mirror']['complete']), n(modes['mirror']['samples'])],
                     ['Sparse', n(modes['sparse']['complete']), n(modes['sparse']['samples'])],
                     ['Inventory', n(modes['inventory']['complete']), n(modes['inventory']['samples'])]]
    values['sparse_overcount'] = f"{modes['sparse']['complete'] - modes['inventory']['complete']} profiles"
    values['mirror_excluded'] = f"{modes['inventory']['complete'] - modes['mirror']['complete']} profiles"
    values['pair'] = f"{demo['pair_joint_gain']} profiles together"

    follow = [r for r in timing if r['stage'] == 'followup']
    every = grouped_sum(follow, ['vc', 'fill', 'native_final'], 4)
    scrolls = grouped_sum([r for r in follow if '343P' not in r['field']], ['vc', 'fill'], 4)
    raw = grouped_sum([r for r in holdout if r['codec'] == 'raw'], ['vc', 'fill', 'native'], 2)
    blosc = grouped_sum([r for r in holdout if r['codec'] == 'blosc'], ['vc', 'fill', 'native'], 2)
    out['table2'] = [['Eight benchmark windows'] + [f'{every[k]:.3f} s' for k in ('vc', 'fill', 'native_final')],
                     ['Three further windows, uncompressed'] + [f'{raw[k]:.3f} s' for k in ('vc', 'fill', 'native')],
                     ['Three further windows, Blosc Zstd'] + [f'{blosc[k]:.3f} s' for k in ('vc', 'fill', 'native')]]
    values['fill_reduction'] = f"{100 * (1 - every['fill'] / every['vc']):.1f}% less time"
    values['scroll_reduction'] = f"{100 * (1 - scrolls['fill'] / scrolls['vc']):.1f}%"
    values['raw_reduction'] = f"{100 * (1 - raw['fill'] / raw['vc']):.1f}% with uncompressed"
    values['blosc_reduction'] = f"{100 * (1 - blosc['fill'] / blosc['vc']):.1f}% with Blosc"
    w00 = [r for r in follow if r['field'] == '768_w00']
    values['w00_vc'] = f"{1000 * mean(float(r['vc']) for r in w00):.1f} ms"
    values['w00_fill'] = f"{1000 * mean(float(r['fill']) for r in w00):.1f} ms"
    wins = sum(sum(float(r['fill']) - float(r['vc']) for r in follow if r['field'] == f) < 0
               for f in {r['field'] for r in follow})
    require(wins == 7, 'windows where zero fill was faster')
    init = grouped_sum([r for r in timing if r['stage'] == 'initial' and r['field'].startswith('768_')],
                       ['python', 'native_initial'], 2)
    values['native_speedup'] = f"{init['python'] / init['native_initial']:.2f} times faster"
    full = grouped_sum(export, ['python', 'native', 'refresh', 'fresh_bytes', 'refresh_bytes'], 2)
    values['export_python'] = f"{full['python']:.3f} s"
    values['export_native'] = f"{full['native']:.3f} s"
    values['refresh_time'] = f"{full['refresh']:.3f} s"
    values['refresh_speedup'] = f"{full['native'] / full['refresh']:.2f}-fold"
    values['fresh_mib'] = f"{full['fresh_bytes'] / 2**20:,.0f} MiB"
    values['refresh_mib'] = f"{full['refresh_bytes'] / 2**20:,.0f} MiB"
    first = [r for r in export if r['trial'] == '1']
    for r in export:
        require(int(r['after']) - int(r['before']) == int(r['predicted']) == int(r['recovered']), 'restored gain')
        require(r['refresh_matches'] == 'True' and float(r['refresh_max']) == 0, 'refresh agreement')
    values['restored'] = n(sum(int(r['recovered']) for r in first)) + ' profiles'
    sampled = sum(int(r['sampled']) for r in first)
    values['tiles'] = f"{sampled} of {sampled + sum(int(r['reused']) for r in first)} tiles"

    keys = ('samples', 'observed', 'inside_absent', 'outside')
    sums = {k: sum(int(r[k]) for r in sampling) for k in keys}
    require(sums['samples'] == sums['observed'] + sums['inside_absent'] + sums['outside'], 'sample partition')
    for k in keys:
        values['samples_' + k] = n(sums[k])
    values['mae'] = f"{sum(float(r['common_mae']) * int(r['observed']) for r in sampling) / sums['observed']:.5f}"
    values['max_error'] = f"maximum of {max(float(r['common_max']) for r in sampling):.3f}"
    values['native_python'] = f"{max(float(r['python_max']) for r in sampling):.8f}"
    values['nonzero_fill'] = n(sum(int(r['nonzero_if_filled']) for r in holdout if r['codec'] == 'raw' and r['trial'] == '1'))

    rows = [('Most affected samples', 'samples'), ('Most affected profiles', 'profiles'),
            ('Largest single-chunk gains', 'alone'), ('Exact pair search', 'best_pair')]
    for r in pairs:
        require(int(r['best_pair']) == int(r['exhaustive']) ==
                max(int(r[k]) for k in ('samples', 'profiles', 'alone', 'best_pair')), 'exact pair search')
    total = {k: sum(int(r[k]) for r in pairs) for _, k in rows}
    better = {k: sum(int(r['best_pair']) > int(r[k]) for r in pairs) for _, k in rows}
    out['table3'] = [[label, n(total[k]), str(better[k])] for label, k in rows]
    values['reloads'] = f"all {sum(int(r['actual_reloads']) for r in pairs)} restored pairs in {len(pairs)} simulated outages"
    values['gain_samples'] = f"{100 * (total['best_pair'] / total['samples'] - 1):.1f}%"
    values['gain_profiles'] = f"{100 * (total['best_pair'] / total['profiles'] - 1):.1f}% higher"
    values['gain_alone'] = f"{100 * (total['best_pair'] / total['alone'] - 1):.3f}%"
    values['ties'] = f"in {len(pairs) - better['alone']} outages"

    names = {'w00': 'PHerc. 841', 'w060': 'PHerc. 1447', '0800': 'PHerc. 800'}
    out['table4'] = [[names[k], n(v['n']), n(v['samples']), n(v['stock']['changed_tiff']),
                      n(v['masked']['changed_tiff']), f"{v['stock']['mean_abs_change']:.5f}"]
                     for k, v in partial.items()]
    count = sum(v['n'] for v in partial.values())
    values['changed'] = f"{n(sum(v['stock']['changed_tiff'] for v in partial.values()))} of {n(count)}"
    values['mean_change'] = f"{sum(v['stock']['mean_abs_change'] * v['n'] for v in partial.values()) / count:.5f}"
    values['above_001'] = n(sum(v['gt_0_01'] for v in magnitude.values()))
    values['above_005'] = n(sum(v['gt_0_05'] for v in magnitude.values()))
    values['stress'] = n(sum(v['stock']['changed_tiff'] for v in results.values()))
    require(all(v['masked']['changed_tiff'] == 0 for v in list(partial.values()) + list(results.values())), 'per-depth mask')
    gains = [results[k]['profile'] for k in ('w00', 'w060', '0800')]
    require(all(g['predicted'] == g['recovered'] for g in gains), 'flat restoration')
    values['flat_gains'] = f"{n(gains[0]['predicted'])}, {n(gains[1]['predicted'])} and {n(gains[2]['predicted'])}"
    values['flat_tiles'] = f"{sum(g['tiles'] for g in gains)} of {3 * 16} tiles"

    out['table5'] = []
    points = table('label_points')
    for k in ('w00', 'w060'):
        sel = [r for r in points if r['field'] == k]
        ink = [r['ink'] == '1' for r in sel]
        cols = ('p_two_dimensional', 'p_per_depth', 'p_restored')
        aucs = [auc(ink, [float(r[c]) for r in sel]) for c in cols]
        briers = [sum((float(r[c]) - y) ** 2 for r, y in zip(sel, ink)) / len(sel) for c in cols]
        lab = results[k]['labels']
        require((len(sel), sum(ink)) == (lab['n'], lab['ink']), 'label counts')
        require(all(abs(a - lab['auc'][m]) < 1e-12 for a, m in zip(aucs, ('stock', 'masked', 'reference'))), 'label AUC')
        out['table5'].append([names[k], f'{sum(ink)} / {len(sel) - sum(ink)}'] +
                             [f'{a:.4f}' for a in aucs] + [f'{b:.4f}' for b in briers])
    values['restored_auc'] = (f"{results['w00']['labels']['auc']['reference']:.3f} and "
                              f"{results['w060']['labels']['auc']['reference']:.3f}")
    for k, digits in (('w00', 4), ('w060', 4)):
        s, m = results[k]['stock']['mae_to_restored'], results[k]['masked']['mae_to_restored']
        values['mae_' + k] = f"from {s:.{digits}f} to {m:.{digits}f}"
    s, m = results['0800']['stock']['mae_to_restored'], results['0800']['masked']['mae_to_restored']
    values['mae_0800'] = f"from {s:.5f} to {m:.5f}"
    return out, values


def write(out, values, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name, rows in out.items():
        with (folder / (name + '.csv')).open('w', newline='', encoding='utf-8') as fp:
            csv.writer(fp, lineterminator='\n').writerows(rows)
    with (folder / 'values.csv').open('w', newline='', encoding='utf-8') as fp:
        w = csv.writer(fp, lineterminator='\n')
        w.writerow(['name', 'printed'])
        w.writerows(sorted(values.items()))


def compare(folder):
    for f in sorted((ROOT / 'expected').glob('*.csv')):
        require((folder / f.name).read_bytes() == f.read_bytes(), 'expected ' + f.name)
    print(f"PASS. {len(list((ROOT / 'expected').glob('*.csv')))} recalculated CSV files match the reference tables.")


def check_paper(path, out, values):
    text = path.read_text(encoding='utf-8')
    blocks = re.findall(r'(?m)(?:^\|.*\|[ \t]*(?:\n|$))+', text)
    require(len(blocks) == 5, 'five tables in the paper')
    rows = [[[c.strip() for c in line.strip().strip('|').split('|')] for line in b.splitlines()[2:]] for b in blocks]
    pick = {'table1': (0, [0, 2, 3]), 'table2': (1, None), 'table3': (2, None), 'table4': (3, None), 'table5': (4, None)}
    for name, (i, cols) in pick.items():
        printed = [[r[c] for c in cols] if cols else r for r in rows[i]]
        require(printed == out[name], f'paper {name}: {printed} vs {out[name]}')
    prose = re.sub(r'(?m)^\|.*\|[ \t]*$', '', text)
    missing = [f'{k}: {v}' for k, v in values.items() if v not in prose]
    require(not missing, 'values not found in the text: ' + '; '.join(missing))
    print(f'All five tables and {len(values)} printed values agree with the manuscript.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write the recalculated tables to a new directory.')
    parser.add_argument('--paper', type=Path, help='Also compare the tables and printed values with the Markdown paper.')
    args = parser.parse_args()
    check_inputs()
    out, values = compute()
    if args.out:
        write(out, values, args.out)
        compare(args.out)
    else:
        with tempfile.TemporaryDirectory() as d:
            write(out, values, Path(d) / 'out')
            compare(Path(d) / 'out')
    if args.paper:
        check_paper(args.paper, out, values)


if __name__ == '__main__':
    main()
