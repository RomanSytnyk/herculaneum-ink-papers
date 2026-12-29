"""Recalculate the study tables on a CPU. Add --paper to compare Depth_Surface.md."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def table_after(name, text, paper):
    m = re.search(r'(?m)^Table ' + name + r'\.?\s', text)
    if not m:
        raise ValueError(f'{paper.name}: caption Table {name} not found.')
    b = re.search(r'(?m)(?:^\|.*\|[ \t]*(?:\n|$))+', text[m.end():m.end() + 1000])
    if not b:
        raise ValueError(f'{paper.name}: no table block after caption Table {name}.')
    return [[s.strip() for s in row.strip().strip('|').split('|')][1:]
            for row in b.group(0).splitlines()[2:]]


def ink_tables(paper, results, names=('2', '3', '4', '5')):
    text = paper.read_text(encoding="utf-8")
    caps = dict(zip(('2', '3', '4', '5'), names))
    t2, t3, t4, t5 = (table_after(caps[n], text, paper) for n in ('2', '3', '4', '5'))
    with (results / 'estimates.csv').open(encoding='utf-8', newline='') as fp:
        data = {(r['table'],r['scroll'],r['metric']):r for r in csv.DictReader(fp)}
    ids = ('0841','1447')

    def ci(table, scroll, metric):
        if (table,scroll,metric)==('2','1447','UF') or (table,scroll,metric)==('2','1447','U0'):
            return '—'
        r = data[table,scroll,metric]
        spec = '+.3f' if 'minus' in metric else '.3f'
        return '{} [{}, {}]'.format(*(format(float(r[k]),spec).replace('-','−')
                                      for k in ('estimate','lower','upper')))

    def verify(cap, calculated, printed):
        if calculated != printed:
            for i, (x, y) in enumerate(zip(calculated, printed),1):
                if x != y:
                    raise ValueError(f'{paper.name}, Table {cap}, row {i}. Calculated {x}, found {y}.')
            raise ValueError(f'{paper.name}, Table {cap} has a different row count.')

    verify(caps['2'], [[ci('2',s,m) for s in ids] for m in ['U0','UF','U0nat','S9','S9b','reader']],t2)
    verify(caps['3'], [[ci('3',s,m) for m in ['F','M','R_tile']] for s in ids], t3)
    counts = [format(int(data['4',s,'n']['estimate']),',') for s in ids]
    blocks = [data['4',s,'blocks']['estimate'] for s in ids]
    rows = [[f'{n} / {n}' for n in counts],blocks]
    rows.extend([[ci('4',s,m) for s in ids] for m in ['surface','tangent','surface_minus_tangent']])
    verify(caps['4'], rows, t4)
    rows = [counts]+[[ci('5',s,m) for s in ids] for m in ['PVOL','PVOL_minus_Vb','R_vol','R_vol_M']]
    covered = []
    for s, n in zip(ids,counts):
        w = int(data['5',s,'written']['estimate'])
        rate = float(data['5',s,'coverage']['estimate'])
        covered.append(f'{w:,}/{n} ({rate:.1%})')
    rows.extend([covered,[ci('5',s,'written_PVOL_minus_Vb') for s in ids]])
    verify(caps['5'], rows, t5)
    print(f'{paper.name}: printed data cells match Tables {", ".join(names)}.',flush=True)


DEPTH = 'depth-registration'
SURFACE = 'surface-geometry'
MERGED = ROOT / 'depth-surface'
PAPERS = {DEPTH: 'Depth/Depth_Focused.md', SURFACE: 'Ink_CT/Ink_CT.md',
          'spatial-context': 'Spatial/Spatial.md', 'ct-profiles': 'CT_Profiles/CT_Profiles.md'}


def run_python(script, *args, capture=False):
    return subprocess.run([sys.executable, '-I', '-B', script, *args], check=True,
                          stdout=subprocess.PIPE if capture else None, text=True,
                          encoding='utf-8').stdout


def merged_checks(out, paper):
    import runpy
    target = out / 'depth-surface'
    target.mkdir()
    folder = MERGED / 'normalisation'
    run_python(folder / 'verify.py', folder / 'counts', folder / 'statistics',
               '--out', target / 'normalisation')
    panel = run_python(folder / 'panel.py', target / 'normalisation', capture=True)
    (target / 'table7b.md').write_text(panel, encoding='utf-8')
    runpy.run_path(str(MERGED / 'checks.py'))['run'](out, panel, paper)
    run_python(MERGED / 'method/test_paired_inputs.py')


def additional_checks(out, paper):
    """Repeat Section 3.2 and Table 9, then check all contrasts behind Figure 7."""
    windows = out / DEPTH / 'roll/other_windows'
    run_python(ROOT / DEPTH / 'roll/other_windows/run.py', windows)
    series = []
    for path in (windows.parent / 'figure2a.csv', windows / 'shuffle.csv'):
        with path.open(encoding='utf-8', newline='') as stream:
            series.extend(csv.DictReader(stream))
    missed = sorted(r['window'] for r in series if float(r['gap']) < 0.10)
    if (len(series) != 10 or len({r['window'] for r in series}) != 10 or
            missed != ['w033', 'w035', 'w039', 'w047'] or
            any(int(r['repeats']) != 32 or float(r['gap']) <= 0 or
                abs(float(r['independent'])) > 0.05 or
                max(float(r['coupled_Q']), float(r['independent_Q'])) >= 0 for r in series)):
        raise ValueError('Section 3.2: shuffle results differ')
    print('Shared offsets: 10 windows, 320 shuffles. Below 0.10: ' + ', '.join(missed), flush=True)
    extra = MERGED / 'additional'
    arguments = ['--out', out / 'depth-surface/table9.csv']
    if paper:
        arguments.extend(['--paper', paper])
    run_python(extra / 'table9.py', *arguments)
    run_python(extra / 'draw.py', '--check-only')


def check(out, args):
    paper = args.paper
    dedicated = (ROOT / 'STUDY.md').is_file() and not (ROOT / 'spatial-context').exists()
    short = dedicated or args.study == 'depth-surface' or paper is not None
    modules = [DEPTH, SURFACE] if short else list(PAPERS)
    older = {}
    if args.papers:
        older = {k: args.papers / PAPERS[k] for k in modules if (args.papers / PAPERS[k]).is_file()}
        merged = args.papers / 'Merged/Depth_Surface.md'
        if merged.is_file():
            paper = merged
        if not older and not paper:
            raise ValueError('No matching Markdown papers in the supplied directory')
    if paper and not paper.is_file():
        raise FileNotFoundError(paper)
    if paper:
        paper = paper.resolve()
    # The archived draft predates panel B. Only --papers allows that exact file.
    early = (args.papers and paper and hashlib.sha256(paper.read_bytes()).hexdigest() ==
             '62784533a7759f4a76edc41047548395ffad43e47168b6ad1df5c3853abdc162')
    for name in modules:
        command = ['--out', out / name]
        found = [older[name]] if name in older else []
        if name == DEPTH and paper:
            found.append(paper)
        if found and name != SURFACE:
            command.extend(['--paper', *[p.resolve() for p in found]])
        print(f'\n{name}', flush=True)
        run_python(ROOT / name / 'run.py', *command)
        if name == SURFACE:
            if found:
                ink_tables(found[0], out / name)
            if paper:
                ink_tables(paper, out / name, names=('5','6','7','8'))
    print('\ndepth-surface', flush=True)
    if early:
        print('Earlier draft. Checked Tables 2–8, panel A of Table 7 only. Panel B is absent.')
    merged_checks(out, None if early else paper)
    table9_paper = paper
    if args.papers and paper and not re.search(r'(?m)^Table 9\.', paper.read_text(encoding='utf-8')):
        print('Earlier manuscript without Table 9. Checking archived counts only for this table.')
        table9_paper = None
    additional_checks(out, table9_paper)
    total = sum(1 for _ in out.rglob('*.csv'))
    expected = 43 if short else 67
    if total != expected:
        raise ValueError(f'Expected {expected} output tables and found {total}')
    files = len(older) + int(bool(paper))
    prefix = 'Depth_Surface' if short else 'All studies'
    print(f'PASS. {prefix}. {total} recalculated CSV files. Markdown files checked: {files}.')


def integrity():
    rows = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    seen = set()
    for line in rows:
        digest, name = line.split('  ', 1)
        if name in seen or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('Invalid inventory path: ' + name)
        seen.add(name)
        with (ROOT / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError('Checksum mismatch in ' + name)
    if not {'verify.py', 'depth-surface/checks.py', 'depth-surface/normalisation/verify.py',
            'depth-surface/additional/table9.py', 'depth-surface/additional/table9.csv',
            'depth-surface/additional/draw.py', 'depth-registration/roll/other_windows/run.py'} <= seen:
        raise ValueError('Incomplete inventory')
    print(f'Checked {len(rows)} files.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integrity', action='store_true', help='Check SHA256SUMS first')
    parser.add_argument('--out', type=Path, help='Keep results in a new directory')
    parser.add_argument('--study', choices=['depth-surface'], help='Run just the combined study')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--paper', type=Path, help='Check the current combined Markdown manuscript')
    group.add_argument('--papers', type=Path, help='Directory of Markdown manuscripts, including earlier drafts')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Use Python without -O')
    if args.integrity:
        integrity()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        check(args.out.resolve(), args)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            check(Path(temporary), args)
