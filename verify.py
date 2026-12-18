"""Run the three numerical checks offline.

With --papers DIR, where DIR holds Ink_CT/Ink_CT.md, Depth/Depth_Focused.md, Spatial/Spatial.md and CT_Profiles/CT_Profiles.md,
the printed tables in the papers are compared as well.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def ink_tables(paper, results):
    text = paper.read_text(encoding="utf-8")
    blocks = re.findall(r'(?m)(?:^\|.*\|[ \t]*(?:\n|$))+', text)
    _, t2, t3, t4, t5 = [[[s.strip() for s in row.strip().strip('|').split('|')][1:]
                          for row in block.splitlines()[2:]] for block in blocks[:5]]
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

    def verify(n, calculated, printed):
        if calculated != printed:
            for i, (x, y) in enumerate(zip(calculated, printed),1):
                if x != y:
                    raise ValueError(f'Ink_CT Table {n}, row {i}. Calculated {x}, found {y}.')
            raise ValueError(f'Ink_CT Table {n} has a different row count.')

    verify(2, [[ci('2',s,m) for s in ids] for m in ['U0','UF','U0nat','S9','S9b','reader']],t2)
    verify(3, [[ci('3',s,m) for m in ['F','M','R_tile']] for s in ids], t3)
    counts = [format(int(data['4',s,'n']['estimate']),',') for s in ids]
    blocks = [data['4',s,'blocks']['estimate'] for s in ids]
    rows = [[f'{n} / {n}' for n in counts],blocks]
    rows.extend([[ci('4',s,m) for s in ids] for m in ['surface','tangent','surface_minus_tangent']])
    verify(4, rows, t4)
    rows = [counts]+[[ci('5',s,m) for s in ids] for m in ['PVOL','PVOL_minus_Vb','R_vol','R_vol_M']]
    covered = []
    for s, n in zip(ids,counts):
        w = int(data['5',s,'written']['estimate'])
        rate = float(data['5',s,'coverage']['estimate'])
        covered.append(f'{w:,}/{n} ({rate:.1%})')
    rows.extend([covered,[ci('5',s,'written_PVOL_minus_Vb') for s in ids]])
    verify(5, rows, t5)
    print('surface-geometry: printed data cells match Tables 2–5.',flush=True)


FOLDERS = {'depth-registration': 'Depth/Depth_Focused.md',
           'surface-geometry': 'Ink_CT/Ink_CT.md',
           'spatial-context': 'Spatial/Spatial.md',
           'ct-profiles': 'CT_Profiles/CT_Profiles.md'}


def check(out, papers=None):
    for name, paper in FOLDERS.items():
        command = [sys.executable,'-I','-B',ROOT/name/'run.py','--out',out/name]
        if papers and name != 'surface-geometry':
            command.extend(['--paper',papers/paper])
        print(f'\n{name}',flush=True)
        subprocess.run(command,check=True)
        if papers and name == 'surface-geometry':
            ink_tables(papers/paper,out/name)
    n = len(list(out.glob('*/*.csv')))+len(list(out.glob('depth-registration/*/*.csv')))
    if n != 54:
        raise ValueError(f'Expected 54 output tables and found {n}.')
    print(f'\nPASS. Four numerical checks and {n} output tables.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Save all computed files in a new directory.')
    parser.add_argument('--integrity',action='store_true',help='First check every file against SHA256SUMS.')
    parser.add_argument('--papers',type=Path,help='Folder with the three Markdown papers.')
    args = parser.parse_args()
    if args.integrity:
        lines = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
        for line in lines:
            digest, name = line.split('  ',1)
            with (ROOT / name).open('rb') as fp:
                if hashlib.file_digest(fp,'sha256').hexdigest() != digest:
                    raise ValueError('Checksum mismatch in '+name)
        print(f'Checked {len(lines)} files.',flush=True)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        check(args.out.resolve(),args.papers)
    else:
        with tempfile.TemporaryDirectory() as d:
            check(Path(d),args.papers)
