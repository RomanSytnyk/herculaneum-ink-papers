"""Recalculate the numerical results of the two depth experiments, offline."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def verify():
    hashes = (ROOT / 'inputs.sha256').read_text(encoding='utf-8').splitlines()
    for line in hashes:
        digest, name = line.split('  ', 1)
        path = ROOT / name
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Checksum failed for {name}')
    print(f'Verified {len(hashes)} files.', flush=True)


def same(x, y):
    if x == y:
        return True
    if not any(c in x for c in '.eE'):
        return False
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-7)
    except ValueError:
        return False


def compare(actual, expected):
    def read(path):
        with path.open(encoding='utf-8', newline='') as f:
            return list(csv.reader(f))
    a, b = read(actual), read(expected)
    if len(a) != len(b) or a[0] != b[0]:
        raise ValueError(f'Row count or header mismatch in {actual}')
    for i, (x, y) in enumerate(zip(b, a), start=1):
        if len(x) != len(y):
            raise ValueError(f'Column count mismatch in {actual}, line {i}')
        for k, (l, r) in enumerate(zip(x, y)):
            if not same(l, r):
                raise ValueError(f'{actual} line {i}, {b[0][k]} expected {l}, got {r}')


def check_paper(out, papers):
    """Check the printed outcome tables of one or more Markdown papers.

    Tables are found by caption, so the renumbering in the merged paper is
    safe. The merged paper prints only Tables 2-4 of this study; Tables A1,
    B1 and B2 stay covered by the expected/ comparison, which always runs.
    """
    import re
    def captioned(path):
        text = path.read_text(encoding='utf-8')
        found = {}
        for m in re.finditer(r'(?m)^Table ([0-9A-Z]+)\.?\s', text):
            b = re.search(r'(?m)(?:^\|.*\|[ \t]*(?:\n|$))+', text[m.end():m.end() + 1000])
            if not b:
                raise ValueError(f'{path.name}: no table block after caption Table {m.group(1)}.')
            found[m.group(1)] = [[s.strip() for s in row.strip().strip('|').split('|')]
                                 for row in b.group(0).splitlines()[2:]]
        return found
    def rows(name):
        with (out / (name + '.csv')).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    def fmt(x, digits=2, sign=True):
        return format(float(x), ('+' if sign else '') + '.' + str(digits) + 'f').replace('-', '−')
    def require(label, calculated, printed):
        if calculated != printed:
            for i, (x, y) in enumerate(zip(calculated, printed),1):
                if x != y:
                    raise ValueError(f'{label}, row {i}. Calculated {x}, found {y}.')
            raise ValueError(f'Row count mismatch in {label}.')
    rr = []
    for r in rows('roll/table2'):
        w = r['window']
        rr.append([{'roll_mean':'Roll mean','343':'PHerc. 343P'}.get(w,w),
                   format(int(r['triples']),',d')+(' total' if w=='roll_mean' else '')]
                  +[fmt(r[k],3,False) for k in ('rFF','rLF','rFL','rLL')])
    labels = {'nu':'ν','nu2':'ν₂','eta':'η','iota_tau':'ιτ'}
    conditions = {(r['field'],r['condition']):r for r in rows('fragment/conditions')}
    def response(k):
        return [fmt(conditions[(field,k)][j]) for field in ('nu','nu2') for j in ('fixed','refit')]
    t3rows = [[w+' µm',a+'%']+response(k) for w,a,k in [
        ('8','0','inside'),('8','25','outside25'),('8','50','outside50'),
        ('8','100','reference'),('16','100','broad')]]
    all_conditions = dict(inside='Inside only',outside25='25% on flanks',outside50='50% on flanks',
        reference='100% (reference)',half='Half peak',double='Double peak',thin='Width 4 µm',
        broad='Width 16 µm',inward='Inward 4.681 µm',outward='Outward 4.681 µm')
    b1rows = [[v]+response(k) for k,v in all_conditions.items()]
    values = {(r['field'],r['term']): '{} ({} to {})'.format(*(
        fmt(r[j]) for j in ('estimate','low','high'))) for r in rows('fragment/table4')}
    t4rows = [[labels[f]]+[values[(f,k)] for k in ('baseline','addition','total')]
              for f in ('nu','nu2')]
    fits = {(r['scan'],r['field'],r['case']):fmt(r['r'],3,False)+('∗' if int(r['passed']) else '')
            for r in rows('fragment/table_A1')}
    a1rows = [[step,labels[field]]+[fits[(s,field,k)] for k in 'ABC']
              for s,step in [('coarse','9.362'),('fine','2.215'),('mid','4.317')]
              for field in ('eta','iota_tau','nu','nu2')]
    groups = []
    for r in rows('fragment/grouped'):
        bounds = ['–'.join(fmt(float(r[k+'_'+w])*j,d,False) for w in ('low','high'))
                  for k,j,d in [('red',1,2),('rate',100,1),('drop',1,1)]]
        groups.append([labels[r['field']],r['dy']+', '+r['dx'],r['groups']]+bounds)
    for paper in papers:
        blocks = captioned(paper)
        merged = paper.name == 'Depth_Surface.md' or all(str(i) in blocks for i in range(5, 9))
        needed = ['2','3','4'] if merged else ['2','3','4','A1','B1','B2']
        supplement = paper.with_name('Depth_Supplement.md')
        if not merged and supplement.exists():
            for k, v in captioned(supplement).items():
                if k in ('B1','B2'):
                    blocks[k] = v
        missing = [n for n in needed if n not in blocks]
        if missing:
            raise ValueError(f'{paper.name}: caption not found for Table {", Table ".join(missing)}.')
        require(f'{paper.name}, Table 2',rr,blocks['2'])
        require(f'{paper.name}, Table 3',t3rows,blocks['3'])
        require(f'{paper.name}, Table 4',t4rows,blocks['4'])
        if not merged:
            require(f'{paper.name}, Table A1',a1rows,blocks['A1'])
            require(f'{paper.name}, Table B1',b1rows,blocks['B1'])
            require(f'{paper.name}, Table B2',groups,blocks['B2'])
            print(f'{paper.name}: printed rows match Tables 2, 3, 4, A1, B1 and B2.',flush=True)
        else:
            print(f'{paper.name}: printed rows match Tables 2, 3 and 4; Tables A1, B1 and B2 stay on the expected/ files.',flush=True)


def run(out):
    base = [sys.executable, '-I', '-B']
    subprocess.run(base + [ROOT / 'source/calibrate.py'], check=True)
    total = 0
    for part in ('roll', 'fragment'):
        target = out / part
        subprocess.run(base + [ROOT / part / 'run.py', target], check=True)
        reference = ROOT / 'expected' / part
        names = {p.name for p in reference.glob('*.csv')}
        if not names or names != {p.name for p in target.glob('*.csv')}:
            raise ValueError(f'File list differs in {part}')
        for name in sorted(names):
            compare(target / name, reference / name)
        total += len(names)
    if total != 20:
        raise ValueError('Expected 20 tables')
    if args.paper:
        check_paper(out, args.paper)
    print(f'PASS. Both calibration fits and {total} CSV files agree.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New directory for output. Omit for a temporary check.')
    parser.add_argument('--paper', type=Path, nargs='+', help='Also compare the printed tables in one or more Markdown papers.')
    args = parser.parse_args()
    verify()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        run(args.out.resolve())
    else:
        with tempfile.TemporaryDirectory() as d:
            run(Path(d))
