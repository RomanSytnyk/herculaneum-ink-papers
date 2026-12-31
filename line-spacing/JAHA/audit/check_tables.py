"""Verify the revision. Run reproduce.py first. Optional argument is Line_Spacing.md."""
import sys, hashlib, csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from recheck import check,read,root
for row in read(here/'key.csv'):
    f=here/'stimuli'/('t%s_%02d.%s'%(row['test'],int(row['sheet']),'jpg' if row['test']=='1' else 'png'))
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
cases=check()
ref=read(here/'results.csv')
assert len(cases)==len(ref)==63
for p,q in zip(cases,ref):
    for k in q:
        if q[k]=='':
            assert p[k]==''
        else:
            assert abs(float(q[k])-float(p[k]))<1e-8
print('PASS. All 204 presentations accounted for. 63 non-repeat rows in results.csv.')
def counts(t):
    k=[r for r in cases if r['test']==str(t) and r['turned']=='0']
    orig=[r['error_original_pct'] for r in k if r['error_original_pct']!='']
    rev=[r['error_second_panel_pct'] for r in k if r['error_second_panel_pct']!='']
    gaps=[r['gap_between_panels_pct'] for r in k if r['gap_between_panels_pct']!='']
    n=lambda key:sum(r[key]!='' for r in k)
    within=lambda a,v:f"{sum(x<=v for x in a)}/{len(a)}"
    before=n('original_mm')
    after=n('second_panel_mm')
    return ([len(k),n('program_mm'),before,len(orig),within(orig,3),within(orig,5),
             f'{np.median(orig):.2f}%',f'{max(orig):.2f}%'],
            [f'{after}/{len(k)}',after-len(gaps),before-len(gaps),len(rev),within(rev,3),within(rev,5),
             f'{np.median(rev):.2f}% / {max(rev):.2f}%',len(gaps),within(gaps,5)])
u=counts(1)
v=counts(2)
if len(sys.argv)>1:
    text=Path(sys.argv[1]).read_text(encoding='utf-8')
    def table(name):
        table=text.split('\nTable '+name+'. ',1)[1].split('\n|',1)[1].split('\n\n',1)[0].splitlines()
        return [[s.strip() for s in x.strip('|').split('|')] for x in table[2:]]
    for i,name in enumerate(('2A','2B')):
        tbl=table(name)
        for j,(a,b) in enumerate(zip(u[i],v[i])):
            assert tbl[j][1:]==[str(a),str(b)],(name,tbl[j],a,b)
        print(f'PASS. Table {name}, {2*len(u[i])} calculated cells.')
    photos={r['object']:r for r in read(root/'expected/row_marks.csv') if r['kind']=='photo'}
    values={(r['object'],r['image']):r for r in read(root/'data/fragments_program.csv') if r['rule']=='search'}
    assert len(table('3'))==len(photos)==5
    for name,n,ph,ct,traced in table('3'):
        p=photos[name]
        assert p['rows'].split()==[n]*3 and f"{float(p['spacing']):.2f}"==ph
        def value(key):
            row=values.get((name,key))
            if row is None:return "Not tested"
            if not row['spacing']:return "—"
            return f"{float(row['spacing']):.2f}" + ('' if row['answer']=='1' else ', rejected')
        assert [ct,traced]==[value('ink map from CT'),value('letters drawn on the photograph')]
    print('PASS. Table 3, 5 fragment rows.')
