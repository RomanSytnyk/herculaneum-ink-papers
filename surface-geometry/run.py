"""Recalculate the study statistics from the supplied aggregate data."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile

for name in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
SCROLLS=['0841','1447']
estimates=[]

def load(file):
    with np.load(DATA/file, allow_pickle=False) as f:
        return {k:f[k] for k in f}

def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def save(name, table):
    with (out/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
        wr=csv.DictWriter(f, fieldnames=table[0], lineterminator='\n')
        wr.writeheader()
        for row in table:
            wr.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})

def record(table, sc, field, arr):
    """Estimate at index 0, paired bootstrap draws thereafter."""
    x=np.atleast_1d(arr)
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975],method='linear') if x.size>1 else ('','')
    estimates.append(dict(table=table,scroll=sc,metric=field,estimate=x[0],lower=lo,upper=hi))
    return float(x[0])

def weights(n, seed=None, group=None, rng=None):
    if rng is None:
        rng=np.random.default_rng(seed)
    if group is None:
        group=np.arange(n)
    m=np.unique(group).size
    assert group.min()==0 and group.max()==m-1
    picks=rng.integers(m,size=(2000,m))
    w=np.zeros((2001,m))
    w[0]=1
    np.add.at(w[1:], (np.arange(2000)[:,None],picks),1)
    return w[:,group]

def auc(z, w, key, prefix=''):
    p,q,C=[z[prefix+k] for k in ('pos','neg',key)]
    assert C.shape==(len(p),len(q)) and len(p)==len(q)==w.shape[1]
    assert np.all((C>=0)&(C<=2*np.outer(p,q)))
    denominator=2*(w@p)*(w@q)
    assert np.all(denominator>0)
    # Row i is the ink block. Column j is the background block.
    return ((w@C)*w).sum(axis=1)/denominator

def full(sc):
    z=load(sc+'_full.npz')
    z['pos'],z['neg']=z.pop('p'),z.pop('q')
    assert z['pos'].sum()==z['neg'].sum()==1500
    n=len(z['pos'])
    assert n==dict(zip(SCROLLS,(125,152)))[sc]
    w=weights(n,20261213 if sc=='0841' else 20261231)
    for k in ['U0','UF','U0nat','S9','S9b']:
        if k not in z:
            assert sc=='1447' and k in ('U0','UF')
            continue
        record('2',sc,k,auc(z,w,k))
    w=weights(n,20261218 if sc=='0841' else 20261230)
    for k in ['reader','reverse']:
        record('2',sc,k,auc(z,w,k))
    f,m=[auc(z,w,k) for k in ['F','M']]
    record('3',sc,'F',f)
    record('3',sc,'M',m)
    return record('3',sc,'R_tile',(m-.5)/(f-.5))

def local(sc):
    z=load(sc+'.npz')
    mapping=load(sc+'_groups.npz')
    p,q=z['all_pos'],z['all_neg']
    total=p.sum()+q.sum()
    n=len(p)
    assert (total,n)==((3000,125) if sc=='0841' else (861,105))
    record('4',sc,'n',total)
    record('4',sc,'blocks',n)
    for factor in (1,2,4):
        group=None if factor==1 else mapping[str(factor)]
        record('S2',sc,'groups_'+str(factor),n if factor==1 else len(np.unique(group)))
        w=weights(n,20261244,group)
        x,y=[auc(z,w,k,'all_') for k in ('surface','tangent')]
        if factor==1:
            record('4',sc,'surface',x)
            record('4',sc,'tangent',y)
            gain=record('4',sc,'surface_minus_tangent',x-y)
            passed=gain>=.03 and estimates[-1]['lower']>0
        record('S2',sc,'PTAN_'+str(factor),x-y)
        w=weights(n,20261243,group)
        a,b=[auc(z,w,k,'all_') for k in ('PVOL','Vb')]
        record('S2',sc,'PVOL-Vb_'+str(factor),a-b)
        if factor==1:
            m=auc(z,w,'M','all_')
            record('5',sc,'PVOL',a)
            record('5',sc,'PVOL_minus_Vb',a-b)
            ratio=record('5',sc,'R_vol',(a-.5)/(b-.5))
            record('5',sc,'R_vol_M',(a-.5)/(m-.5))
    # Restrict to points with a score. These use their own order of blocks.
    w=weights(len(z['written_pos']),20261243)
    a,b=[auc(z,w,k,'written_') for k in ('PVOL','Vb')]
    record('5',sc,'written_PVOL_minus_Vb',a-b)
    for k,v in [('PVOL',a),('Vb',b)]:
        record('S3',sc,'written_'+k+'_AUC',v[0])
    tp,tn=z['written_pos'].sum(),z['written_neg'].sum()
    record('5',sc,'written',tp+tn)
    record('5',sc,'coverage',(tp+tn)/total)
    for name,val in [('positive',tp),('negative',tn)]:
        record('S3',sc,'written_'+name,val)
    u,v=tp/p.sum(),tn/q.sum()
    record('S3',sc,'pair_coverage',u*v)
    record('S3',sc,'coverage_term',.5*(u-v))
    derived=record('S3',sc,'auc_from_coverage',.5+u*v*(a[0]-.5)+.5*(u-v))
    assert abs(derived-auc(z,np.ones((1,n)),'PVOL','all_')[0])<1e-12
    if sc=='1447':
        for j,seg in enumerate(['w058','w060']):
            w=(mapping['segment']==j)[None,:].astype(float)
            for tag,k,h in [('PTAN','surface','tangent'),('PVOL-Vb','PVOL','Vb')]:
                record('S2',sc,tag+'_'+seg,auc(z,w,k,'all_')-auc(z,w,h,'all_'))
    # Same points and blocks with the originally planned seeds for Vb.
    w=weights(n,20261227 if sc=='0841' else 20261232)
    b,m=[auc(z,w,k,'all_') for k in ('Vb','M')]
    record('S5',sc,'M',m[0])
    record('S5',sc,'Vb',b)
    geom=record('S5',sc,'R_geom',(b-.5)/(m-.5))
    if sc=='0841':
        w=weights(n,20261226)
        b,m=[auc(z,w,k,'all_') for k in ('Vb','M')]
        record('S5',sc,'Vb_initial_seed',b)
        record('S5',sc,'R_geom_initial_seed',(b-.5)/(m-.5))
    counts=json.loads((DATA/(sc+'_counts.json')).read_text(encoding='utf-8'))
    w=weights(n,20261225)
    for k,raw in counts['ridges'].items():
        record('S5',sc,'m7_within_'+k,(w@raw)/(w@(p+q)))
    record('S5',sc,'seed_rate',counts['seeds']/total)
    rng=np.random.default_rng(20261241)
    rng.bit_generator.state=counts['orientation_state']
    ok,bad,abstain=np.asarray(counts['orientation'])
    w=weights(len(ok),rng=rng)
    assert (ok+bad+abstain).sum()==total
    record('S5',sc,'vote',(w@(ok+.5*abstain))/(w@(ok+bad+abstain)))
    record('S5',sc,'decided_crops',sum(ok+bad>0))
    record('S5',sc,'majority_correct',sum(ok>bad))
    hist=counts['mask_histogram']
    values=np.repeat([int(k) for k in hist],list(hist.values()))
    assert len(values)==total and min(values)>=1024 and max(values)<=384**2
    record('S6',sc,'median_common',np.median(values)/384**2)
    for field,t in [('below',values<73728),('equal',values==73728),('above',values>73728)]:
        record('S6',sc,field,sum(t))
    # Every mixed block contributes to the local comparisons.
    keep=(p*q)>0
    d=(z['all_surface'].astype(float)-z['all_tangent']).diagonal()[keep]
    den=(p*q)[keep]
    k=len(d)
    record('S7',sc,'mixed',k)
    record('S7',sc,'all_pairs',p.sum()*q.sum())
    record('S7',sc,'local_pairs',den.sum())
    record('S7',sc,'local_pair_weighted',d.sum()/(2*den.sum()))
    draw=np.random.default_rng(41173).integers(k,size=(10000,k))
    local_values=d/(2*den)
    record('S7',sc,'local_block_mean',np.r_[local_values.mean(),local_values[draw].mean(axis=1)])
    w=1-np.eye(n)
    omit=auc(z,w,'surface','all_')-auc(z,w,'tangent','all_')
    record('S7',sc,'leave_one_low',omit.min())
    record('S7',sc,'leave_one_high',omit.max())
    record('S7',sc,'leave_one_ge_003',sum(omit>=.03))
    return passed,ratio,geom

def exclusions():
    db=json.loads((DATA/'blocks.json').read_text(encoding='utf-8'))
    g=load('1447_groups.npz')['segment']
    z=load('1447.npz')
    w=np.array(db['shared'],bool)
    reduced=load('without_centres.npz')
    rows=[]
    for mode,t,prefix,mask in [('none',z,'all_',np.ones(len(g),bool)),
                               ('centres',reduced,'',np.ones(len(reduced['pos']),bool)),
                               ('blocks',z,'all_',~w)]:
        u=mask[None,:].astype(float)
        x,y=[auc(t,u,k,prefix)[0] for k in ['surface','tangent']]
        rows.append(dict(excluded=mode,ink=t[prefix+'pos'][mask].sum(),
                         background=t[prefix+'neg'][mask].sum(),blocks=mask.sum(),
                         surface=x,tangent=y,delta=x-y))
    save('S8',rows)
    # The counts-only random omission check preceded the matched sets.
    rng=np.random.default_rng(181226)
    sizes=np.full(10000,861)
    pts=z['all_pos']+z['all_neg']
    for j in [0,1]:
        available=np.flatnonzero(g==j)
        m=int(w[available].sum())
        for i in range(len(sizes)):
            sizes[i]-=int(pts[rng.choice(available,m,replace=False)].sum())
    record('S8','1447','random_n',np.r_[pts[~w].sum(),sizes])
    subprocess.run([sys.executable,'-I','-B',str(ROOT/'omissions.py'),str(out)],check=True)

def centres():
    rows=read(DATA/'central.csv')
    methods=['original','valid','joint']
    summary=[]
    for sc in SCROLLS:
        selected=[x for x in rows if x['scroll']==sc]
        n=len(selected)
        assert n==(125 if sc=='0841' else 105)
        def arr(key):
            return np.array([float(x[key]) for x in selected])
        assert (arr('raw_max')==0).all() and (arr('joint_max')==0).all()
        assert np.array_equal(arr('n_common')<73728,arr('forced')==1)
        for key in methods:
            x=arr(key+'_avg')
            q1,med,q3=np.quantile(x,[.25,.5,.75])
            fb='NA'
            if key!='joint':
                a,b=arr(key+'_fallback0'),arr(key+'_fallback1')
                assert (a==b).all()
                fb=int(a.sum())
            summary.append(dict(scroll=sc,mode=key,n=n,raw_max=arr('raw_max').max(),
                          changed=sum(arr(key+'_max')>1e-6),q1=q1,median=med,q3=q3,maximum=x.max(),
                          fallback_both=fb,valid_larger=sum(arr('valid_avg')>arr('original_avg'))))
    save('S11',summary)

def precision():
    rows=[]
    for row in read(DATA/'precision.csv'):
        c,u,n=map(int,[row[k] for k in ['changed','union','net']])
        assert (c+n)%2==0 and abs(n)<=c<=u
        rows.append(dict(**row,discordance=c/u,lost=(c-n)//2,gained=(c+n)//2))
    save('S1_arithmetic',rows)

def compare():
    refs=ROOT/'expected'
    assert len(list(refs.glob('*.csv')))==10
    assert sorted(p.name for p in refs.glob('*.csv'))==sorted(p.name for p in out.glob('*.csv'))
    for src in sorted(refs.glob('*.csv')):
        target=out/src.name
        a,b=read(src),read(target)
        assert len(a)==len(b) and a,src.name
        for i,(r,t) in enumerate(zip(a,b)):
            assert r.keys()==t.keys()
            for k,val in r.items():
                if val==t[k]:
                    continue
                assert k not in ['scroll','metric','table','field','sample','mode'],(src.name,i,k)
                if val.lstrip('-').isdigit():
                    assert int(val)==int(t[k]),(src.name,i,k,val,t[k])
                else:
                    assert abs(float(val)-float(t[k]))<=2e-9,(src.name,i,k,val,t[k])
        print(f'PASS  {src.name} ({len(a)} rows)')

def main():
    print('Python',sys.version.split()[0],'NumPy',np.__version__,flush=True)
    inventory=(ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    assert inventory and sum('  data/' in row for row in inventory)==12
    for line in inventory:
        digest,name=line.split('  ',1)
        file=ROOT/name
        assert file.resolve().is_relative_to(ROOT)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest,name
    print('PASS  File checksums',flush=True)
    t=[full(sc) for sc in SCROLLS]
    checks=[local(sc) for sc in SCROLLS]
    assert min(t)>=.85
    assert [bool(x[0]) for x in checks]==[False,True]
    assert all(x[1]>=.70 for x in checks) and min(x[1] for x in checks)<.90
    assert .60<=checks[1][2]<.85
    precision()
    exclusions()
    centres()
    save('estimates',estimates)
    compare()
    print('The planned gain of 0.03 with a positive lower bound was met only on PHerc1447.')
    print('Both volume comparisons retained at least 70% of Vb discrimination above chance.')
    print('PASS  Statistical replay complete.')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O so that the checks are active.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='new directory for recalculated CSV files')
    args=parser.parse_args()
    if args.out:
        out=args.out.resolve()
        out.mkdir(parents=True,exist_ok=False)
        main()
    else:
        with tempfile.TemporaryDirectory() as work:
            out=Path(work)
            main()

