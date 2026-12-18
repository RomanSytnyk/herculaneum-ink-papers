"""Statistical replay for the opened fragment PHerc. 500P2. Run with Python 3 and NumPy."""
import argparse,csv,json,math,sys
from pathlib import Path
import numpy as np
if not __debug__:raise RuntimeError('Assertions must be enabled. Please omit -O.')
HERE=Path(__file__).resolve().parent
def rows(name):
    with (HERE/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def write(name,data):
    with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(data)
def arr(f,key):return np.array([a[key] for a in f])
def check(x,y,tol=1.e-7):np.testing.assert_allclose(x,y,atol=tol,rtol=0)
def load(name,root=HERE):
    with np.load(root/(name+'.npz'),allow_pickle=False) as a:return dict(a)
def U(x):
    assert x.shape[-1]==15
    return x[...,5:10].mean(-1)-x[...,[0,1,2,3,11,12,13,14]].mean(-1)
def interval(values,groups):
    # Draw occupied groups and give each constituent cell equal weight.
    ids,inverse=np.unique(groups,axis=0,return_inverse=True)
    mask=inverse.reshape(1,-1)==np.arange(len(ids))[:,None]
    n=mask.sum(1)
    draws=np.random.default_rng(4209).integers(len(ids),size=(5000,len(ids)))
    boot=(mask@values)[draws].sum(1)/n[draws].sum(1)[:,None]
    return np.vstack([np.mean(values,axis=0),np.quantile(boot,[.025,.975],axis=0,method='linear')]).T
def flanks(root):
    idx=rows('sites.csv');keep=arr(idx,'margin0').astype(float)<=0
    z=load('flanks',root);d=load('variants',root)
    assert np.array_equal(z['depth'],np.arange(-35.,36.,5.))
    assert len(set(arr(idx,'id')))==len(idx)==1303
    assert keep.sum()==985 and np.isfinite(z['profiles']).all()
    # before at d0, inside-only addition, full addition at d0 and d1, before at d1
    profiles=z['profiles'][keep];cells=arr(idx,'cell').astype(int)[keep]
    assert np.array_equal(profiles[:,1],profiles[:,2])
    names=list(d['condition']);assert len(names)==9 and names[0]=='reference'
    check(profiles[:,[0,2,3]],d['profiles'][:,0],1.e-5)
    for k in ('outside25','outside50'):
        assert np.array_equal(profiles[:,1],d['profiles'][:,names.index(k),1])
    check(arr(idx,'h1').astype(float)[keep],d['height'][:,0],1.e-5)
    h0=arr(idx,'h0').astype(float)[keep]
    t3=[];t4=[];results=[];by_cell=[];sensitivity=[];medians=[]
    for field in ('nu','nu2'):
        all_field=arr(idx,'field')==field
        select=all_field[keep]
        raw=U(z['profiles'][all_field]);c=cells[select]
        pre,inside,fixed,again,moved=U(profiles[select]).T
        x=fixed-pre;y=again-pre;offset=moved-pre;added=again-moved
        check(offset+added,y)
        pos=x>0
        points=[dict(field=field,condition='inside',fixed=np.median(inside-pre),refit=np.median(inside-pre),shift_um=0)]
        for j,name in enumerate(names):
            pre0,first,second=U(d['profiles'][select,j]).T
            points.append(dict(field=field,condition=name,fixed=np.median(first-pre0),refit=np.median(second-pre0),
                               shift_um=np.median(d['height'][select,j]-h0[select])))
        medians.extend(points)
        for label in ('inside','outside25','outside50','reference','broad'):
            t3.extend([r for r in points if r['condition']==label])
        vals=[];omit=[];ids=np.unique(c)
        for u in ids:
            use=c==u;at=use&pos
            assert at.any()
            a=(y[at]<0).mean();b=(added[at]<0).mean()
            vals.append([(x[use]-y[use]).mean(),a,b,100*(a-b),offset[use].mean(),added[use].mean(),y[use].mean()])
            omit.append(np.median(y[~use]))
            by_cell.append(dict(field=field,cell=u,n=use.sum(),positive=at.sum(),flips=(y[at]<0).sum(),
                                same_depth_flips=(added[at]<0).sum(),reduction=vals[-1][0],leave_out_median=omit[-1]))
        vals=np.array(vals);ci=interval(vals,ids[:,None])
        red,rate,matching,drop,*terms=ci
        check(terms[0][0]+terms[1][0],terms[2][0])
        for term,(mid,lo,hi) in zip(['baseline','addition','total'],terms):
            t4.append(dict(field=field,term=term,estimate=mid,low=lo,high=hi))
        passed=(len(x)>=100 and len(ids)>=6 and np.mean(inside>pre)>=.80 and np.median(x)>0 and
                np.median(y)<np.median(x)*.5 and red[0]>=2 and red[1]>0)
        majority=bool(rate[0]>.5 and rate[1]>.5)
        flips=int((y[pos]<0).sum());matched=int((added[pos]<0).sum())
        assert (len(raw),len(x),len(ids),pos.sum(),flips,matched)==dict(nu=(757,638,24,630,420,2),nu2=(546,347,16,343,197,0))[field]
        assert passed and majority==(field=='nu')
        results.append(dict(field=field,supported=len(raw),accepted=len(x),cells=len(ids),positive=pos.sum(),
            flips=flips,matched_flips=matched,median_shift=np.median(offset),median_addition=np.median(added),
            median_before_screen=np.median(raw[:,3]-raw[:,0]),omit_low=min(omit),omit_high=max(omit),
            decrease=red[0],decrease_low=red[1],decrease_high=red[2],rate=rate[0],rate_low=rate[1],rate_high=rate[2],
            matched_rate=matching[0],drop_pp=drop[0],drop_low=drop[1],drop_high=drop[2],
            attenuation=int(passed),majority=int(majority)))
        for dy,dx in [(0,0),(0,1),(1,0),(1,1)]:
            group=np.stack([(ids//100-dy)//2,(ids%100-dx)//2],1)
            gci=interval(vals,group)
            sensitivity.append(dict(field=field,dy=dy,dx=dx,groups=len(np.unique(group,axis=0)),red_low=gci[0,1],
                red_high=gci[0,2],rate_low=gci[1,1],rate_high=gci[1,2],drop_low=gci[3,1],drop_high=gci[3,2]))
        print(f'{field}: {flips}/{sum(pos)} reversals, {matched} at a common depth. Attenuation {red[0]:.3f}, equal-cell reversal rate {rate[0]:.4f}')
    for name,value in [('table3',t3),('table4',t4),('conditions',medians),('decisions',results),('cells',by_cell),('grouped',sensitivity)]:write(name,value)

def registration():
    shifts=[];models=json.loads((HERE/'maps.json').read_text())
    for r in rows('transfer.csv'):
        tag,k=r['case'],r['field']
        a=np.array(models['coarse'][tag][k][0]);b=np.array(models['coarse']['A'][k][0])
        shifts.append(dict(**r,displacement_um=np.linalg.norm(a-b)))
        if tag!='A':assert r['common_A']=='0'
    write('transfer',shifts)
    steps=[]
    for r in rows('axes.csv'):
        delta=(float(r['last'])-float(r['first']))/(int(r['n'])-1)
        assert .68793622<delta<.68793628
        steps.append(dict(**r,step_um=delta))
    write('optical_steps',steps)
    keys=('scan','case','field','kind','mode')
    def key(r):return tuple(r[k] for k in keys)
    marks=rows('landmark_counts.csv')
    all_marks=rows('coarse_landmarks.csv')
    patch={}
    for t in rows('patches.csv'):patch.setdefault(key(t),[]).append(t)
    full=[];table=[]
    for r in rows('matches.csv'):
        s,tag,f,kind,mode=key(r);pieces=patch.get(key(r),[])
        for p in pieces:assert int(p['n'])>=.75*int(p['h'])*int(p['w'])
        n=len(pieces)
        dist=sorted(math.hypot(float(x['dy']),float(x['dx'])) for x in pieces)
        median,p90=np.quantile(dist,[.5,.9],method='linear') if n else (math.inf,math.inf)
        high=sum(float(x['best'])>=.35 for x in pieces)/n if n else 0
        lead=float(r['r'])-float(r['ctrl'])
        ok=(float(r['fit'])>=.25 and float(r['lead'])>=.05 and float(r['cover'])>=.8 and
            float(r['r'])>=.3 and lead>=.12 and n>=8 and median<=25 and p90<=50 and high>=.5)
        l,=[m for m in marks if (m['scan'],m['case'],m['field'])==(s,tag,f)]
        pos,neg=int(l['pos']),int(l['neg'])
        if s=='coarse':
            detail=[z for z in all_marks if (z['case'],z['field'])==(tag,f)]
            assert len(detail)==16
            hits=[int(z['sign']) for z in detail if z['r'] and float(z['cover'])>=.70 and
                  float(z['r'])>=.35 and float(z['lag'])<=40 and int(z['sign'])*float(z['ct'])>0]
            assert (hits.count(1),hits.count(-1))==(pos,neg)
        line=dict(**r,advantage=lead,n=n,median_um=median if n else '',p90_um=p90 if n else '',
                  nearest_rank_um=dist[math.ceil(.9*n)-1] if n else '',strong_fraction=high,passed=int(ok))
        if kind=='plane' and mode=='physical':
            table.append(dict(**line,pos=pos,neg=neg,landmark_pass=int(pos+neg>=8 and min(pos,neg)>=2)))
        full.append(line)
    assert len(set(map(key,full)))==len(full)==144 and len(table)==36
    assert {(t['scan'],t['case'],t['field']) for t in table if t['passed']}=={
        ('coarse','A','nu'),('coarse','A','nu2'),('fine','A','nu'),('mid','A','nu')}
    assert not any(t['passed'] and t['landmark_pass'] for t in table)
    assert not any(t['passed'] for t in full if t['case']!='A')
    write('table_A1',table);write('all_checks',full)
    print('36 registrations, four patch passes at the dataset spacing. No joint landmark pass.')

def strips():
    meta=rows('injection_meta.csv');z=load('injection')['profiles'];v=U(z)
    assert len(meta)==len(z)
    base=[];maps={s:{} for s in ('coarse','mid','fine')}
    for r,x,raw in zip(meta,v,z):
        assert (int(r['n'])>=80)==bool(np.isfinite(raw).all())
        if int(r['n'])<80:continue
        row=dict(field=r['field'],id=r['id'],side=r['side'],fixed=x[1]-x[0],refit=x[2]-x[0],shift_um=float(r['dh']))
        if r['scan']=='coarse':base.append(row)
        if r['field']=='nu':
            group=maps[r['scan']];k=(int(r['id']),int(r['side']))
            assert k not in group
            group[k]=row
    assert len(base)==61
    write('figure3',base)
    common=sorted(set.intersection(*(set(v) for v in maps.values())))
    assert len(common)==29 and len({i for i,j in common})==15
    signs={};summary=[]
    for s,book in maps.items():
        fixed,refit,shift=np.array([[book[k][j] for j in ('fixed','refit','shift_um')] for k in common]).T
        assert np.all(fixed>0)
        signs[s]=refit<0
        summary.append(dict(scan=s,n=len(common),reversals=signs[s].sum(),median_fixed=np.median(fixed),median_refit=np.median(refit),median_shift=np.median(shift)))
    assert [int(x.sum()) for x in signs.values()]==[25,24,8]
    assert np.all(~signs['fine']|(signs['coarse']&signs['mid']))
    write('common_strips',summary)
    write('paired_signs',[dict(id=i,side=j,**{s:int(v[t]) for s,v in signs.items()}) for t,(i,j) in enumerate(common)])
    q=load('width');w=U(q['profiles'])
    assert np.array_equal(q['dep'],np.arange(-35.,36.,5.))
    diff=(w[:,1:,1]-w[:,0:1,1])-(w[:,1:,0]-w[:,0:1,0])
    valid=(q['n']>=80).all(1);assert valid.sum()==30
    lines=[]
    for j,c in enumerate(q['conditions']):
        for i in np.flatnonzero(valid):
            x,y=diff[i,2*j:2*j+2];assert x>0
            lines.append(dict(field=q['field'][i],id=q['idx'][i],width=c,fixed=x,refit=y,flip=int(y<0)))
    assert [sum(t['flip'] for t in lines if t['width']==w) for w in ['144','72','36']]==[24,18,16]
    write('figure4',lines)
    print('61 unmarked strips, 29 shared across stacks, 30 pairs in four width/shift conditions.')

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('out',type=Path)
    args.add_argument('--profiles',type=Path,default=HERE,help='Optional replacement flanks.npz and variants.npz from source/replay.py')
    a=args.parse_args();out=a.out
    out.mkdir(exist_ok=True,parents=True)
    registration();strips();flanks(a.profiles)

