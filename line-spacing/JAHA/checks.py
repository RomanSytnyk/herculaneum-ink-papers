"""Additional analyses for the revision. No network access or changes to the archive."""
import argparse, csv, re, sys, math
from pathlib import Path
from statistics import median, mean
from functools import lru_cache
from collections import defaultdict, Counter
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import spacing as sp
from gaps import replicate as g

def marks():
    raw={label:{r['id']:list(map(int,r['marks_px'].split())) for r in g.read('audit/'+label+'.csv')} for label in 'KMR'}
    cases=defaultdict(dict)
    scales={}
    for r in g.read('audit/key.csv'):
        k=(int(r['test']),int(r['sheet']))
        cases[k][r['reader']]=raw[r['reader']][r['id']]
        scales[k]=float(r['scale'])
    log=[]
    for r in g.read('expected/blind_tests.csv'):
        if r['turned']!='0':continue
        k=(int(r['test']),int(r['sheet']))
        m=cases[k]
        ns=[len(m[x]) for x in 'KMR']
        tr=sum(len(v) for v in g.runs(m,scales[k]*1.5))
        log.append(dict(test=k[0],area=k[1],K=ns[0],M=ns[1],R=ns[2],equal=int(len(set(ns))==1),triples=tr,total_marks=sum(ns)))
    pairs=[]
    for r in g.read('data/counts.csv'):
        if r['test']!='1' or r['counter']!='A' or not r['repeat_of']:continue
        a,b=(1,int(r['repeat_of'])),(1,int(r['sheet']))
        for label in 'KMR':
            x,y=cases[a][label],cases[b][label]
            p,q=[sp.fit_grid(np.array(cases[k][label])/scales[k]) for k in (a,b)]
            pairs.append(dict(area=a[1],repeat=b[1],set=label,first=len(x),second=len(y),equal=int(len(x)==len(y)),mm1=p,mm2=q,diff_pct=100*abs(q/p-1) if p and q else None))
    assert len(log)==56 and len(pairs)==15
    return log,pairs

def single(profiles,centres):
    p=profiles.mean(0)
    return (abs(np.fft.rfft(p*np.hanning(p.size),sp.NF)[sp.BAND])**2)[None,:]

@lru_cache(None)
def other(roll,segment):
    def number(key):
        m=re.search(r'-w(\d+)',key)
        return int(m[1]) if m else None
    target=number(segment)
    keep=[]
    for r in g.read('expected/sheets.csv'):
        if r['scroll']!=roll or r['segment']==segment:continue
        other=number(r['segment'])
        # Omit immediately adjacent labels too. An unnumbered target
        # excludes every unnumbered segment of that roll.
        if target is None and other is None:continue
        if target is not None and other is not None and abs(other-target)<=1:continue
        keep.append(float(r['spacing']))
    return len(keep),median(keep) if keep else None

@lru_cache(None)
def picture(t,i):
    ext='png' if t==2 else 'jpg'
    path=root/'audit'/'stimuli'/('t%d_%02d.%s'%(t,i,ext))
    return np.asarray(Image.open(path).convert('L'))

def pitch(r,lower=3.5,simple=False):
    a=picture(int(r['test']),int(r['area']))
    cross,band=sp.cross_spectrum,sp.BAND
    try:
        if simple: sp.cross_spectrum=single
        sp.BAND=np.flatnonzero((sp.FREQ>=sp.PX/9)&(sp.FREQ<=sp.PX/lower))
        return g.from_pixels(a,int(r['upper_px']),int(r['lower_px']),float(r['scale']))[0]
    finally:
        sp.cross_spectrum,sp.BAND=cross,band

methods=['image','neighbours','constant','other','single','lower3']
def gaps():
    seq=[]
    for r in g.read('gaps/expected/trials.csv'):
        if r['tolerance_mm']!='1.5':continue
        d=float(r['distance_mm'])
        p=pitch(r)
        assert str(g.predict(d,p))==r['image']
        n,o=other(r['roll'],r['segment'])
        s,b=pitch(r,simple=True),pitch(r,lower=3.0)
        seq.append(dict(**r,other_segments=n,other_mm=o,other=g.predict(d,o),single_mm=s,single=g.predict(d,s),lower3_mm=b,lower3=g.predict(d,b)))
    return seq

def totals(seq):
    groups=defaultdict(list)
    for r in seq:
        for unit in ['all', r['roll'],r['roll']+' area '+r['area']]:
            for n in ('all',r['hidden']):
                groups[r['test'],unit,n].append(r)
    result=[]
    for (test,unit,n),rows in groups.items():
        for k in methods:
            areas=defaultdict(list)
            errors=[]
            estimates=[]
            for r in rows:
                correct=False
                if r[k]!='':
                    err=int(r[k])-int(r['hidden'])
                    errors.append(err)
                    correct=err==0
                    estimates.append(5.6 if k=='constant' else float(r[k+'_mm']))
                areas[r['area']].append(int(correct))
            result.append(dict(test=test,unit=unit,hidden=n,method=k,areas=len(areas),trials=len(rows),exact=errors.count(0),
                 under=sum(v<0 for v in errors),over=sum(v>0 for v in errors),no_answer=len(rows)-len(errors),
                 off_by_two_or_more=sum(abs(v)>=2 for v in errors),
                 area_mean_pct=100*mean([mean(x) for x in areas.values()]),median_mm=median(estimates) if estimates else None))
    return result

def sides():
    scale=float(next(r['scale'] for r in g.read('audit/key.csv') if r['test']=='2' and r['sheet']=='1'))
    a=picture(2,1)
    w=a.shape[1]//2
    results=[]
    for side,x in [('left',a[:,:w]),('right',a[:,w:]),('full',a)]:
        q=g.spectrum(x,scale)
        best=q[np.unravel_index(q.argmax(),q.shape)[0]]
        results.append(dict(region=side,width_px=x.shape[1],scale=scale,pitch_mm=sp.peak(best)))
    return results

def run():
    positions,pairs=marks()
    seq=gaps()
    return {'positions':positions,'repeats':pairs,'predictions':seq,'rates':totals(seq),'area1':sides()}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Save the recalculated tables in a new directory.')
    args=parser.parse_args()
    tables=run()
    if args.out:args.out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        if args.out:g.save(args.out/(name+'.csv'),rows)
        else:
            ref=g.read('additional/'+name+'.csv')
            if len(ref)!=len(rows): raise ValueError(name)
            for i,(r,s) in enumerate(zip(rows,ref),1):
                if r.keys()!=s.keys() or not all(g.match(str(v) if v is not None else '',s[k]) for k,v in r.items()):
                    raise ValueError((name,i))
            print('Verified',name,len(rows))
