"""Exploratory checks for Table 6, Figures 5 and 6, and paired counts in Table 4.
The default run reads only. Use --out with a new directory to export the results.
"""
from pathlib import Path
import math
from statistics import median
import argparse

import numpy as np
from PIL import Image
import spacing as sp
import checks as ch
from gaps import replicate as g
import reassess
import reproduce

HERE=Path(__file__).resolve().parent
SAVED=HERE/'placement'

def window_measurements():
    """Recalculate all 24 larger windows with each estimator and its own selection."""
    records=g.read('data/areas.csv')
    raw=g.read('expected/areas.csv')
    out=[]
    with np.load(HERE/'data/areas.npz') as data:
        for i,r in enumerate(records):
            if (r['set'],r['scroll'])!=('rolls','PHerc1667'): continue
            assert int(r['height'])==300 and r['turned']=='0'
            args=[data[name+str(i)].astype(float) for name in 'pcqd']
            assert len(args[0].T)==300
            vals=dict(segment='w%03d'%int(r['winding']),left_mm=float(r['x'])*sp.PX,top_mm=float(r['y'])*sp.PX)
            old=sp.cross_spectrum
            try:
                for method,fn in [('cross',old),('single',ch.single)]:
                    sp.cross_spectrum=fn
                    ans=sp.measure(*args,int(r['seed']))
                    vals[method+'_mm']=ans['spacing']
                    vals[method+'_accepted']=int(ans['answer'])
            finally:
                sp.cross_spectrum=old
            assert int(raw[i]['answer'])==vals['cross_accepted']
            assert np.isclose(float(raw[i]['spacing']),vals['cross_mm'],equal_nan=True)
            out.append(vals)
    assert len(out)==24 and sum(v['cross_accepted'] for v in out)==16
    return out

def column6():
    windows=window_measurements()
    crop=np.asarray(Image.open(reassess.SAVED/'w036.png'))
    fit=next(r for r in reassess.lacuna(crop)['inclination'] if r['threshold']==128 and r['model']=='observed')
    D=fit['distance_mm']
    segments=['w013','w018','w023']
    a={(r['segment'],r['left_mm'],r['top_mm']):r for r in windows if r['cross_accepted']}
    keys=sorted((w,x) for w,x,y in a if y==0 and (w,x,30) in a)
    assert len(keys)==6
    pairs=[]
    for w,x in keys:
        hi,lo=a[w,x,0],a[w,x,30]
        row=dict(segment=w,left_mm=x)
        for method in ('cross','single'):
            # Pair membership is fixed by the cross spectrum. Check the same windows separately.
            assert hi[method+'_accepted'] and lo[method+'_accepted']
            p,q=hi[method+'_mm'],lo[method+'_mm']
            row.update({method+'_upper_mm':p,method+'_lower_mm':q,method+'_lower_minus_upper_mm':q-p,
                        method+'_upper_count':g.predict(D,p),method+'_lower_count':g.predict(D,q)})
        pairs.append(row)
    summaries=[]
    def add(key,vals,n):
        s=median(vals.values())
        summaries.append(dict(source=key,windows=n,**{w+'_mm':vals.get(w,'') for w in segments},
                    spacing_mm=s,angle_deg=fit['angle_deg'],distance_mm=D,intervals=D/s,
                    count=g.predict(D,s),threshold_spacing_mm=D/4.5))
    for label,y0,paired in [('all',None,False),('paired_upper',0,True),('paired_lower',30,True),
                            ('all_upper',0,False),('all_lower',30,False)]:
        sub=[v for (w,x,y),v in a.items() if (not paired or (w,x) in keys) and (y0 is None or y0==y)]
        add('cross_'+label,{w:median(v['cross_mm'] for v in sub if v['segment']==w) for w in segments},len(sub))
        if paired:
            add('single_'+label,{w:median(v['single_mm'] for v in sub if v['segment']==w) for w in segments},len(sub))
    assert math.isclose(summaries[0]['spacing_mm'],fit['roll_mm'])
    narrow=reproduce.two_scans()
    for k in 'ab':
        vals={'w%03d'%v['winding']:v['spacing_'+k] for v in narrow if v['scroll']=='PHerc1667'
              and 'w%03d'%v['winding'] in segments and min(v['agreement_a'],v['agreement_b'])>=.5}
        assert sorted(vals)==segments
        add('common_strip_'+k,vals,'')
    add('lines_6_to_8',{'local':fit['local_mm']},'')
    return {'windows':windows,'pairs':pairs,'counts':summaries}

def alternative():
    """Count the number of marks between exactly the same pairs of boundaries."""
    positions=[r for r in g.read('reassessment/locations.csv') if r['area']=='23']
    slot=next(r for r in positions if r['number']=='8')
    y=int(slot['y_px'])
    s=float(slot['px_per_mm'])
    assert y==496 and slot['side']=='R'
    left=sorted(int(r['y_px']) for r in positions if r['side']=='L')
    both=sorted(left+[y])
    p=both.index(y)
    assert both[p-1:p+2]==[420,496,567]
    image=ch.picture(2,23).astype(float)
    band=255-image[y-int(s):y+int(s)+1]
    mid=image.shape[1]//2
    assert np.isclose(band[:,:mid].mean()-band[:,mid:].mean(),float(slot['left_minus_right']))
    info=[dict(area=23,position=8,y_px=y,px_per_mm=s,prev_px=both[p-1],next_px=both[p+1],
         mean_darkness_L=band[:,:mid].mean(),mean_darkness_R=band[:,mid:].mean(),
         interval_mm=(both[p+1]-both[p-1])/s,above_mm=(y-both[p-1])/s,below_mm=(both[p+1]-y)/s)]
    rows=[]
    for v in g.read('reassessment/split_trials.csv'):
        if (v['area'],v['side'])!=('23','L'):continue
        u,l=int(v['upper_px']),int(v['lower_px'])
        first=left.index(l)-left.index(u)-1
        second=both.index(l)-both.index(u)-1
        assert first==int(v['hidden']) and second-first==int(u<y<l)
        rows.append(dict(upper_px=u,lower_px=l,original_marks=first,if_8_also_left=second,
                         changed=int(first!=second),both_within_one_to_three=int(second<=3)))
    assert len(rows)==12 and sum(v['changed'] for v in rows)==6
    return {'position_8':info,'area_23':rows}

def matches():
    counts=[]
    rows=[r for r in g.read('additional/predictions.csv') if r['test']=='2' and r['tolerance_mm']=='1.5']
    assert len(rows)==289
    for a,b in [('other','neighbours'),('image','single')]:
        flags=[(r[a]==r['hidden'],r[b]==r['hidden']) for r in rows]
        counts.append(dict(first=a,second=b,both=flags.count((True,True)),first_only=flags.count((True,False)),
                      second_only=flags.count((False,True)),neither=flags.count((False,False)),trials=len(flags)))
    return {'paired_matches':counts}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Run without -O')
    if args.out:args.out.mkdir(parents=True,exist_ok=False)
    for tables in (column6(),alternative(),matches()):
        for name,rows in tables.items():
            f=name+'.csv'
            if args.out:
                g.save(args.out/f,rows)
            else:
                ref=g.read(SAVED/f)
                assert len(rows)==len(ref)
                for i,(r,q) in enumerate(zip(rows,ref)):
                    assert r.keys()==q.keys() and all(g.match(str(x),q[k]) for k,x in r.items()),(name,i,r,q)
                print('Verified',name,len(rows))
if __name__=='__main__':main()
