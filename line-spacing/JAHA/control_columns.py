"""Paired reference windows for PHerc. 1667 and a local check for Fig. 6.
Run from the Supplement directory. No files are modified.
"""
import csv
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def check(name, computed):
    saved = read("controls/" + name)
    assert len(saved) == len(computed), name
    for i, (row, old) in enumerate(zip(computed, saved)):
        assert row.keys() == old.keys()
        for key, value in row.items():
            if isinstance(value, (float, np.floating)):
                assert math.isclose(value, float(old[key]), abs_tol=1.e-9, rel_tol=0), (name,i,key)
            else:
                assert str(value) == old[key], (name,i,key)
    print("Verified", name, len(saved))

def count(distance, spacing):
    return max(0, math.floor(distance/spacing + 0.5) - 1)

def get_pairs():
    a={(int(v['winding']),float(v['x'])/5,float(v['y'])/5):float(v['spacing'])
       for v in read("expected/areas")
       if v['set']=='rolls' and v['scroll']=='PHerc1667' and v['answer']=='1'}
    pairs=[(w,x,p,a[w,x,30]) for (w,x,y),p in a.items() if y==0 and (w,x,30) in a]
    assert len(a)==16 and len(pairs)==6 and all(q[2]>q[3] for q in pairs)
    return pairs

def compare(pairs, col, w, d, du=0., dl=0.):
    keep=[p for p in pairs if abs(p[0]-w)>1]
    sel=sorted({p[0] for p in keep})
    def spacing(i):
        return median(median(p[i] for p in keep if p[0]==segment) for segment in sel)
    hi,lo=spacing(2),spacing(3)
    upper=[count(d,p[2]) for p in keep]
    lower=[count(d,p[3]) for p in keep]
    return dict(column=col,winding=w,upper_offset_mm=du,lower_offset_mm=dl,
                distance_mm=d,spacing_at_4_5_intervals_mm=d/4.5,
                other_segments=' '.join('w%03d'%v for v in sel),upper_mm=hi,lower_mm=lo,
                using_upper=count(d,hi),using_lower=count(d,lo),pairs=len(keep),
                changed=sum(u!=v for u,v in zip(upper,lower)),
                min_individual=min(upper+lower),max_individual=max(upper+lower))

def from_pixels():
    # Weight the pixel centers by the excess above threshold. Fit a shared
    # slope to the twelve strip centers with a separate intercept for each line.
    arr=np.asarray(Image.open(ROOT/'reassessment/w036.png'),dtype='float64')
    mm=0.019192
    def center(x0,x1,y0,y1,t):
        l,r,u,d=(round(a/mm) for a in (x0,x1,y0,y1))
        y,x=np.nonzero(arr[u:d,l:r]>t)
        weight=arr[u+y,l+x]-t
        return np.average(np.stack([x+l+.5,y+u+.5],1)*mm,axis=0,weights=weight)
    ref=read('reassessment/centroids')
    assert len(ref)==51
    result=[]
    for t in (128,96,192):
        pos={'upper':center(35,42,8,16,t),'lower':center(0,21,39,45,t)}
        strips=[]
        for num,(lo,hi) in enumerate([(45,51.5),(51.5,58),(58,65)],6):
            pos[str(num)]=center(0,21,lo,hi,t)
            for x in range(0,20,5):
                q=center(x,x+5,lo,hi,t)
                pos[str(num)+'_'+str(x)]=q
                strips.append([q[0],*(float(i==num) for i in [6,7,8]),q[1]])
        for r in ref:
            if int(r['threshold'])==t:
                assert np.allclose(pos[r['feature']],[float(r['x_mm']),float(r['y_mm'])],
                                   rtol=0,atol=1.e-9)
        A=np.array(strips)
        slope=np.linalg.lstsq(A[:,:4],A[:,4],rcond=None)[0][0]
        y={k:b+slope*(10-a) for k,(a,b) in pos.items()}
        d=y['lower']-y['upper']
        for k,n in [('6',2),('lower',3)]:
            p=(y['8']-y[k])/n
            result.append(dict(threshold=t,reference='6-8' if n==2 else 'L-8',
                angle_deg=math.degrees(math.atan(slope)),gap_mm=d,gap_L6_mm=y['6']-y['lower'],
                gap_67_mm=y['7']-y['6'],gap_78_mm=y['8']-y['7'],mean_spacing_mm=p,
                intervals=d/p,count=count(d,p)))
    return result

def main():
    loc=from_pixels()
    check("local",loc)
    assert [r["count"] for r in loc]==[3,4]*3
    pairs=get_pairs()
    tab=[compare(pairs,6,36,loc[0]['gap_mm'])]
    for v in read('columns/examples'):
        assert int(v['published_count'])==3
        tab.append(compare(pairs,int(v['column']),int(v['winding']),float(v['distance_mm']),
                  float(v['upper_offset_mm']),float(v['lower_offset_mm'])))
    check('columns',tab)
    assert Counter(r['column'] for r in tab[1:])=={16:9,17:9,18:9}
    assert all(r['using_upper']==r['using_lower']==3 for r in tab[1:])
    assert (tab[0]['using_upper'],tab[0]['using_lower'])==(3,4)
    for t,total in [(2,24),(1,45)]:
        more=[]
        for v in read('additional/predictions'):
            if v['test']!=str(t) or v['tolerance_mm']!='1.5' or v['roll']!='PHerc1667':
                continue
            w=int(re.search(r'-w(\d+)',v['segment'])[1])
            r=compare(pairs,'',w,float(v['distance_mm']))
            r.update(test=t,area=v['area'],target=int(v['hidden']),original=int(v['other']))
            more.append(r)
        check('masks_'+str(t),more)
        assert len(more)==total
        assert all(r['using_upper']==r['using_lower']==r['target'] for r in more)
    print('PHerc. 1667, cols. 16-18. Both medians give three missing lines in all 27 placements.')
    print('Col. 6. The mean spacing of lines 6-8 gives three and that of L to 8 gives four.')

if __name__=='__main__':
    main()
