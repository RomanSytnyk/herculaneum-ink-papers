"""Exploratory checks added after the initial analyses. Run with Python -B."""
from pathlib import Path
import argparse, csv, hashlib, math
from statistics import median, mean
from itertools import product
import numpy as np
from PIL import Image
import spacing as sp
from gaps import replicate as g
import checks as ch
import columns

ROOT=Path(__file__).resolve().parent
SAVED=ROOT/'reassessment'
METHODS=('image','neighbours','constant','other','single')
def compare():
    """Reapply every part of rule 2 separately to each estimator."""
    old=sp.cross_spectrum
    z=np.load(ROOT/'data/areas.npz')
    copy={int(v['id']):v for v in g.read('experiments/expected/areas_all.csv')}
    details=[]
    for i,r in enumerate(g.read('data/areas.csv')):
        if r['set']!='test2':continue
        j=int(r['sheet'])
        v=copy[j]
        p,c,q,d=[z[f'{k}{i}'].astype(float) for k in 'pcqd']
        ref=float(v['manual'])
        for name,est in [('single',ch.single),('cross',old)]:
            try:
                sp.cross_spectrum=est
                u=sp.measure(p,c,q,d,int(r['seed']))
            finally:
                sp.cross_spectrum=old
            s=u['spacing']
            assert np.isclose(s,float(v['single' if name=='single' else 'raw_cross']),equal_nan=True)
            if name=='cross':assert bool(u['answer'])==bool(int(v['accepted']))
            details.append(dict(area=j,roll=r['scroll'],control=int(v['turned']),method=name,
                seed=r['seed'],manual_mm=ref,estimate_mm=s,diff_pct=abs(s/ref-1)*100,
                halves=int(u['halves']),shifts=int(u['chance']),transpose=int(u['turn']),accepted=int(u['answer'])))
    assert len(details)==68
    summaries=[]
    previous={int(r['id']) for r in g.read('experiments/expected/prior_overlap.csv') if r['status']=='kept'}
    sets={m:{v['area'] for v in details if v['accepted'] and v['method']==m} for m in ['single','cross']}
    for sample in ['unfiltered','cross','own','common','no_known_overlap_own']:
        for m in sets:
            candidate=[r for r in details if r['method']==m and (sample!='no_known_overlap_own' or r['area'] in previous)]
            keep={'unfiltered':set(range(1,35)),'cross':sets['cross'],'common':sets['single'] & sets['cross'],
                  'own':sets[m],'no_known_overlap_own':sets[m]}[sample]
            passed=[r for r in candidate if r['area'] in keep]
            err=[r['diff_pct'] for r in passed if not r['control'] and np.isfinite(r['manual_mm'])]
            summaries.append(dict(sample=sample,method=m,original=sum(1-r['control'] for r in candidate),
                selected=sum(1-r['control'] for r in passed),selected_controls=sum(r['control'] for r in passed),
                compared=len(err),within_5=sum(d<=5 for d in err),median_pct=median(err),maximum_pct=max(err)))
    return {'estimators':details,'comparison':summaries}

def influences(R,grids):
    results=[]
    ids=sorted({int(r['area']) for r in R})
    subsets=[('all',ids),('grid',[i for i in ids if i in grids])]
    subsets+=[('omit_'+str(i),[n for n in ids if n!=i]) for i in ids]
    subsets+=[('only_'+str(i),[i]) for i in ids]
    for label,keep in subsets:
        for hidden in (['all','1','2','3'] if label in ('all','grid') else ['all']):
            rows=[r for r in R if int(r['area']) in keep and (hidden=='all' or r['hidden']==hidden)]
            for m in METHODS:
                errors=[int(r[m])-int(r['hidden']) for r in rows if r[m]!='']
                proportions=[mean(int(r[m]==r['hidden']) for r in rows if int(r['area'])==a)
                           for a in sorted({int(q['area']) for q in rows})]
                results.append(dict(sample=label,hidden=hidden,method=m,areas=len(proportions),trials=len(rows),
                     exact=errors.count(0),ge2=sum(abs(n)>=2 for n in errors),unanswered=len(rows)-len(errors),
                     pct=100*errors.count(0)/len(rows),area_pct=100*mean(proportions)))
    return results

def verify_marks():
    """Reconstruct triplets directly from K/M/R and compare to the saved trial boundaries."""
    marks={l:{r['id']:list(map(int,r['marks_px'].split())) for r in g.read('audit/'+l+'.csv')} for l in 'KMR'}
    key={(r['sheet'],r['reader']):r for r in g.read('audit/key.csv') if r['test']=='2'}
    R=[r for r in g.read('additional/predictions.csv') if r['test']=='2' and r['tolerance_mm']=='1.5']
    grids={int(r['id']) for r in g.read('experiments/expected/areas_23.csv')}
    groups=[]; summary=[]; side_rows=[]; divided=[]; seen=[]
    for r in g.read('gaps/expected/areas.csv'):
        if r['test']!='2' or r['tolerance_mm']!='1.5':continue
        i=int(r['area'])
        s=float(key[str(i),'K']['scale'])
        src={l:marks[l][key[str(i),l]['id']] for l in 'KMR'}
        runs=g.runs(src,1.5*s)
        assert ' | '.join(' '.join(map(str,y)) for y in runs)==r['positions']
        img=ch.picture(2,i).astype(float)
        assert hashlib.sha256((ROOT/'audit/stimuli'/('t2_%02d.png'%i)).read_bytes()).hexdigest()==key[str(i),'K']['sha256']
        h,w=img.shape
        def split(y,b=1,dx=0):
            k=w//2+round(dx*s)
            a=255-img[max(0,y-int(s*b)):min(h,y+int(s*b)+1)]
            diff=a[:,:k].mean()-a[:,k:].mean()
            return ('L' if diff>0 else 'R'),diff
        changes=links=0
        for seq,Y in enumerate(runs,1):
            sides=''.join(split(y)[0] for y in Y)
            changes+=sum(a!=b for a,b in zip(sides,sides[1:]))
            links+=max(len(Y)-1,0)
            for ix,y in enumerate(Y):
                side,d=split(y)
                variants=[split(y,b,dx)[0] for b,dx in product([.5,.75,1,1.25],[-2,0,2])]
                groups.append(dict(area=i,roll=r['roll'],run=seq,number=ix+1,y_px=y,px_per_mm=s,
                    side=side,left_minus_right=d,same_of_12=variants.count(side),grid=int(i in grids)))
            for n in (1,2,3):
                for j in range(1,len(Y)-n-2):
                    seen.append((i,seq,n,Y[j],Y[j+n+1],' '.join(map(str,Y[j+1:j+n+1]))))
            if i not in (1,23):continue
            for side,a in [('L',img[:,:w//2]),('R',img[:,w//2:])]:
                yr=[y for y in Y if split(y)[0]==side]
                q=g.spectrum(a,s)
                pitch=sp.peak(q[np.unravel_index(q.argmax(),q.shape)[0]])
                delta=np.diff(yr)/s
                side_rows.append(dict(area=i,run=seq,side=side,marks=len(yr),ys=' '.join(map(str,yr)),
                    median_mm=median(delta) if len(delta) else '',max_mm=max(delta) if len(delta) else '',
                    fitted_grid_mm=sp.fit_grid(np.array(yr)/s),spectrum_mm=pitch))
                # Hypothetical assignments, no claim of consecutiveness. Not pooled with original series.
                for n in (1,2,3):
                    for j in range(1,len(yr)-n-2):
                        u,l=yr[j],yr[j+n+1]
                        distance=(l-u)/s
                        near=(u-yr[j-1]+yr[j+n+2]-l)/(2*s)
                        mask=a.copy()
                        mask[u+1:l]=0
                        pred,crops=g.from_pixels(mask,u,l,s)
                        mask[u+1:l]=255
                        assert (pred,crops)==g.from_pixels(mask,u,l,s)
                        other=ch.other(r['roll'],r['segment'])[1]
                        divided.append(dict(area=i,side=side,upper_px=u,lower_px=l,hidden=n,distance_mm=distance,
                            image_mm=pred,neighbours_mm=near,other_mm=other,
                            image=g.predict(distance,pred),neighbours=g.predict(distance,near),
                            other=g.predict(distance,other),constant=g.predict(distance,5.60)))
        summary.append(dict(area=i,roll=r['roll'],marks=sum(len(x) for x in src.values()),groups=sum(map(len,runs)),
                   consecutive_pairs=links,side_changes=changes,grid=int(i in grids),trials=int(r['gaps'])))
    assert seen==[(int(r['area']),int(r['run']),int(r['hidden']),int(r['upper_px']),int(r['lower_px']),r['hidden_px']) for r in R]
    assert len(seen)==289 and len(groups)==238
    return {'mark_summary':summary,'locations':groups,'split_spacing':side_rows,'split_trials':divided,'influence':influences(R,grids)}

# Positions approximate, after consulting Angelotti et al., Fig. 3d, band I and p. 28.
# Independent of the masking tests. x and y measured from upper left of w036.
boxes={'upper':(35,42,8,16),'lower':(0,21,39,45),'6':(0,21,45,51.5),
       '7':(0,21,51.5,58),'8':(0,21,58,65)}
step=columns.step
def region(im,box):
    a,b,c,d=map(columns.px,box)
    return im[c:d,a:b]
def centroid(im,box,t):
    v=np.maximum(region(im,box).astype(float)-t,0.)
    assert v.sum()>0
    x=(np.arange(v.shape[1])+columns.px(box[0])+.5)*step
    y=(np.arange(v.shape[0])+columns.px(box[2])+.5)*step
    return (float(x@v.sum(0)/v.sum()),float(y@v.sum(1)/v.sum()),int((v>0).sum()))
def lacuna(im):
    xref=10
    spots=[]; angle_tests=[]; shifts=[]; spectral=[]
    # These short remnants fall outside the dimensions specified for rule 2.
    for u in (45,39):
        for width in (21,20):
            q=g.spectrum(region(im,(0,width,u,65)),1/step)
            k=q.max(1).argmax()
            spec=sp.peak(q[k])
            spectral.append(dict(xmax=width,upper=u,lower=65,angle_deg=int(k)-3,mm=spec))
    s0=spectral[0]['mm']
    for threshold in (128,96,192):
        centers={}
        def log(name,box):
            x,y,n=centroid(im,box,threshold)
            spots.append(dict(threshold=threshold,feature=name,xmin=box[0],xmax=box[1],ymin=box[2],ymax=box[3],
                x_mm=x,y_mm=y,above_threshold=n))
            return x,y
        dx=[];dy=[]
        for key,box in boxes.items():
            centers[key]=log(key,box)
            if key not in ('6','7','8'):continue
            local=[log(key+'_'+str(j),(j,j+5,box[2],box[3])) for j in (0,5,10,15)]
            X,Y=np.array(local).T
            dx.extend(X-X.mean())
            dy.extend(Y-Y.mean())
        slope=np.dot(dx,dy)/np.dot(dx,dx)
        roll=median(float(r['spacing']) for r in g.read('expected/sheets.csv') if r['scroll']=='PHerc1667')
        alternatives=[('observed',slope),('horizontal',0.)]
        for j in (0,1,2):
            xx,yy=dx[4*j:4*j+4],dy[4*j:4*j+4]
            alternatives.append(('line_'+str(6+j),np.dot(xx,yy)/np.dot(xx,xx)))
        for label,m in alternatives+[(str(k),math.tan(math.radians(k))) for k in range(-5,6) if k]:
            H={k:y-m*(x-xref) for k,(x,y) in centers.items()}
            distance=H['lower']-H['upper']
            pitch=(H['8']-H['6'])/2
            angle_tests.append(dict(threshold=threshold,model=label,slope=m,angle_deg=math.degrees(math.atan(m)),
                 upper_y10_mm=H['upper'],lower_y10_mm=H['lower'],distance_mm=distance,
                 interval_67=H['7']-H['6'],interval_78=H['8']-H['7'],
                 local_mm=pitch,roll_mm=roll,local_count=g.predict(distance,pitch),roll_count=g.predict(distance,roll),spectrum_count=g.predict(distance,s0)))
            if label!='observed':continue
            for du,dl in product((0,-.5,.5,-1,1),repeat=2):
                v=distance+dl-du
                shifts.append(dict(threshold=threshold,upper_shift_mm=du,lower_shift_mm=dl,distance_mm=v,
                       local_count=g.predict(v,pitch),roll_count=g.predict(v,roll),spectrum_count=g.predict(v,s0)))
    return {'centroids':spots,'inclination':angle_tests,'boundary_offsets':shifts,'short_windows':spectral}

def get_w036(directory):
    im,seg=columns.load(36,directory)
    assert im.size==(4145,4988)
    return np.asarray(im)[:columns.px(66),:columns.px(44)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps',type=Path,help='Optional original map folder for the pixel check.')
    parser.add_argument('--out',type=Path,help='Export to a new directory instead of comparing tables.')
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Run without -O')
    im=np.asarray(Image.open(SAVED/'w036.png'))
    if args.maps:
        assert np.array_equal(im,get_w036(args.maps))
        print('w036 pixels and original JPEG checksum verified')
    if args.out:args.out.mkdir(parents=True,exist_ok=False)
    for result in (verify_marks(),compare(),lacuna(im)):
        for name,rows in result.items():
            f=name+'.csv'
            if args.out:g.save(args.out/f,rows)
            else:
                ref=g.read(SAVED/f)
                assert len(rows)==len(ref)
                for i,(r,q) in enumerate(zip(rows,ref)):
                    assert r.keys()==q.keys() and all(g.match(str(x) if x is not None else '',q[k]) for k,x in r.items()),(name,i,r,q)
                print('Verified',name,len(rows))
if __name__=='__main__':main()
