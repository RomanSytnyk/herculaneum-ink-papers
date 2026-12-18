"""Offline optical alignment and controlled addition. Supply the objects listed in sources.csv."""
from pathlib import Path
import argparse, csv, hashlib, io, json, os, sys, importlib.util
if not __debug__: raise RuntimeError('Run without -O so numerical checks are active.')
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'fragment'
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
R=module('registration')
M=module('measure')
def records(f):
    with f.open(encoding='utf-8') as g:return list(csv.DictReader(g))
def output(name,data):
    with (destination/name).open('w',newline='',encoding='utf-8') as g:
        w=csv.DictWriter(g,data[0],lineterminator='\n');w.writeheader();w.writerows(data)
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-5)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
files={r['file']:r for r in records(ROOT/'sources.csv')}
def item(name):
    entry=files[name]
    f=source/name
    if not f.is_file():raise FileNotFoundError(f'Missing {name}. See sources.csv for the original object.')
    assert f.stat().st_size==int(entry['bytes']),name
    with f.open('rb') as g:
        assert hashlib.file_digest(g,'sha256').hexdigest()==entry['sha256'],name
    return f
pitch={'coarse':9.362,'mid':17.268,'fine':17.72}
depth={'coarse':9.362,'mid':4.317,'fine':2.215}
origin={'coarse':17.5,'mid':35.5,'fine':71.5}
steps={'A':(.68793625,14),'B':(.34,14),'C':(.34,28)}
fields=['eta','iota_tau','nu','nu2']
R.targets=read(ROOT/'landmarks.json')
R.basegrid=14*.68793625
def assemble(s):
    v=read(ROOT/'volumes.json')[s]
    cube=np.zeros(v['shape'],dtype='u1')
    keys=[key for key,entry in files.items() if entry['group']==s]
    for key in keys:
        y,x=[int(t)*128 for t in key.split('/')[-2:]]
        tile=cube[:,y:y+128,x:x+128]
        block=np.fromfile(item(key),dtype='u1').reshape(len(cube),128,128)
        tile[:]=block[:,:tile.shape[1],:tile.shape[2]]
    buf=io.BytesIO()
    np.lib.format.write_array_header_1_0(buf,dict(descr='|u1',fortran_order=False,shape=cube.shape))
    digest=hashlib.sha256(buf.getvalue());digest.update(memoryview(cube))
    assert digest.hexdigest()==v['digest']
    h=np.zeros(cube.shape[1:],'f');m=np.zeros_like(h,bool)
    for i in range(0,len(m),112):
        low=max(0,i-12);high=min(i+112,len(m))
        a,b=R.relief(cube[:,low:high+12],pitch[s],depth[s],origin[s])
        h[i:high]=a[i-low:high-low];m[i:high]=b[i-low:high-low]
    assert m.sum()==v['n']
    print(s,len(keys),'blocks verified and assembled,',int(m.sum()),'usable CT profiles',flush=True)
    return cube,h,m
def optical():
    data={}
    for k in fields:
        axes=[r for r in records(DATA/'axes.csv') if r['field']==k]
        xys={r['axis']:r for r in axes}
        with item('optical/'+k+'.txt').open('rb') as f:
            x=np.fromstring(f.readline().strip().strip(b';'),sep=';')
            a=np.empty((int(xys['row']['n']),len(x)),dtype=np.float32)
            y=[]
            for j,line in enumerate(f):
                v,t=line.rstrip().split(b';',1);y.append(float(v))
                a[j]=np.fromstring(t.rstrip(b';'),dtype=np.float32,sep=';')
        for d,values in [('row',y),('col',x)]:
            r=xys[d]
            assert len(values)==int(r['n']) and np.all(np.diff(values)>0)
            close([values[0],values[-1]],[float(r[c]) for c in ('first','last')])
        with Image.open(item('optical/'+k+'_label.png')) as im:
            label=np.asarray(im)>0
        assert label.shape==a.shape
        for b in (14,28):
            grouped=R.block(a,b)
            good=np.isfinite(grouped).mean((2,3))>=.8
            z=np.zeros(good.shape,dtype='f')
            for j in range(0,len(z),16):
                use=good[j:j+16]
                if use.any():z[j:j+16][use]=np.nanmedian(grouped[j:j+16][use].reshape(-1,b*b),axis=1)
            data[k,b]=(z,good,R.block(label,b).mean((2,3)))
        print('Read and checked optical field',k,a.shape,flush=True)
    return data

def evaluate(s,tag,k,f,z,m,v,c):
    grid=R.grid;p=R.p;b=steps[tag][1]
    expected=[r for r in records(DATA/'matches.csv') if (r['scan'],r['case'],r['field'])==(s,tag,k)]
    pp=[r for r in records(DATA/'patches.csv') if (r['scan'],r['case'],r['field'])==(s,tag,k)]
    u=R.region(m,'test');x=R.band(z,u,grid,16,75)
    for row in expected:
        matrix=np.array(f['model'])
        if row['kind']=='plane':matrix[-1]=0
        q=R.plan(z,m)@matrix/p
        offsets=np.array([[0,0],[-250,0],[250,0],[0,-250],[0,250]])/p
        start=np.maximum(0,np.floor(q.min((0,1))).astype(int)-80)
        end=np.ceil(q.max((0,1))).astype(int)+80
        window=np.s_[start[0]:end[0],start[1]:end[1]]
        good=u.copy()
        for d in offsets:good &= R.at(v[window],q-start+d)>.999
        r=[R.corr(x[good],R.at(c[window],q[good]-start+d)) for d in offsets]
        close([f['r'],f['gap'],good.sum()/u.sum(),r[0],max(r[1:])],
              [float(row[t]) for t in ('fit','lead','cover','r','ctrl')])
        parts=R.patches(u.shape) if row['mode']=='physical' else R.other(k,u.shape)
        pieces=R.local(q-start,x,u,v[window],c[window],R.basegrid,parts)
        prev=[t for t in pp if t['kind']==row['kind'] and t['mode']==row['mode']]
        assert len(parts)==int(row['possible']) and len(pieces)==len(prev)
        for t,a in zip(prev,pieces):
            close([a[j] for j in ('id','n','best','dy','dx')],[float(t[j]) for j in ('id','n','best','dy','dx')])
        if row['kind']=='plane' and row['mode']=='physical':
            result,_=R.landmarks(k,z,m,q,grid,b,v,c)
            old,=[r for r in records(DATA/'landmark_counts.csv') if (r['scan'],r['case'],r['field'])==(s,tag,k)]
            for j in ('valid','pos','neg'):assert int(result[j])==int(old[j])
            line=dict(scan=s,case=tag,field=k,r=r[0],best_control=max(r[1:]),patches=len(pieces),hits=result['hits'])
            projected=q
    return line,projected

def flanks(cube,positions):
    reference=records(DATA/'sites.csv')
    curves=np.load(DATA/'flanks.npz',allow_pickle=False)['profiles']
    variants=dict(np.load(DATA/'variants.npz',allow_pickle=False))
    assert list(variants['condition'])==[x[0] for x in M.conditions]
    M.toy()
    ix=j=kept=0;worst=0.;ids={int(t['id']) for t in reference}
    allcurves=[];alldose=[];heights=[]
    for field in ('nu','nu2'):
        q,a,step,y=positions['A',field][:4]
        train='nu' if field=='nu2' else 'nu2'
        for (iy,ixx),(u,v) in zip(q,a):
            n=ix;ix+=1
            L=R.at(y,step+[u,v]).astype('f')
            raw=cube[:,iy-30:iy+31,ixx-30:ixx+31]
            candidates=[]
            for ia,axis in enumerate(M.axes):
                h,ok,accept,margin=M.predict_select(raw,[30,30],axis,72,train)
                if ok:candidates.append((margin,ia,h,accept,M.strict_reference(raw,[30,30],axis,72)[1]))
            if not candidates or not min(candidates)[4]:
                assert n not in ids
                continue
            margin,ia,h0,accept,_=min(candidates);axis=M.axes[ia]
            t=reference[j]
            assert (field,n,int(u//50*100+v//50),'xy'[ia],accept)==(t['field'],int(t['id']),int(t['cell']),t['axis'],float(t['margin0'])<=0)
            close([margin,h0],[float(t['margin0']),float(t['h0'])])
            h1,_,crv=M.trial(raw,L,axis,72,train,h0,n%100==0)
            close(h1,float(t['h1']));close(crv,curves[j]);allcurves.append(crv)
            worst=max(worst,np.max(abs(crv-curves[j])))
            if accept:
                hs,profiles=M.evaluate_patch(raw,L,h0,axis)
                close(hs,variants['height'][kept]);close(profiles,variants['profiles'][kept])
                worst=max(worst,np.max(abs(hs-variants['height'][kept])),np.max(abs(profiles-variants['profiles'][kept])))
                heights.append(hs);alldose.append(profiles);kept+=1
            j+=1
            if j%250==0:print('profiles',j,'accepted',kept,flush=True)
    assert (ix,j,kept)==(1305,1303,985)
    np.savez_compressed(destination/'flanks.npz',profiles=np.array(allcurves),depth=M.dep)
    np.savez_compressed(destination/'variants.npz',profiles=np.array(alldose),height=np.array(heights),condition=variants['condition'])
    print('coarse: verified selection, curves and all nine settings',ix,j,kept,'max error',worst,flush=True)

def scan(s,data):
    R.p=pitch[s]
    cube,h,v=assemble(s)
    ct,prepared=R.prepare(h,v,R.p)
    c=R.band(h,v,R.p,16,75)
    results=[];positions={};anchors=read(DATA/'maps.json')[s];maps={}
    for tag,(step,b) in steps.items():
        R.grid=step*b;maps[tag]={}
        if s=='coarse':print('Synthetic error, µm',tag,R.synthetic()['err'],flush=True)
        for k in fields:
            z,m,y=data[k,b]
            f=R.search((z,m),ct,prepared,R.p)
            assert len(f['fits'])==12
            close(f['model'],anchors[tag][k])
            maps[tag][k]=np.array(f['model']).tolist()
            line,q=evaluate(s,tag,k,f,z,m,v,c)
            results.append(line);print(line,flush=True)
            if s=='coarse':
                sel=M.selections(dict(label=lambda _:y,points=lambda *_:q,lattice=R.lattice),k)
                positions[tag,k]=sel
                prev,=[x for x in records(DATA/'transfer.csv') if x['case']==tag and x['field']==k]
                assert int(prev['marked'])==len(sel[0])
                assert len(set(map(tuple,sel[0])) & set(map(tuple,positions['A',k][0])))==int(prev['common_A'])
    output(s+'.csv',results)
    (destination/(s+'_maps.json')).write_text(json.dumps(maps,indent=2)+'\n')
    if s=='coarse':flanks(cube,positions)

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('objects',type=Path,help='Local folder with the paths listed in sources.csv')
    args.add_argument('out',type=Path,help='New directory for computed profiles and checks')
    args.add_argument('--scan',choices=['coarse','fine','mid','all'],default='all')
    config=args.parse_args()
    source=config.objects.resolve();destination=config.out.resolve()
    destination.mkdir(parents=True,exist_ok=False)
    data=optical()
    for s in (['coarse','fine','mid'] if config.scan=='all' else [config.scan]):
        scan(s,data)
    print('Source checks passed.',flush=True)
