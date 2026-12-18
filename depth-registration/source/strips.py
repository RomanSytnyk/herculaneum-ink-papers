"""Direct edge and paired width controls with fixed optical strip locations."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
import argparse, importlib.util
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('replay',root/'replay.py')
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
at=core.R.at
dep=np.arange(-35.,36.,5)
p=d=9.362
o=17.5
def query_points(grid):
    q=(grid+.5)/2-.5
    i,j=np.floor(q).astype(int).transpose(-1,*range(q.ndim-1))
    return q,i,j
def quality(valid,ij):
    q,i,j=ij;inside=(i>=0)&(i<len(valid)-1)&(j>=0)&(j<valid.shape[1]-1)
    i=i.clip(0,len(valid)-2);j=j.clip(0,valid.shape[1]-2)
    return inside&valid[i,j]&valid[i+1,j]&valid[i,j+1]&valid[i+1,j+1]
def avg(x,ok):
    n=ok.sum((-1,-2))
    return np.where(n>=80,(x*ok).sum((-1,-2))/np.maximum(n,1),np.nan)
def inject(z,p,d,o):
    valid=z.min(0)>0
    z=z.astype('f');z[:,~valid]=0.
    def smooth(signal,w,g):
        t=nd.gaussian_filter(signal,(g/d,w/p,w/p),truncate=3)
        mass=nd.gaussian_filter(valid.astype('f'),w/p,truncate=3)
        return t/np.maximum(mass,.0001),mass
    def locate(signal):
        a,m=smooth(signal,18,9)
        f=a[:-1]-a[1:];del a
        ix=np.flatnonzero(abs(np.arange(len(f))+.5-o)*d<=45.)
        j=f[ix[0]:ix[-1]+1].argmax(0)+ix[0]
        u,v,w=[np.take_along_axis(f,(j+n)[None],0)[0] for n in [-1,0,1]]
        delta=np.clip(.5*(u-w)/np.minimum(u+w-2*v,-1.e-6),-.5,.5)
        mid=j+.5+delta
        use=valid&(m>=.80)&(mid+dep[0]/d>=0)&(mid+dep[-1]/d<=len(z)-1)
        return mid,use
    mid,use=locate(z)
    def curve(a,center):
        r=[]
        for k in dep:
            g=center+k/d
            lo=np.clip(np.floor(g).astype(int),0,len(a)-2)
            v=np.take_along_axis(a,lo[None],0)[0];w=np.take_along_axis(a,(lo+1)[None],0)[0]
            r.append(v+(w-v)*(g-lo))
        return np.stack(r)
    init=curve(smooth(z,10,0.)[0],mid)
    for i in range(len(z)):z[i]+=valid*10*np.exp(-.5*((i-mid)*d/8.)**2)
    again,more=locate(z)
    a=smooth(z,10,0.)[0]
    return np.stack([init,curve(a,mid),curve(a,again)]),d*(again-mid),use,more
def stripe(nx,centers,w):
    r=centers[1]-centers[0];r=r/np.linalg.norm(r)
    return abs(((np.indices(nx).transpose(1,2,0)-centers[1])@r)*p)<=w/2
def translate(z,t):
    return z+(np.concatenate([z[:1],z[:-1]],axis=0)-z)*(t/d)
def cut(z,o,centers,cases):
    ok=z.min(0)>0;z=z.astype('f');z[:,~ok]=0
    def smooth(a,x,y):
        m=nd.gaussian_filter(ok.astype('f'),x/p,truncate=3)
        return nd.gaussian_filter(a,(y/d,x/p,x/p),truncate=3)/np.maximum(.0001,m),m
    def locate(v):
        b,m=smooth(v,18,9)
        f=b[:-1]-b[1:]
        ind=np.flatnonzero(abs(np.arange(len(f))+.5-o)*d<=45.)
        j=f[ind].argmax(0)+ind[0]
        u,b,w=[np.take_along_axis(f,(j+n)[None],0)[0] for n in [-1,0,1]]
        h=j+.5+np.clip(.5*(u-w)/np.minimum(u+w-2*b,-1.e-6),-.5,.5)
        return h,ok&(m>=.80)&(h+dep[0]/d>=0)&(h+dep[-1]/d<=len(z)-1)
    def get(a,h):
        g=h+dep[:,None,None]/d
        l=np.floor(g).astype(int).clip(0,len(a)-2)
        x=np.take_along_axis(a,l,0);y=np.take_along_axis(a,l+1,0)
        return x+(y-x)*(g-l)
    h,valid=locate(z)
    before=get(smooth(z,10,0)[0],h)
    profiles=[];heights=[]
    delta=10*np.exp(-.5*((np.arange(len(z))[:,None,None]-h)*d/8.)**2)
    for mode in cases:
        m=stripe(h.shape,centers,144 if mode=='shift' else float(mode))
        zz=z.copy()
        if mode=='shift':
            zz[:,m]=translate(z,2)[:,m]
        elif mode!='0':
            zz+=(ok&m)*delta
        g,b=locate(zz);valid&=b
        a=smooth(zz,10,0)[0]
        profiles.extend([get(a,h),get(a,g)])
        heights.append(d*(g-h))
    return np.stack([before]+profiles),np.stack(heights),valid

def direct(cube,grid,loc,s):
    p0,d,o=core.pitch[s],core.depth[s],core.origin[s]
    ij=query_points(loc);q=ij[0]
    y0,x0=ij[1].min(),ij[2].min();y1,x1=ij[1].max()+2,ij[2].max()+2
    g=grid[y0:y1,x0:x1];js=(q-[y0,x0],ij[1]-y0,ij[2]-x0)
    margin=int(65/p0)+3
    a,b=np.floor(g.min((0,1))).astype(int)-margin
    c,e=np.ceil(g.max((0,1))).astype(int)+margin
    assert min(a,b)>=0 and c<=cube.shape[1] and e<=cube.shape[2]
    curves,dh,orig,recomputed=inject(cube[:,a:c,b:e],p0,d,o)
    u=g-[a,b]
    ok1=quality(at(orig,u)>.999,js)
    common=ok1&quality(at(recomputed,u)>.999,js)
    def vals(layer):return at(at(layer,u),js[0])
    prof=np.array([[avg(vals(v),common) for v in group] for group in curves]).transpose(2,3,0,1)

    return prof,avg(vals(dh),common),common.sum((-1,-2)),ok1.sum((-1,-2))
def width(cube,grid,loc):
    data=[]
    for item in loc:
        q,i,l=query_points(item)
        y0,x0=i.min(),l.min();y1,x1=i.max()+2,l.max()+2
        g=grid[y0:y1,x0:x1];js=(q-[y0,x0],i-y0,l-x0)
        a,b=np.floor(g.min((0,1))).astype(int)-10
        c,e=np.ceil(g.max((0,1))).astype(int)+10
        assert min(a,b)>=0 and c<=cube.shape[1] and e<=cube.shape[2]
        u=g-[a,b]
        centers=np.stack([at(v,js[0]).mean((1,2)) for v in u.transpose(2,0,1)],axis=-1)
        data.append((cube[:,a:c,b:e],u,js,centers))
    def measure(case,t):
        z,u,js,c=t
        curves,dh,valid=cut(z,o,c,case)
        m=quality(at(valid,u)>.999,js)
        def fun(v):return avg(at(at(v,u),js[0]),m)
        hh=np.array([fun(v) for v in dh])
        a=np.array([[fun(v) for v in group] for group in curves]).transpose(0,2,1)
        return a,hh,m.sum((1,2))

    return list(map(np.array,zip(*[measure(['144','72','36','shift'],t) for t in data])))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('objects',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    core.source=args.objects;core.destination=args.out
    args.out.mkdir(exist_ok=False,parents=True)
    loc=core.np.load(root/'strips.npz',allow_pickle=False)
    maps=core.read(core.DATA/'maps.json')
    dims={(k['field'],k['axis']):int(k['n'])//14 for k in core.records(core.DATA/'axes.csv')}
    reference=core.records(core.DATA/'injection_meta.csv')
    raw=np.load(core.DATA/'injection.npz',allow_pickle=False)['profiles']
    w0=np.load(core.DATA/'width.npz',allow_pickle=False)
    tmp={}
    for s in ('coarse','mid','fine'):
        cube=core.assemble(s)[0]
        for k in ('nu','nu2'):
            shape=tuple(dims[k,j] for j in ('row','col'))
            xy=(core.R.lattice(shape)-(np.array(shape)-1)/2)*core.R.basegrid
            grid=np.dstack([np.ones(shape),xy,np.zeros(shape)])@np.array(maps[s]['A'][k])/core.pitch[s]
            use=loc['field']==k
            a,dh,n,n0=direct(cube,grid,loc['q'][use],s)
            for i,num in enumerate(loc['number'][use]):
                for h in range(2):
                    tmp[k,s,num,h]=(a[i,h],dh[i,h],n[i,h],n0[i,h])
            if s=='coarse':
                sel=w0['field']==k
                assert np.array_equal(loc['number'][use],w0['idx'][sel])
                for name,values in zip(['profiles','dh','n'],width(cube,grid,loc['q'][use])):
                    core.close(values,w0[name][sel])
        del cube
    assert len(tmp)==len(reference)==len(raw)
    result=[]
    for t,b in zip(reference,raw):
        a,h,n,o=tmp[t['field'],t['scan'],t['id'],int(t['side'])]
        core.close(a,b);core.close(h,float(t['dh']))
        assert n==int(t['n']) and o==int(t['original'])
        result.append(a)
    np.savez_compressed(args.out/'injection.npz',profiles=result)
    print('All three direct-edge controls and four paired conditions matched the stored profiles.')
if __name__=='__main__':main()
