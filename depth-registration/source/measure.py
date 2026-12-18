"""Single-site CT measurement with frozen coefficients from the opposite field."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
p=d=9.362
o=17.5
dep=np.arange(-35.,36.,5)
axes=np.eye(2)[::-1]
radius=26
with np.load(Path(__file__).with_name('ridge.npz'),allow_pickle=False) as f:
    _model=dict(f)
def _axes(shape, center, normal, p):
    n=np.asarray(normal,float)
    if n.shape!=(2,) or not np.isfinite(n).all() or np.linalg.norm(n)==0:
        raise ValueError("normal must be finite and nonzero")
    n=n/np.linalg.norm(n)
    a=np.stack([n,[-n[1],n[0]]],1)*p
    c=np.asarray(center,float)
    if c.shape!=(2,) or not np.isfinite(c).all():
        raise ValueError("center must be finite")
    coords=(np.moveaxis(np.indices(shape),0,-1)-c)@a
    return c,a,coords[:,:,0],coords[:,:,1]

def _geometry(z, outside, p, d, origin):
    # The hidden columns are overwritten prior to validity tests or smoothing.
    z=np.where(outside[None,:,:],z,0).astype(np.float32)
    ok=outside & np.all(np.isfinite(z)&(z>0),axis=0)
    z[:,~ok]=0
    sigma=18./p
    def blur(a):
        return nd.gaussian_filter(np.where(ok,a,0.).astype(float),sigma,truncate=3,mode='constant')
    m=blur(1.)
    a=nd.gaussian_filter(z,(9./d,sigma,sigma),mode=('reflect','constant','constant'),truncate=3)
    a/=np.maximum(1.e-4,m)
    f=a[:-1]-a[1:]
    ix=np.flatnonzero(abs(np.arange(len(f))+.5-origin)*d<=45.)
    if not len(ix) or ix[0]<1 or ix[-1]+1>=len(f):
        raise ValueError('depth range inadequate for the edge search')
    j=f[ix].argmax(0)+ix[0]
    u,v,w=[np.take_along_axis(f,(j+n)[None],axis=0)[0] for n in [-1,0,1]]
    h=j+.5+np.clip(.5*(u-w)/np.minimum(u+w-2*v,-1.e-6),-.5,.5)
    valid=ok&(m>=.50)&(h-35./d>=0)&(h+35./d<=len(z)-1)
    return (h-origin)*d,valid,m,blur

def _profile(s,t,h,valid,m,blur,half,p):
    # Weighted interpolation along the strip. One grid node per lateral sample.
    grid=np.arange(np.floor(t.min()/p)-1,np.ceil(t.max()/p)+2)*p
    eff=blur(s)/np.maximum(m,.0001)
    cols=[]
    for sign in (-1,1):
        dist=s*sign-half
        good=valid&(dist>0)&(dist<=45.)
        n=dist[good];t1=t[good]
        values=np.stack([np.ones_like(n),eff[good],h[good],h[good]**2],axis=1)
        out=np.zeros((len(grid),4))
        for lo in range(0,len(grid),64):
            y=(grid[lo:lo+64,None]-t1)
            w=np.exp(-.5*((y/18.)**2+(n/18.)**2))
            w[abs(y)>54.]=0.
            out[lo:lo+64]=w@values
        cols.append(out)
    return grid,cols

def _sample(h,valid,q):
    b=np.moveaxis(q,-1,0)
    x=nd.map_coordinates(h,b,order=1,mode='constant',cval=0,prefilter=False)
    m=nd.map_coordinates(valid.astype(float),b,order=1,mode='constant',cval=0,prefilter=False)>.9999999
    return x,m

def diagnostics(z, center, normal, width, p=9.362, d=9.362, origin=17.5, query=None):
    """As predict, with auxiliary flank-only estimates. See README for the last dict."""
    z=np.asarray(z)
    if z.ndim!=3 or not (p>0 and d>0 and width>0) or not np.isfinite([p,d,width,origin]).all():
        raise ValueError('expected (Z,Y,X) and positive, finite geometry')
    c,a,s,t=_axes(z.shape[1:],center,normal,p)
    half=width/2.
    outside=abs(s)>half+1.e-9
    h,valid,m,blur=_geometry(z,outside,p,d,origin)
    grid,cols=_profile(s,t,h,valid,m,blur,half,p)
    if query is None:
        x,tq=s,t
        base,keep=h,valid
    else:
        query=np.asarray(query,float)
        if query.shape[-1:]!=(2,) or not np.isfinite(query).all():
            raise ValueError('query[...,2] in finite y,x coordinates required')
        qq=query.reshape(-1,2)
        x,tq=((qq-c)@a).T
        base,keep=_sample(h,valid,qq)
    stats=[]
    for col in cols:
        u,v,w,r=[np.interp(tq,grid,col[:,j],left=0,right=0) for j in range(4)]
        den=np.maximum(.0001,u)
        stats.append((u/(np.pi*(18./p)**2),v/den,w/den,np.sqrt(np.maximum(0,r/den-(w/den)**2))))
    (a0,l,h0,sd0),(a1,r,h1,sd1)=stats
    den=np.maximum(1.e-5,r-l)
    interp=h0+(x-l)*(h1-h0)/den
    has=(a0>=.45)&(a1>=.45)&(l<0)&(r>0)
    inner=abs(x)<=half+1.e-9
    support=np.where(inner,has,keep)
    answer=np.where(support,np.where(inner,interp,base),0.)
    sz=h.shape if query is None else query.shape[:-1]
    aux=dict(left=h0,right=h1,sleft=l,sright=r,mleft=a0,mright=a1,sdleft=sd0,sdright=sd1,inner=inner)
    return answer.reshape(sz),support.reshape(sz),{k:v.reshape(sz) for k,v in aux.items()}

def predict(z,center,normal,width,p=9.362,d=9.362,origin=17.5,query=None):
    """Given [Z,Y,X], center=(y,x) and normal=(dy,dx), mask a full strip w=width µm.
    Pixel centres are integer indices. query[...,2] is in patch units (y,x).
    Return (h_um,valid) in query shape or [Y,X]. h_um is outward from origin.
    Invalid entries are filled with zero. Outside the strip use the local detector.
    """
    return diagnostics(z,center,normal,width,p,d,origin,query)[:2]
def at(x,q):
    return nd.map_coordinates(x,np.moveaxis(q,-1,0),order=1,mode='constant',cval=0,output=float,prefilter=False)
def U(x):return x[...,5:10].mean(-1)-.5*(x[...,:4].mean(-1)+x[...,-4:].mean(-1))
def smooth(z,ok,w=18.,g=9.):
    mass=nd.gaussian_filter(ok.astype('f'),w/p,truncate=3)
    a=nd.gaussian_filter(z,(g/d,w/p,w/p),truncate=3)/np.maximum(.0001,mass)
    return a,mass
def edge(z,ok,w=18.):
    a,m=smooth(z,ok,w=w)
    f=a[:-1]-a[1:]
    ix=np.flatnonzero(abs(np.arange(len(f))+.5-o)*d<=45.)
    j=f[ix].argmax(0)+ix[0]
    u,v,w=[np.take_along_axis(f,(j+n)[None],0)[0] for n in [-1,0,1]]
    h=j+.5+np.clip(.5*(u-w)/np.minimum(u+w-2*v,-1.e-6),-.5,.5)
    valid=ok&(m>=.80)&(h+dep[0]/d>=0)&(h+dep[-1]/d<=len(z)-1)
    return h,valid
def get(a,h):
    g=dep.reshape((-1,)+(1,)*np.ndim(h))/d+h
    l=np.floor(g).astype(int).clip(0,len(a)-2)
    x=np.take_along_axis(a,l,0);y=np.take_along_axis(a,l+1,0)
    return x+(y-x)*(g-l)
def support(z,w,axis):
    center=np.array(z.shape[1:])//2
    distance=(np.moveaxis(np.indices(z.shape[1:]),0,-1)-center)@axis
    return center,abs(distance)*p<=w/2
def flank(z,w,axis):
    c,inner=support(z,w,axis)
    masked=np.where(inner[None],0.,z)
    h,valid,m,blur=_geometry(masked,~inner,p,d,o)
    g,v,aux=diagnostics(z,c,axis,w,query=c)
    assert v
    t=axis[::-1]
    near=np.floor(w/(2*p))+1
    means=[];std=[];coverage=[]
    for offset in [0,3,6,12]:
        for tangent in [0,4,8]:
            q=np.rint([c+side*(near+offset)*axis+b*t for b in (-tangent,tangent) for side in (-1,1)]).astype(int)
            assert not np.any(inner[q[:,0],q[:,1]])
            a=valid[q[:,0],q[:,1]]
            hv=np.where(a,h[q[:,0],q[:,1]],g)
            means.append(hv.mean());std.append(hv.std());coverage.append(a.mean())
    feat=np.r_[np.array(means)-g,g]
    uncert=np.r_[abs(feat),std,coverage,abs(aux['left']-aux['right']),aux['sdleft']+aux['sdright']]
    return feat,uncert
def _patch(z,center,normal,width):
    z=np.asarray(z)
    q=np.asarray(center,float);n=np.abs(np.asarray(normal,float))
    if z.ndim!=3 or z.shape[0]!=28 or q.shape!=(2,) or not np.isfinite(q).all() or np.any(q!=np.rint(q)):
        raise ValueError('expected (28,Y,X) and a finite integer center in y,x pixels')
    if n.shape!=(2,) or (n>0).sum()!=1 or not np.isfinite(n).all() or width != 72:
        raise ValueError('only axis-aligned normals and width 72 um')
    i,j=q.astype(int)
    if i<30 or j<30 or i+30>=z.shape[1] or j+30>=z.shape[2]:
        raise ValueError('need at least 30 pixels on each side')
    return z[:,i-30:i+31,j-30:j+31],(n>0).astype(float)

def predict_select(z,center,normal,width,train='mean'):
    """Return original h_um, valid, keep, margin. A nonpositive margin means lower predicted error.
    Center is integer. Input pitch/depth=9.362 um, origin=17.5, 28 levels. Margin 30 px each side.
    An unknown deployment field uses the mean of the two frozen score-minus-threshold values.
    train='nu' or 'nu2' selects just that training field, for cross-field replication.
    """
    if train not in ('mean','nu','nu2'):raise ValueError('train must be mean, nu or nu2')
    raw,axis=_patch(z,center,normal,width)
    _,inner=support(raw,width,axis)
    raw=np.where(inner[None],0.,raw)
    h,valid=predict(raw,[30,30],axis,width,query=[30,30])
    if not valid:return 0.,False,False,float('nan')
    _,feature=flank(raw,width,axis)
    use=(_model['width']==width)&((train=='mean')|(_model['train']==train))
    b=_model['risk'][use]
    margin=float((b[:,1:]@feature+b[:,0]-_model['threshold'][use]).mean())
    return float(h),True,margin<=0,margin

def strict_reference(z,center,normal,width):
    """Audit only. Central reference computed exclusively from hidden columns, return h_um and valid."""
    raw,axis=_patch(z,center,normal,width)
    _,inner=support(raw,width,axis)
    a=np.where(inner[None],raw,0.).astype('f')
    ok=(a.min(0)>0)&np.isfinite(a).all(0)
    a[:,~ok]=0.
    h=edge(a,ok)[0][30,30]
    mass=nd.gaussian_filter(ok.astype('f'),18./9.362,truncate=3)[30,30]
    valid=bool(ok[30,30] and mass>.2)
    return float((h-17.5)*9.362) if valid else 0.,valid
def selections(lib,k):
    y=lib['label'](k)
    g=lib['points'](k,'coarse',False)
    origin=g[0,0]
    v=np.stack([g[1,0]-origin,g[0,1]-origin])
    iv=np.linalg.inv(v)
    back=(g-origin)@iv
    assert np.max(abs(back-lib['lattice'](y.shape)))<1.e-6
    lo,hi=g.min((0,1)),g.max((0,1))
    ll=np.ceil(lo/6.).astype(int)*6
    q=np.moveaxis(np.mgrid[ll[0]:hi[0]:6,ll[1]:hi[1]:6],0,-1).reshape(-1,2).astype(int)
    opt=(q-origin)@iv
    center=at(y,opt)
    corners=opt[:,None,:]+radius*np.array([[1,1],[1,-1],[-1,1],[-1,-1]])@iv
    support=((corners>=2)&(corners<=(np.array(y.shape)-3))).all((1,2))
    match=(center>=.8)&support
    patch=lib['lattice']((53,53))-radius
    samples=patch@iv
    a=opt[match]
    return q[match],a,samples,y,len(q),int((center>=.8).sum()),iv
def inject(raw,L,axis,width,inner):
    _,mask=support(raw,width,axis)
    include=mask if inner else ~mask
    arr=np.where(include[None],raw,0.).astype('f')
    good=(arr.min(0)>0)&np.isfinite(arr).all(0)
    arr[:,~good]=0.
    h=edge(arr,good)[0]
    lev=np.pad(L,4)
    addition=(10.*lev[None]*good[None]*np.exp(-.5*((np.arange(28)[:,None,None]-h)*d/8.)**2)).astype('f')
    return addition
def center_profile(z):
    raw=z[:,26:35,26:35].astype('f')
    good=raw.min(0)>0;raw[:,~good]=0.
    a,m=smooth(raw,good,10.,0.)
    assert m[4,4]>.1
    return a[:,4,4]
def trial(raw,L,axis,width,train,h0,check=False):
    c=[30,30]
    a=raw.astype('f')
    plus=inject(raw,L,axis,width,True)
    outer=inject(raw,L,axis,width,False)
    inside=a+plus;total=inside+outer
    h1,v,flag,margin=predict_select(total,c,axis,width,train)
    assert v
    if check:
        _,mask=support(raw,width,axis)
        z=np.where(mask[None],np.nan,raw)
        t=inject(z,L,axis,width,False)
        np.testing.assert_array_equal(t,outer)
        for i,b in enumerate([a,inside,a+outer,z+t]):
            q,valid=predict(b,c,axis,width,query=c)
            assert valid and abs(q-(h0 if i<2 else h1))<1.e-6
    init,mid,end=[center_profile(v) for v in [a,inside,total]]
    curves=np.array([get(init,o+h0/d),get(mid,o+h0/d),get(end,o+h0/d),get(end,o+h1/d),get(init,o+h1/d)])
    val=U(curves)
    geom=val[4]-val[0];layer=val[3]-val[4]
    assert abs(val[3]-val[0]-geom-layer)<1.e-6
    return h1,margin,curves
def toy():
    from scipy.special import ndtr
    arr=np.broadcast_to(150-90*ndtr(((np.arange(28)-o)*d/15.)[:,None,None]),(28,61,61)).astype('f')
    for w in [72]:
        for ax in axes:
            h0,v=predict(arr,[30,30],ax,w,query=[30,30]);assert v
            for b in [arr,np.full_like(arr,80.)]:
                h0,v=predict(b,[30,30],ax,w,query=[30,30])
                assert v
                h1,margin,crv=trial(b,np.zeros((53,53)),ax,w,'nu',h0,True)
                assert abs(h1-h0)<1.e-6 and np.max(np.ptp(crv,axis=0))<1.e-5
                trial(b,np.ones((53,53)),ax,w,'nu',h0,True)
    print('PASS. Flat and step profiles, zero effect, independent outer generation',flush=True)
conditions=[
    ('reference',10.,8.,0.,1.),
    ('half',5.,8.,0.,1.),('double',20.,8.,0.,1.),
    ('thin',10.,4.,0.,1.),('broad',10.,16.,0.,1.),
    ('inward',10.,8.,-p/2,1.),('outward',10.,8.,p/2,1.),
    ('outside25',10.,8.,0.,.25),('outside50',10.,8.,0.,.5)]
def doses(z,t,sigma):return np.exp(-.5*((z-t)/sigma)**2)
def split_geometry(raw,mask):
    h=np.zeros(mask.shape)
    for part in (mask,~mask):
        a=np.where(part[None],raw,0.).astype('f')
        ok=(a.min(0)>0)&np.isfinite(a).all(0)
        a[:,~ok]=0.
        h[part]=edge(a,ok)[0][part]
    return (np.arange(28)[:,None,None]-h)*d
def evaluate_patch(z,L,h0,axis):
    _,inside=support(z,72,axis)
    y=split_geometry(z,inside)
    a=z.astype('f')
    share=np.pad(L,4)*(z.min(0)>0)
    init=center_profile(a);before=get(init,o+h0/d)
    profiles=[];heights=[]
    for name,l,sigma,offset,external in conditions:
        amount=(l*share[None]*doses(y,offset,sigma)).astype('f')
        amount[:,~inside]*=external
        v=a+amount
        h,valid=predict(v,[30,30],axis,72,query=[30,30])
        assert valid
        new=center_profile(v)
        profiles.append([before,get(new,o+h0/d),get(new,o+h/d)])
        heights.append(h)
    profiles=np.array(profiles)
    np.testing.assert_allclose(profiles[2,1]-before,2*(profiles[0,1]-before),rtol=0.,atol=1.e-4)
    for i in [7,8]:np.testing.assert_array_equal(profiles[0,1],profiles[i,1])
    return np.array(heights),profiles
