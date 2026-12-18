"""Relief, global search and local checks for the four optical fields."""
import numpy as np
from scipy import ndimage as nd, optimize, fft
import math
def at(x,q,k=1,fill=0):return nd.map_coordinates(x,np.moveaxis(q,-1,0),order=k,mode='constant',cval=fill,output=float,prefilter=False)
def lattice(shape):return np.moveaxis(np.indices(shape,dtype=float),0,-1)
def block(x,b):
    h,w=np.array(x.shape[:2])//b
    return x[:h*b,:w*b].reshape(h,b,w,b,*x.shape[2:]).swapaxes(1,2)
def Rxy(d):
    t=np.deg2rad(d);a=np.cos(t);b=np.sin(t)
    return np.array([[a,-b],[b,a]])
def normal(a):
    t=a-a.mean()
    return t/max(1e-10,np.sqrt((t*t).mean()))
def corr(a,b):return float((normal(a)*normal(b)).mean())
def blur(a,m,s):
    t=nd.gaussian_filter(np.where(m,a,0.).astype('f'),s,truncate=3)
    v=nd.gaussian_filter(m.astype('f'),s,truncate=3)
    return t/np.maximum(v,1.e-7)
def band(a,m,p,s,t):
    l=blur(a,m,s/p);h=blur(a,m,t/p)
    x=l-h
    power=np.sqrt(np.maximum(0,blur(x*x,m,1.3*t/p)))
    return np.where(m,np.tanh(x/np.maximum(2.,power*1.35)),0.).astype('f')
def relief(z,p,d,point):
    valid=z.min(0)>0
    z=z.astype('f')
    u=nd.gaussian_filter(z,(9/d,13/p,13/p),truncate=3)
    g=u[:-1]-u[1:]
    z0=(np.arange(len(g))+.5-point)*d
    g*=np.exp(-.5*(z0[:,None,None]/68)**2)
    g[np.abs(z0)>78]=-1.e4
    j=g.argmax(0)
    def val(h):return np.take_along_axis(g,h[None],axis=0)[0].astype(float)
    smooth=np.clip(j,1,len(g)-2)
    a,b,c=val(smooth-1),val(smooth),val(smooth+1)
    off=np.clip(.5*(a-c)/np.minimum(a+c-2*b,-1.e-5),-.5,.5)
    h=(j+.5-point+off)*d
    layers=np.abs((np.arange(len(z))-point)*d)<48
    amp=z[layers].mean(0)
    return np.where(valid,.62*h+.38*(nd.gaussian_filter(amp,12/p)-74)*2.65,0.).astype('f'),valid
def region(m,name):
    q=(np.arange(len(m))+.5)/len(m)
    y=(q<.24)|(q>.76) if name=='fit' else ((q>=.30)&(q<.70) if name=='test' else np.ones(len(m),bool))
    return m&y[:,None]
def plan(a,m):
    r=region(m,'fit');q=(lattice(a.shape)-(np.array(a.shape)-1)/2)*grid
    b=np.concatenate((np.ones(a.shape+(1,)),q),axis=2)
    t=np.linalg.lstsq(b[r],a[r],rcond=None)[0]
    z=np.clip(a-b@t,-170,170)
    return np.dstack((b,z))
def project(b,f):return b@np.array(f).reshape(4,2)
def ctcoords(b,f,p):return project(b,f)/p
stages=[(41,210),(24,127),(16,75)]
def makeFFT(ct,p):
    step=round(37/p)
    x=ct[0][::step,::step];v=ct[1][::step,::step]
    shp=[fft.next_fast_len(d+236) for d in x.shape]
    return (fft.rfft2(np.stack([v,x,x*x]).astype('f'),shp,axes=(1,2),workers=1),shp,x.shape,p*step)
def globalfit(u,m,prepared):
    buf,sz,shape,p=prepared
    center=(np.array(u.shape)-1)/2
    rad=int(np.ceil(np.linalg.norm(center)*grid*1.1/p))+2
    assert 2*rad<=236
    g=(lattice((rad*2+1,)*2)-rad)*p
    def match(a,t):
        b=fft.rfft2(np.stack([a,t])[:,::-1,::-1].astype('f'),sz,axes=(1,2),workers=1)
        d=fft.irfft2(np.stack([buf[0]*b[0],buf[1]*b[0],buf[2]*b[0],buf[1]*b[1]]),sz,axes=(1,2),workers=1)
        return d[:,rad:rad+shape[0],rad:rad+shape[1]]
    cand=[]
    for r in [.95,1.,1.05]:
        for d in [-12,-8,-4,0,4,8,12]:
            q=(g@Rxy(d))/(grid*r)+center
            a=at(m,q,0)>.5
            z=at(u,q);t=np.where(a,(z-z[a].mean())/max(1e-8,z[a].std()),0)
            n,b,b2,c=match(a,t)
            score=np.where(n>.85*a.sum(),c/np.sqrt(np.maximum(a.sum()*(b2-b*b/np.maximum(n,1)),1.e-5)),-1.)
            loc=np.flatnonzero(score==nd.maximum_filter(score,19))
            j=loc[np.argpartition(score.ravel()[loc],-8)[-8:]]
            for v in j:
                y,x=np.unravel_index(v,shape)
                cand.append([float(score[y,x]),y*p,x*p,d,r])
    found=[]
    for t in sorted(cand,reverse=True):
        if all(np.hypot(t[1]-a[1],t[2]-a[2])>=700 for a in found):found.append(t)
        if len(found)==12:break
    return found
def fitstep(b,target,valid,im,p,f,st):
    stride=[4,3,2][st]
    m=valid[::stride,::stride]
    mat=b[::stride,::stride][m].copy()
    mat[:,1:3]/=1000;mat[:,3]/=100
    z=normal(target[::stride,::stride][m].astype(float))
    start=f*np.array([1,1000,1000,100])[:,None]
    amp=np.array([112,80,80,40])[:,None] if st==0 else np.array([45,37,37,25])[:,None]
    lo=start-amp;hi=start+amp
    lo[3,:]=np.maximum(-65,lo[3]);hi[3,:]=np.minimum(65,hi[3])
    lo[1:3]=np.maximum(lo[1:3],np.array([[800,-380],[-380,800]]))
    hi[1:3]=np.minimum(hi[1:3],np.array([[1200,380],[380,1200]]))
    # Bilinear interpolation and its exact two spatial derivatives.
    h,w=im.shape
    def value(x):
        q=(mat@x.reshape(4,2))/p
        i,j=q.T
        v=(i>0)&(i<h-1)&(j>0)&(j<w-1)
        y,x=np.clip(i.astype(int),0,h-2),np.clip(j.astype(int),0,w-2)
        ry,rx=i-y,j-x
        a,b0,c,d=im[y,x],im[y,x+1],im[y+1,x],im[y+1,x+1]
        k=a-b0-c+d
        u=np.where(v,a+rx*(b0-a)+ry*(c-a)+rx*ry*k,0)
        g=np.stack([c-a+rx*k,b0-a+ry*k],1)*v[:,None]/p
        s=max(u.std(),.01);un=(u-u.mean())/s
        r=(z*un).mean()
        grad=(mat.T@(((z-r*un)/s)[:,None]*g))/len(z)
        return -r,-grad.ravel()
    res=optimize.minimize(value,start.ravel(),jac=True,method='L-BFGS-B',bounds=list(zip(lo.ravel(),hi.ravel())),options={'maxiter':42,'ftol':1.e-8})
    f=res.x.reshape(4,2)/np.array([1,1000,1000,100])[:,None]
    return f
def search(optical,ct,prepared,p):
    z,m=optical
    good=region(m,'fit');b=plan(z,m)
    y=[band(z,good,grid,*v) for v in stages]
    starts=globalfit(y[0],good,prepared)
    fits=[]
    for c in starts:
        f=np.vstack([c[1:3],c[4]*Rxy(c[3]).T,[0,0]])
        for i in range(3):f=fitstep(b,y[i],good,ct[i],p,f,i)
        q=ctcoords(b[good],f,p)
        support=at(ct[3],q)>.999
        r=corr(y[-1][good],at(ct[2],q))
        if support.mean()<.80:r=-1
        fits.append(dict(start=c,model=f,fit=r,frac=support.mean()))
    fits.sort(key=lambda t:-t['fit']);top=fits[0]
    sec=next(x for x in fits[1:] if np.linalg.norm(x['model'][0]-top['model'][0])>700)
    return dict(model=top['model'],r=top['fit'],gap=top['fit']-sec['fit'],fits=fits)
def prepare(h,m,p):
    stack=[band(h,m,p,*s) for s in stages]+[m]
    return stack,makeFFT((stack[0],m),p)
def synthetic():
    p=9.362
    rng=np.random.default_rng(3701)
    z=np.arange(28)[:,None,None];a=17.5+np.zeros((20,16))
    h,m=relief(np.where(z<a,99,54),p,p,17.5);assert abs(h[10,9])<p
    v=nd.gaussian_filter(rng.normal(size=(850,950)),(2,7))*135
    v+=nd.gaussian_filter(rng.normal(size=v.shape),(11,4))*185
    ct,prep=prepare(v,np.ones_like(v,bool),p)
    q=lattice((242,320));g=((q-[120.5,159.5])*grid)@Rxy(3).T+[375*p,550*p]
    a=at(v,g/p);m=np.ones_like(a,bool)
    fit=search((a,m),ct,prep,p)
    test=region(m,'test');q1=project(plan(a,m),fit['model'])
    r=corr(at(v,q1[test]/p),a[test])
    err=np.median(np.linalg.norm(g[test]-q1[test],axis=1))
    other=a.copy();other[test]=rng.normal(size=test.sum())*130
    assert np.allclose(plan(a,m)[region(m,'fit')],plan(other,m)[region(m,'fit')])
    for s in stages:assert np.array_equal(band(a,region(m,'fit'),grid,*s),band(other,region(m,'fit'),grid,*s))
    out=dict(err=err,r=r,fit=fit['r'],gap=fit['gap'],passed=r>=.70 and err<=20)
    assert out['passed'];return out
def patches(s):
    y=np.where(region(np.ones(s,bool),'test')[:,0])[0]
    def cuts(u):
        n=len(u)*grid
        count=min(range(1,40),key=lambda j:(not 400<=n/j<=560,abs(n/j-480)))
        return [(t.min(),t.max()+1) for t in np.array_split(u,count)]
    return [(i,j,k,l) for i,j in cuts(y) for k,l in cuts(np.arange(s[1]))]
def peak(r):
    a,b=np.unravel_index(r.argmax(),r.shape)
    def sub(v,i):
        if not 0<i<len(v)-1:return 0
        return float(np.clip(.5*(v[i-1]-v[i+1])/min(-1.e-10,v[i+1]+v[i-1]-2*v[i]),-.5,.5))
    return np.array([a+sub(r[:,b],a),b+sub(r[a],b)])-(np.array(r.shape)-1)/2
def local(q,x,u,v,ct,lag,patch):
    d=math.ceil(10*lag/p)+1
    safe=nd.minimum_filter(v,2*d+1,mode='constant',cval=0)
    use=u&(at(safe,q)>.999);out=[]
    for j,(y,t,a,b) in enumerate(patch):
        s=np.s_[y:t,a:b];ok=use[s]
        if ok.mean()<.75:continue
        pos=q[s][ok];z=normal(x[s][ok])
        h=lattice((21,21))-10
        values=at(ct,pos[None,None]+h[:,:,None]*lag/p)
        r=(values*z[None,None]).mean(2)/np.maximum(1.e-8,values.std(2))
        shift=peak(r)*lag
        out.append(dict(id=j,y=y,x=a,h=t-y,w=b-a,n=len(z),r=r[10,10],best=r.max(),dy=shift[0],dx=shift[1],
                        um=np.linalg.norm(shift),boundary=int(np.max(np.abs(shift))>=10*lag-1.e-9)))
    return out
def other(k,shape):
    a,b={'eta':(2,8),'iota_tau':(3,10),'nu':(2,8),'nu2':(2,6)}[k]
    ys=np.flatnonzero(region(np.ones(shape,bool),'test')[:,0])
    return [(u[0],u[-1]+1,v[0],v[-1]+1) for u in np.array_split(ys,a) for v in np.array_split(np.arange(shape[1]),b)]
def landmarks(k,z,m,q,grid,b,v,c):
    mask=region(m,'test');u=band(z,mask,grid,16,75)
    d=math.ceil(basegrid*10/p)+1
    base=np.maximum(0,np.floor(q.min((0,1))).astype(int)-d-4)
    top=np.ceil(q.max((0,1))).astype(int)+d+4
    safe=nd.minimum_filter(v[base[0]:top[0],base[1]:top[1]],2*d+1,mode='constant')
    ok=mask&(at(safe,q-base)>.999);a=[]
    for e in targets[k]:
        # Original 33 x 33 working-pixel footprint in optical coordinates.
        # For b=28 query the same locations on the coarser table.
        g=lattice((33,33))-16
        yx=(g+np.array([e['y'],e['x']])+.5)*14/b-.5
        f=at(ok,yx)>.999
        pts=np.stack([at(q[...,i],yx) for i in [0,1]],axis=-1)
        vals=at(u,yx)
        t=(np.linalg.norm(g,axis=-1)<=2)&f
        r=dict(id=e['order'],sign=e['sign'],cover=f.mean(),r=None,lag=None,ct=None,hit=0)
        if f.mean()>=.70 and t.sum()>=7:
            g=lattice((21,21))-10
            values=at(c,pts[f][None,None]+g[:,:,None]*basegrid/p)
            score=np.mean(normal(vals[f].astype('f'))*values,2)/np.maximum(values.std(2),1e-8)
            lag=np.linalg.norm(peak(score)*basegrid)
            v0=at(c,pts[t]).mean()
            r.update(r=score[10,10],lag=lag,ct=v0,hit=int(v0*e['sign']>0 and score[10,10]>=.35 and lag<=40))
        a.append(r)
    pos,neg=[sum(t['hit'] and t['sign']==d for t in a) for d in [1,-1]]
    assert len(a)==16
    return dict(n=len(a),valid=sum(t['r'] is not None for t in a),pos=pos,neg=neg,hits=pos+neg,passed=int(pos+neg>=8 and min(pos,neg)>=2)),a
