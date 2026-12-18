"""PHerc1447 matched omissions and sensitivity intervals. Called by run.py."""
from pathlib import Path
from itertools import combinations
import csv, json, sys
import numpy as np
if not __debug__:
    raise SystemExit('Checks require Python without -O.')
root=Path(__file__).resolve().parent
out=Path(sys.argv[1])
db=json.loads((root/'data/blocks.json').read_text(encoding='utf-8'))
r,c,hold=map(lambda k:np.asarray(db[k]),['row','col','shared'])
with np.load(root/'data/1447_groups.npz',allow_pickle=False) as g:
    s=g['segment']
    for f in (2,4):
        _,ix=np.unique(np.column_stack([s,r//f,c//f]),axis=0,return_inverse=True)
        assert np.array_equal(ix.ravel(),g[str(f)])
with np.load(root/'data/1447.npz',allow_pickle=False) as z:
    p,n=z['all_pos'],z['all_neg']
    A=z['all_surface'].astype(np.int64)-z['all_tangent']
index=np.arange(len(p))
adj=(s[:,None]==s)&((abs(r[:,None]-r)+abs(c[:,None]-c))==1)
names=['w058','w060']
def write(name,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def delta(mask):
    return float(A[np.ix_(mask,mask)].sum()/(2*p[mask].sum()*n[mask].sum()))
def comp(indices):
    pending=set(indices)
    parts=[]
    while pending:
        jj=pending.pop()
        now={jj}
        stack=[jj]
        while stack:
            j=stack.pop()
            for k in list(pending.intersection(neighbors[j])):
                stack.append(k)
                now.add(k)
                pending.remove(k)
        parts.append(tuple(sorted(now)))
    return sorted(parts,key=lambda x:(len(x),x))
def signature(ids):
    ids=list(ids)
    return (tuple(len(part) for part in comp(ids)),int(adj[np.ix_(ids,ids)].sum()//2),int(p[ids].sum()),int(n[ids].sum()))
neighbors=[set(np.where(x)[0]) for x in adj]
target=[index[hold&(s==i)] for i in [0,1]]
sig=[signature(h) for h in target]
assert sig==[((1,2,2),2,22,26),((13,),16,98,77)]
assert A.shape==(105,105) and hold.dtype==np.bool_
assert np.all(abs(A)<=2*p[:,None]*n[None,:])
assert p.sum()==429 and n.sum()==432
assert abs(delta(~hold)-.0275425188)<1.e-10 and abs(delta(index)-.0498737374)<1.e-10

# w058 has two disconnected edges and one isolated block.
# Selecting two of the grid's edges and checking for unintended edges
# enumerates its allowable five-block patterns exactly once.
def small():
    ids=index[s==0]
    edges=[(a,b) for a,b in combinations(list(ids),2) if adj[a,b]]
    result=set()
    for (a,b),(j,k) in combinations(edges,2):
        pick={a,b,j,k}
        if len(pick)!=4 or any(adj[x,y] for x in (a,b) for y in (j,k)):continue
        poss=set(ids)-set.union(pick, *(neighbors[v] for v in pick))
        tp,tn=sum(p[v] for v in pick),sum(n[v] for v in pick)
        for t in poss:
            if abs(tp+p[t]-22)<=1 and abs(tn+n[t]-26)<=1:
                result.add(tuple(sorted(pick|{t})))
    return sorted(result)
# Independent count and adjacency check for w058 by enumerating all 56 choose 5.
def small_check():
    a,b=p.tolist(),n.tolist()
    result=set()
    for i,j,k,m,h in combinations(list(map(int,index[s==0])),5):
        if abs(a[i]+a[j]+a[k]+a[m]+a[h]-22)>1:continue
        if abs(b[i]+b[j]+b[k]+b[m]+b[h]-26)>1:continue
        item=(i,j,k,m,h)
        if tuple(len(x) for x in comp(item))==sig[0][0]:result.add(item)
    return sorted(result)

# w060 has one connected component. A candidate therefore lies entirely
# in one component of the occupied grid. Split that component in two and
# enumerate all subsets of each half. Apply count filters before connectivity.
def half(ix):
    subsets=((np.arange(1<<len(ix))[:,None]>>np.arange(len(ix)))&1).astype(np.int16)
    sizes=subsets.sum(axis=1)
    w=sizes<=13
    bits=subsets[w]
    e=np.sum((bits@adj[np.ix_(ix,ix)])*bits,axis=1)//2
    return bits, sizes[w], bits@p[ix], bits@n[ix], e
def large(column_first=False):
    result=set()
    for part in comp(index[s==1]):
        if len(part)<13:continue
        ids=np.array(sorted(part,key=lambda j:(c[j],r[j]) if column_first else (r[j],c[j])))
        a,b=np.array_split(ids,2)
        assert max(len(a),len(b))<=17
        u,us,up,un,ue=half(a)
        v,vs,vp,vn,ve=half(b)
        cross=u@adj[np.ix_(a,b)]
        for size in range(14):
            left=np.where(us==size)[0]
            right=np.where(vs==13-size)[0]
            if not len(right):continue
            rpmax,rnmax=vp[right].max(),vn[right].max()
            valid=(up[left]+rpmax>=94)&(un[left]+rnmax>=74)
            for x in left[valid]:
                y=right[abs(vp[right]+up[x]-98)<=4]
                y=y[abs(vn[y]+un[x]-77)<=3]
                if not len(y):continue
                e=ue[x]+ve[y]+v[y]@cross[x]
                for h in y[abs(e-16)<=1]:
                    item=tuple(sorted([*a[u[x]>0],*b[v[h]>0]]))
                    if len(comp(item))==1:result.add(item)
    return sorted(result)

def counts(sets,z):
    listing=[]
    for part in sets:
        shape,edges,k,b=signature(part)
        assert shape==sig[z][0] and abs(edges-sig[z][1])<=1
        assert abs(k-sig[z][2])<=max(1,sig[z][2]//20)
        assert abs(b-sig[z][3])<=max(1,sig[z][3]//20)
        listing.append(dict(segment=names[z],blocks=' '.join(map(str,part)),n_ink=k,n_background=b,
                       edges=edges,in_target=int(hold[list(part)].sum()),
                       exact=int((shape,edges,k,b)==sig[z]),same_edges=int(edges==sig[z][1])))
    return listing

def contributions():
    rows=[];weights=[]
    for name,keep in [('all',np.ones(105,bool)),('retained',~hold)]:
        total=p[keep].sum()*n[keep].sum()
        wsum=0;wsum0=0
        for i,j in np.ndindex(2,2):
            x=keep&(s==i);y=keep&(s==j)
            diff=A[np.ix_(x,y)].sum()*.5
            m=p[x].sum()*n[y].sum()
            if name=='all':weights.append(float(m/total))
            a0=weights[i*2+j]*diff/m
            wsum+=diff/total
            wsum0+=a0
            rows.append(dict(sample=name,ink=names[i],background=names[j],n_ink=p[x].sum(),n_bg=n[y].sum(),
                    pairs=m,weight=m/total,conditional_delta=diff/m,contribution=diff/total,original_weight_contribution=a0))
        assert np.isclose(delta(keep),wsum)
        print(name,'actual',round(wsum,8),'fixed weights',round(wsum0,8))
    write('segments',rows)
    rows=[]
    for pos,a in [('kept',~hold),('removed',hold)]:
        for neg,b in [('kept',~hold),('removed',hold)]:
            k=p[a].sum()*n[b].sum()
            d=A[np.ix_(a,b)].sum()/2
            rows.append(dict(ink=pos,background=neg,pairs=k,conditional_delta=d/k,contribution=d/(429*432)))
    assert np.isclose(sum(row['contribution'] for row in rows),delta(index))
    write('deleted_pairs',rows)

def conditional_intervals():
    # Exploratory check added after inspecting the estimates, with the omitted group of 18 fixed.
    rows=[]
    for label,ok in [('all',np.ones(len(index),bool)),('retained',~hold)]:
        for factor in (1,2,4):
            groups=np.stack([s[ok],r[ok]//factor,c[ok]//factor],axis=1)
            keys,idx=np.unique(groups,axis=0,return_inverse=True)
            count=len(keys)
            seed=20261244
            rng=np.random.default_rng(seed)
            g=rng.integers(count,size=(2000,count))
            multiplicity=np.zeros(g.shape,dtype=int)
            np.add.at(multiplicity,(np.arange(len(g))[:,None],g),1)
            w=multiplicity[:,idx.ravel()]
            den=(w@p[ok])*(w@n[ok])*2
            assert np.all(den>0)
            num=np.sum((w@A[np.ix_(ok,ok)])*w,axis=1)
            d=num/den
            lo,hi=np.quantile(d,[.025,.975],method='linear')
            rows.append(dict(sample=label,factor=factor,groups=count,seed=seed,draws=2000,
                             estimate=delta(ok),lower=lo,upper=hi))
    write('conditional_intervals',rows)

def run():
    assert sum(int(x['centre']) for x in db['centre_counts'])==62
    assert sum(int(x['matched_after']) for x in db['centre_counts'])==54
    x,y=small(),large()
    assert x==small_check()
    assert y==large(column_first=True)
    records=[counts(x,0),counts(y,1)]
    # The complete enumeration stays in memory.
    summaries=[];details=[];feas=[]
    for level in ('exact','same_edges','within_one_edge'):
        keep=[]
        for i in [0,1]:
            sel=[item for item in records[i] if item.get(level,1)]
            ids=np.array([[int(t) for t in row['blocks'].split()] for row in sel])
            assert len(ids)>0 and (ids==target[i]).all(1).sum()==1
            keep.append(ids)
            feas.append(dict(level=level,segment=names[i],n_choices=len(ids),
                             least_shared=hold[ids].sum(1).min(),disjoint=(hold[ids].sum(1)==0).sum()))
        x,y=keep
        true=int(np.where((x==target[0]).all(1))[0][0]*len(y)+np.where((y==target[1]).all(1))[0][0])
        nt=len(x)*len(y)-1
        if nt>100000:
            draw=np.sort(np.random.default_rng(18122026).choice(nt,size=100000,replace=False))
        else:draw=np.arange(nt)
        draw=draw+(draw>=true)
        sample=[];overlap=[]
        for offset in range(0,len(draw),2000):
            ids=draw[offset:offset+2000]
            z=np.column_stack([x[ids//len(y)],y[ids%len(y)]])
            k=np.ones((len(z),len(index)),dtype=np.int32)
            k[np.arange(len(k))[:,None],z]=0
            assert np.all(k.sum(1)==87)
            tp,tn=k@p,k@n
            d=((k@A)*k).sum(1)*.5/(tp*tn)
            shared=hold[z].sum(1)
            assert np.all(shared<18)
            assert np.isclose(d[0],delta(k[0].astype(bool)))
            sample.extend(d)
            overlap.extend(shared)
        overlap=np.array(overlap);sample=np.array(sample)
        for m in sorted(set(overlap)):
            sub=sample[overlap==m]
            details.append(dict(level=level,shared=m,n=len(sub),low=sub.min(),median=np.median(sub),high=sub.max(),below_003=sum(sub<.03)))
        summaries.append(dict(level=level,n_alternatives=nt,n_scored=len(sample),low=sample.min() if nt else 'NA',
                        median=np.median(sample) if nt else 'NA',high=sample.max() if nt else 'NA',
                        below_003=sum(sample<.03),min_overlap=overlap.min() if nt else 'NA',max_overlap=overlap.max() if nt else 'NA'))
    if details:write('by_overlap',details)
    write('omissions',summaries);write('support',feas)
    contributions()
    conditional_intervals()
    print('PASS  Block comparison verified on both segments.')
if __name__=='__main__':run()
