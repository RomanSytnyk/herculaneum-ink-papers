"""Exploratory precision check. Reuse the original seed and extend its shift sequence to 10,000."""
from pathlib import Path
import sys,csv
import numpy as np
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
import spacing as sp
def read(p):
 with (root/p).open() as f:return list(csv.DictReader(f))

def null_max(p,c,seed):
 m,h=p.shape
 win=np.hanning(h)
 phase=np.exp(2j*np.pi*sp.FREQ[sp.BAND]*(sp.SLOPES[:,None,None]*c[None,:,None]))
 original=sp.best(p,c)[0]
 shifts=np.random.default_rng(seed).integers(h,size=(10000,m))
 series=p*(win>1e-3)
 maxima=[]
 for block in np.split(shifts,500):
  ix=(np.arange(h)-block[:,:,None])%h
  data=series[np.arange(m)[:,None],ix]
  x=np.fft.rfft(data*win,sp.NF,axis=-1)[:,:,sp.BAND]
  score=abs(np.einsum('bmf,smf->bsf',x,phase))**2
  score-=(abs(x)**2).sum(axis=1)[:,None,:]
  maxima.extend(score.max(axis=(1,2))/(m*(m-1)))
 return original,float(np.quantile(maxima[:200],.99)),float(np.quantile(maxima,.99)),int(np.sum(np.array(maxima)>=original))

with np.load(root/'data/areas.npz') as z:
 for i,(r,t) in enumerate(zip(read('data/areas.csv'),read('expected/areas.csv'))):
  if r['set']!='test2' or t['halves']!='1' or t['turn']!='1':continue
  top,old,new,n=null_max(z['p'+str(i)].astype(float),z['c'+str(i)],int(r['seed']))
  assert (top>old)==bool(int(t['answer']))
  print(r['sheet'],int(top>old),int(top>new),n,top,old,new,flush=True)
