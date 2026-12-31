"""Reconstruct the auxiliary visual audit stimuli from the supplied data. Read-only input directory."""
import csv, io, random,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(sys.argv[1])
maps=Path(sys.argv[2])
out=Path(sys.argv[3])
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root))
import extract
def read(n):
 return list(csv.DictReader((root/'data'/n).open()))
scales={(int(r['test']),int(r['sheet'])):float(r['px_per_mm']) for r in read('counts.csv') if r['counter']=='A'}
img={}
for j in range(1,35):
 img[1,j]=(root/'audit/stimuli'/f't1_{j:02d}.jpg').read_bytes()
for r in read('areas.csv'):
 if r['set']!='test2':continue
 k=2,int(r['sheet'])
 a,m=extract.load(maps,r['key'])
 if int(r['turned']):a,m=a.T,m.T
 y,x,h=int(r['y']),int(r['x']),int(r['height'])
 a,m=a[y:y+h,x:x+225],m[y:y+h,x:x+225]
 assert a.shape==(h,225)
 lo,hi=np.percentile(a[m],[1,99.5])
 v=np.where(m,255*(hi-a)/(hi-lo),255)
 size=tuple(round(n*.2*scales[k]) for n in (225,h))
 f=io.BytesIO()
 Image.fromarray(np.clip(v,0,255).astype('uint8')).resize(size,Image.Resampling.BICUBIC).save(f,format='PNG')
 img[k]=f.getvalue()
assert len(img)==68
with (out/'key.csv').open('w',newline='') as h:
 w=csv.writer(h); w.writerow(['reader','id','test','sheet','width','height','scale','sha256'])
 for i,label in enumerate(['K','M','R']):
  (out/label).mkdir(exist_ok=True)
  order=sorted(img)
  random.Random(26122026+i).shuffle(order)
  for n,k in enumerate(order,1):
   v=img[k]; im=Image.open(io.BytesIO(v))
   name=f'{n:02d}.'+('jpg' if k[0]==1 else 'png')
   (out/label/name).write_bytes(v)
   w.writerow([label,n,*k,*im.size,scales[k] if k[0]==1 else im.height/(.2*int(next(t['height'] for t in read('areas.csv') if t['set']=='test2' and t['sheet']==str(k[1])))),hashlib.sha256(v).hexdigest()])
