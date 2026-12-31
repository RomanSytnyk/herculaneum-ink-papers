"""Recalculate the two visual comparisons and auxiliary baseline from the saved data."""
import csv, sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
import spacing as sp

def read(f):
 with f.open(newline='') as h: return list(csv.DictReader(h))
def store(f,rows):
 with f.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader()
  w.writerows(rows)

def new_marks():
 result={}
 for label in ('K','M','R'):
  ids={int(r['id']):r for r in read(here/(label+'.csv'))}
  assert sorted(ids)==list(range(1,69))
  for k in read(here/'key.csv'):
   if k['reader']!=label:continue
   r=ids[int(k['id'])]
   raw=list(map(int,r['marks_px'].split()))
   assert all(0<=v<int(k['height']) for v in raw), (label,k['id'],raw,k['height'])
   val=sp.fit_grid(np.array(raw)/float(k['scale']))
   result.setdefault((k['test'],k['sheet']),{})[label]=val
 return result
def baseline():
 # Single vertical projection made from the same prefiltered, unit-norm strips, no angle search.
 out={}
 with np.load(root/'data/areas.npz') as z:
  for i,r in enumerate(read(root/'data/areas.csv')):
   if r['set']!='test2':continue
   p=z['p'+str(i)].astype(float).mean(0)
   power=abs(np.fft.rfft(p*np.hanning(p.size),sp.NF)[sp.BAND])**2
   estimate=sp.peak(power)
   out[r['sheet']]=estimate if np.isfinite(estimate) else None
 return out
def safe(v):
 return '' if v is None else v
def diff(a,b):
 return 100*abs(a/b-1) if a and b else None
def check():
 raw=new_marks()
 single=baseline()
 result=[]
 for r in read(root/'expected/blind_tests.csv'):
  t,s=r['test'],r['sheet']
  a=raw[t,s]
  vv=[v for v in a.values() if v is not None]
  new=float(np.median(vv)) if len(vv)>=2 else None
  old=float(r['eye']) if r['eye'] else None
  pr=float(r['program']) if r['answer']=='1' else None
  base=single[s] if t=='2' else None
  result.append(dict(test=t,sheet=s,turned=r['turned'],program_mm=safe(pr),original_mm=safe(old),
   K=safe(a['K']),M=safe(a['M']),R=safe(a['R']),second_panel_mm=safe(new),single_profile_mm=safe(base),
   error_original_pct=safe(diff(pr,old)),error_second_panel_pct=safe(diff(pr,new)),
   gap_between_panels_pct=safe(diff(new,old)),error_single_original_pct=safe(diff(base,old))))
 for t,turn in [('1','0'),('2','0'),('2','1')]:
  k=[r for r in result if r['test']==t and r['turned']==turn]
  print(t,turn,len(k))
  for key in ['program_mm','original_mm','second_panel_mm','K','M','R']:
   print(key,sum(bool(r[key]) for r in k),end='  ')
  print()
  for key in ['error_original_pct','error_second_panel_pct','gap_between_panels_pct','error_single_original_pct']:
   d=[r[key] for r in k if r[key]!='' and (key!='error_single_original_pct' or r['program_mm']!='')]
   if d: print(key,'n, <=3%, <=5%, median, max',len(d),sum(v<=3 for v in d),sum(v<=5 for v in d),np.median(d),max(d))
  print('gained',[r['sheet'] for r in k if r['second_panel_mm'] and not r['original_mm']])
  print('lost',[r['sheet'] for r in k if not r['second_panel_mm'] and r['original_mm']])
  print('program case IDs with second estimates',[r['sheet'] for r in k if r['second_panel_mm'] and r['program_mm']])
  if t=='2':print('missing baseline estimates on program + original subset',[r['sheet'] for r in k if r['original_mm'] and r['program_mm'] and not r['single_profile_mm']])
 return result
if __name__=='__main__':
 result=check()
 if len(sys.argv)>1:store(Path(sys.argv[1]),result)
