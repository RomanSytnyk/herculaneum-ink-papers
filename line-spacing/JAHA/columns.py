"""Exploratory examples from three columns of PHerc. 1667. Read the accompanying notes."""
from pathlib import Path
import math,sys,hashlib,argparse
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from gaps import replicate as g
from checks import other
# The transcription and maps were visible when these three columns were chosen.
# For each, mask between published lines 5 and 9. Use the same height and width.
# The two vertical coordinates are visual estimates in a preview at about 6 px/mm.
# Indices are from the top of the full map, including the dark margin.
# Col., winding, left edge in mm, upper y in preview, lower y in preview
settings=[(16,23,152,155,321),(17,18,4,203,365),(18,18,70,163,326)]
step=2.399*8/1000
px=lambda mm:round(mm/step)
def load(w,path):
    r,=[r for r in g.read('data/maps.csv') if r['key'].startswith('PHerc1667/') and ('-w%03d_'%w) in r['key'] and '2.399um' in r['key']]
    f=path/r['key'].replace('/','__')
    if hashlib.sha256(f.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(f)
    return Image.open(f).convert('L'), r['key'].split('/')[2]

def run(path,folder=None):
    rows=[]
    for col,w,x,u,l in settings:
        im,segment=load(w,path)
        # Reconstruct the preview scale using its actual rounded height.
        height=round(im.height*step*6)
        top=px(5)
        left=px(x)
        crop=np.array(im.crop((left,top,px(x+45),px(80))))
        y0,y1=[round(y*im.height/height)-top for y in (u,l)]
        n,o=other('PHerc1667',segment)
        for du in (0,-0.5,0.5):
            for dl in (0,-0.5,0.5):
                a,b=y0+px(du),y1+px(dl)
                masked=crop.copy()
                masked[a+1:b]=0
                s,k=g.from_pixels(masked,a,b,1/step)
                masked[a+1:b]=255
                assert (s,k)==g.from_pixels(masked,a,b,1/step)
                distance=(b-a)*step
                rows.append(dict(column=col,winding=w,left_px=left,top_px=top,width_px=crop.shape[1],height_px=crop.shape[0],
                    upper_offset_mm=du,lower_offset_mm=dl,upper_y_px=a+top,lower_y_px=b+top,
                    distance_mm=distance,usable_crops=k,pitch_mm=s,predicted=g.predict(distance,s),other_mm=o,other_count=g.predict(distance,o),
                    fixed_count=g.predict(distance,5.60),published_count=3))
                if du==dl==0 and folder:
                    # Only the surviving pieces are needed. Save their two spectra for an offline check.
                    for name,v in [('top',crop[:a+1]),('bottom',crop[b:])]:
                        np.save(folder/('%s_%s.npy'%(col,name)),g.spectrum(v,1/step),allow_pickle=False)
    return rows

def verify():
    for r in g.read('columns/examples.csv'):
        if float(r['upper_offset_mm']) or float(r['lower_offset_mm']):continue
        c=r['column']
        q=np.mean([np.load(root/'columns'/(c+'_'+k+'.npy'),allow_pickle=False) for k in ['top','bottom']],axis=0)
        s=g.sp.peak(q[np.unravel_index(q.argmax(),q.shape)[0]])
        assert abs(s-float(r['pitch_mm']))<1e-7
        assert str(g.predict(float(r['distance_mm']),s))==r['predicted']
        print('Verified column',c)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps',type=Path,help='Local folder of original maps, as for extract.py build')
    parser.add_argument('--out',type=Path,help='New directory for tables and spectra, used with --maps')
    args=parser.parse_args()
    if args.maps:
        if args.out:args.out.mkdir(exist_ok=False,parents=True)
        rows=run(args.maps,args.out)
        if args.out:g.save(args.out/'examples.csv',rows)
        else:
            ref=g.read('columns/examples.csv')
            assert len(ref)==len(rows)
            for x,y in zip(ref,rows):
                assert all(g.match(x[k],str(v) if v is not None else '') for k,v in y.items())
            print('Verified',len(rows),'placements')
    else:verify()
