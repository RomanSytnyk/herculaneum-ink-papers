"""Generate Figs. 5 and 6 from the checked coordinates, without the source CT volumes.
Use --font and --bold to specify two TrueType fonts, e.g. Arial and Arial Bold.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reassess import SAVED, ROOT, boxes, step, g, ch, region

# All plot coordinates in a 1900-pixel-wide, 300 dpi page figure.
ink='#152431'
blue='#005b8c'
red='#a33b13'
gray='#536472'
grid='#ccd3d9'
paper='white'

def begin(h):
    global fig,draw
    fig=Image.new('RGB',(1900,h),paper)
    draw=ImageDraw.Draw(fig)

def label(x,y,t,size=44,c=ink,bold=False,anchor='lm'):
    draw.text((int(x),int(y)),str(t),fill=c,font=ImageFont.truetype(str(fonts[int(bold)]),size),anchor=anchor)
def path(pts,c=ink,w=4):
    draw.line([(round(x),round(y)) for x,y in pts],fill=c,width=w)
def dash(p1,p2,c,w=4):
    a,b=np.array(p1),np.array(p2)
    for t in np.arange(0,1,.047):
        path([a+(b-a)*t,a+(b-a)*min(t+.027,1)],c,w)
def dot(x,y,c,r=9):
    draw.ellipse([x-r,y-r,x+r,y+r],fill=c,outline='white',width=2)

def audit():
    begin(1260)
    slots=g.read(SAVED/'locations.csv')
    for k,i in enumerate((1,23)):
        X=113+k*954
        Y=100
        label(X-15,44,('A.  Area 1, w089','B.  Area 23, w074')[k],51,ink,True)
        a=ch.picture(2,i)
        h,w=a.shape
        fig.paste(Image.fromarray(a).resize((720,960),Image.Resampling.BICUBIC),(X,Y))
        draw.rectangle([X,Y,X+720,Y+960],outline=gray,width=2)
        dash((X+360,Y),(X+360,Y+960),gray,3)
        for v in slots:
            if int(v['area'])!=i:continue
            y=Y+960*(.5+int(v['y_px']))/h
            if v['side']=='L':
                label(X-46,y,v['number'],38,blue,True,'rm')
                path([(X-35,y),(X+54,y)],blue,7)
            else:
                label(X+766,y,v['number'],38,red,True)
                path([(X+666,y),(X+755,y)],red,7)
                if i==23 and int(v['number'])==8:
                    # An optional left-hand assignment, not a further observation.
                    draw.ellipse([X-63,y-15,X-33,y+15],fill='white',outline=blue,width=6)
                    for dx in (-30,2,34):
                        path([(X+dx,y),(X+dx+18,y)],blue,5)
        path([(X,Y+60*16+42),(X+160,Y+60*16+42)],ink,8)
        label(X+180,Y+60*16+42,'10 mm',40)
        msg=('Left  8 marks     Right  7 marks','Left  9 marks     Right  3 marks')[k]
        label(X+360,1195,msg,45,ink,False,'mm')
    return fig

def column():
    begin(1190)
    im=np.asarray(Image.open(SAVED/'w036.png'))
    # Plot the measured grey-level matrix as dark ink, with missing support in grey.
    def show(a,xy,wh):
        picture=np.array(Image.fromarray(a).resize(wh,Image.Resampling.BOX),float)
        values=np.where(picture<=8,167,np.clip(255-(picture-32)*1.13,0,255)).astype('uint8')
        fig.paste(Image.fromarray(values),xy)
        draw.rectangle([xy, (xy[0]+wh[0],xy[1]+wh[1])],outline=gray,width=2)
    T=next(r for r in g.read(SAVED/'inclination.csv') if r['threshold']=='128' and r['model']=='observed')
    K={r['feature']:(float(r['x_mm']),float(r['y_mm']))for r in g.read(SAVED/'centroids.csv') if r['threshold']=='128'}
    m=float(T['slope'])
    label(72,40,'A.  Possible traces on w036',47,ink,True)
    X,Y,S=100,102,15
    show(im,(X,Y),(44*S,66*S))
    for j in range(0,61,10):
        y=Y+S*j
        label(X-24,y,j,36,gray,False,'rm')
        path([(X-17,y),(X,y)],ink,3)
    label(77,1140,'mm',36,gray,False,'rm')
    for j in (0,10,20,30,40):
        label(X+S*j,1140,j,36,gray,False,'mm')
        path([(X+S*j,Y+66*S),(X+S*j,Y+66*S+16)],ink,3)
    label(X+S*44,1140,'mm',36,gray,False,'mm')
    for name,color,txt in [('upper',blue,'U'),('lower',red,'L')]:
        x,y=K[name]
        a,b,c,d=boxes[name]
        dash((X,Y+S*(y-m*x)),(X+44*S,Y+S*(y+m*(44-x))),color,5)
        draw.rectangle([X+a*S,Y+c*S,X+b*S,Y+d*S],outline=color,width=5)
        dot(X+S*x,Y+S*y,color,10)
        label(X+(a-1.6 if name=='upper' else b+1.3)*S,Y+(c-1.6)*S,txt,45,ink,True,'rm' if name=='upper' else 'lm')
    u,l=map(float,(T['upper_y10_mm'],T['lower_y10_mm']))
    path([(X+150,Y+S*u),(X+150,Y+S*l)],ink,5)
    for t in (u,l): path([(X+132,Y+S*t),(X+168,Y+S*t)],ink,5)
    label(X+177,Y+S*(l+u)/2,'%.2f mm'%(l-u),43,ink,True)
    label(855,40,'B.  Surviving lines below the gap',47,ink,True)
    xx,yy=1090,104
    W,H=567,540
    show(region(im,(0,21,45,65)),(xx,yy),(W,H))
    # Both axes of the inset have 27 output pixels per millimetre.
    for n in ('6','7','8'):
        x,y=K[n]
        line=lambda X:yy+(y-45+m*(X-x))*H/20
        label(xx-35,line(0),n,44,ink,True,'rm')
        dash((xx,line(0)),(xx+W,line(21)),blue,4)
        for j in (0,5,10,15):
            a,b=K[n+'_'+str(j)]
            dot(xx+W*a/21,yy+H*(b-45)/20,red,10)
    path([(xx,yy+H+38),(xx+W*5/21,yy+H+38)],ink,8)
    label(xx+W*5/21+20,yy+H+38,'5 mm',38)
    label(855,768,'C.  Effect of line inclination',45,ink,True)
    label(872,850,'Inclination',40,gray)
    label(1440,850,'Distance',40,gray,False,'rm')
    label(1812,850,'Missing lines',40,gray,False,'rm')
    path([(866,885),(1845,885)],gray,3)
    rows={r['model']:r for r in g.read(SAVED/'inclination.csv') if r['threshold']=='128'}
    for idx,model in enumerate(['horizontal','observed']):
        v=rows[model]; y=946+idx*92
        label(873,y,('0°','−3.49°')[idx],46,ink)
        label(1440,y,'%.2f mm'%float(v['distance_mm']),46,ink,False,'rm')
        label(1812,y,v['roll_count'],46,ink,True,'rm')
    path([(866,1094),(1845,1094)],gray,3)
    label(870,1141,'Reference spacing of 6.71 mm',40,ink)
    return fig

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',required=True)
    parser.add_argument('--bold',required=True)
    parser.add_argument('--out',type=Path,required=True,help='New image folder.')
    args=parser.parse_args()
    fonts=(args.font,args.bold)
    args.out.mkdir(parents=True,exist_ok=False)
    for k,fn in [(5,audit),(6,column)]:
        pic=fn()
        pic.save(args.out/f'Fig_{k}.tif',dpi=(300,300),compression='tiff_lzw')
        pic.resize((950,pic.height//2),Image.Resampling.LANCZOS).save(args.out/f'Fig_{k}.png')
