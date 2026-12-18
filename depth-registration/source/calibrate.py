"""Verify the frozen cross-field coefficients from the original 72 µm design."""
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def fit(x,y):
    mu=x.mean(0)
    scale=np.maximum(1.,x.std(0))
    design=np.c_[np.ones(len(x)),(x-mu)/scale]
    weights=np.ones(len(x))
    penalty=np.eye(design.shape[1])*.05*len(x)
    penalty[0,0]=0
    for _ in range(13):
        b=np.linalg.solve(design.T@(design*weights[:,None])+penalty,design.T@(y*weights))
        weights=np.minimum(1.,.7/np.maximum(np.abs(y-design@b),1.e-6))
    slope=b[1:]/scale
    return np.r_[b[0]-mu@slope,slope]

def verify(data):
    with np.load(HERE/'ridge.npz',allow_pickle=False) as old:
        assert set(old['train'])=={'nu','nu2'} and np.all(old['width']==72)
        for i,k in enumerate(old['train']):
            use=data['field']==k
            x=data['risk'][use];error=data['error'][use]
            b=fit(x,np.log1p(abs(error)))
            threshold=np.median(x@b[1:]+b[0])
            np.testing.assert_allclose(b,old['risk'][i],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(threshold,old['threshold'][i],atol=1.e-9,rtol=0.)
            print('Calibration',k,len(x),'axis records. Coefficients and threshold match.')

if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('Assertions required')
    d=dict(np.load(HERE.parent/'fragment/training.npz',allow_pickle=False))
    if len(sys.argv)>1:
        import importlib.util
        spec=importlib.util.spec_from_file_location('replay',HERE/'replay.py')
        core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
        core.source=Path(sys.argv[1])
        cube=core.assemble('coarse')[0];m=core.M
        features=[];errors=[]
        for r in core.records(HERE/'grid.csv'):
            i,j=int(r['cy']),int(r['cx'])
            raw=cube[:,i-34:i+35,j-34:j+35]
            axis=m.axes['xy'.index(r['axis'])]
            feat,risk=m.flank(raw,72,axis)
            centre=raw[:,19:50,19:50].astype('f')
            inside=m.support(centre,72,axis)[1]
            valid=inside & (centre.min(0)>0)
            centre[:,~valid]=0
            h=m.edge(centre,valid)[0][15,15]
            features.append(risk);errors.append((h-m.o)*m.d-feat[-1])
        core.close(features,d['risk']);core.close(errors,d['error'])
        d['risk']=np.array(features);d['error']=np.array(errors)
    verify(d)
