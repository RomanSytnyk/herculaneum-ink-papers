"""Check whether two meshes agree on the sign of the normal.
Usage: python -I 49_p2nb_pair.py <points_npz> <dir:manifest>[,...] <out_json>
"""
import sys, os, json, io, importlib.util
import numpy as np
from scipy.spatial import cKDTree
pts_npz, mspec, out_json = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
import tifffile  # noqa: E402
MAN = C.manifest(mspec.split(','))
def tx(prefix):
    return C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, prefix + c + '.tif'))).astype(np.float64) for c in 'xyz']))
Tw = tx('PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/')
Ta = tx('PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz/')
Z = np.load(pts_npz)
p0 = 4.0 * Z['j_level2'] + 1.5
cw = p0 * np.array([211 / 823, 238 / 928])
gw = ((cw + 0.5) * 0.05).T
okw = Tw.ok_with_normal(gw)
Xw = Tw.pos(gw[:, okw])
Nw = Tw.normal(gw[:, okw])
H, W = Ta.valid.shape
gy, gx = np.meshgrid(np.arange(1, H - 1, 0.25), np.arange(1, W - 1, 0.25), indexing='ij')
g = np.stack([gy.ravel(), gx.ravel()])
g = g[:, Ta.ok_with_normal(g)]
tree = cKDTree(Ta.pos(g))
d, k = tree.query(Xw)
m = d <= 4
Na = Ta.normal(g[:, k[m]])
dot = (Nw[m] * Na).sum(1)
f = float((dot > 0).mean())
verdict = 'same convention' if f >= 0.95 else 'opposite convention' if f <= 0.05 else 'mixed'
out = dict(n_pairs=int(m.sum()), share_dot_positive=f, median_abs_dot=float(np.median(np.abs(dot))), verdict=verdict)
json.dump(out, open(out_json, 'w'), indent=1)
print('RESULT', json.dumps(out))
