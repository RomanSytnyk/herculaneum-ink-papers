"""Find the closest native mesh coordinates to the corrected PHerc0841 positions.
Usage: python -I 58_p1v2_canvas_fix.py <points.npz> <plan.json> <a3.json> <mesh_dir:manifest> <meta_dir> <out.npz> <out.json>
"""
import sys, os, io, glob, json, importlib.util
import numpy as np, tifffile
from scipy.ndimage import map_coordinates
pts_npz, plan_json, a3_json, mesh_spec, meta_dir, out_npz, out_json = sys.argv[1:8]
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('c', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
MESH = 'PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/'
Z = np.load(pts_npz)
cls = Z['cls'].astype(bool)
blk = Z['block']
N = len(cls)
p0 = 4.0 * Z['j_level2'] + 1.5
c = p0 * np.array([211 / 823, 238 / 928])
MAN = C.manifest([mesh_spec])
T = C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, MESH + k + '.tif'))).astype(np.float64) for k in 'xyz']))
plan = json.load(open(plan_json))
A = np.array(plan['A'])
corr = np.array(json.load(open(a3_json))['corr_xyz'])
nat = Z['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr
cp = np.zeros((N, 2))
dist = np.zeros(N)
o = np.arange(-40, 40.01, 1.0)
OY, OX = np.meshgrid(o, o, indexing='ij')
OY = OY.ravel()
OX = OX.ravel()
f = np.arange(-1, 1.01, 0.25)
FY0, FX0 = np.meshgrid(f, f, indexing='ij')
FY0 = FY0.ravel()
FX0 = FX0.ravel()
for i in range(N):
    gg = ((c[i][:, None] + np.stack([OY, OX])) + 0.5) * 0.05
    v = T.ok(gg)
    dd = np.linalg.norm(T.pos(gg[:, v]) - nat[i], axis=1)
    k = np.argmin(dd)
    oy, ox = OY[v][k], OX[v][k]
    gg = ((c[i][:, None] + np.stack([FY0 + oy, FX0 + ox])) + 0.5) * 0.05
    v = T.ok(gg)
    dd = np.linalg.norm(T.pos(gg[:, v]) - nat[i], axis=1)
    k = np.argmin(dd)
    cp[i] = c[i] + (FY0[v][k] + oy, FX0[v][k] + ox)
    dist[i] = dd[k]
SEED, BOOT = 20261218, 2000
ub = np.unique(blk)
idx = [np.nonzero(blk == b)[0] for b in ub]
res = dict(dist_median=float(np.median(dist)), dist_max=float(dist.max()), offset_median_yx=np.median(cp - c, 0).tolist())
for name in ('reader-v3', 'reader-v4'):
    img = tifffile.imread(glob.glob(os.path.join(meta_dir, f'*-{name}-tile384-stride192.tif'))[0]).astype(np.float32)
    v = map_coordinates(img, cp.T, order=1, mode='nearest')
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([idx[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    res[name] = dict(auc_at_cprime=C.auc(v[cls], v[~cls]), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
np.savez(out_npz, c=c, cprime=cp, dist=dist)
json.dump(res, open(out_json, 'w'), indent=1)
print(json.dumps(res))
