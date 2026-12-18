"""Compare mesh normals with the direction towards the scroll centre.
Usage: python -I 48_p2n_normals.py <dir:manifest>[,<dir:manifest>] <umbilicus_json> <cubes_json> <out_json>
"""
import sys, os, json, io, importlib.util
import numpy as np

mspec, umb, cubes_json, out_json = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
import tifffile  # noqa: E402
MAN = C.manifest(mspec.split(','))
SEGS = ['20250831000000-w040_2025083102', '20260108000000-w041_2026010816', '20260115000000-w044_2026011522',
        '20260302000000-w039_2026030210', '20260317000000-w035_2026031718']
A = np.array(json.load(open(cubes_json))['transforms']['PHerc0139']['A'], float)
cp = np.array([[c['x'], c['y'], c['z']] for c in json.load(open(umb))['control_points']], float)
U = cp @ A[:, :3].T + A[:, 3]
U = U[np.argsort(U[:, 2])]
res = {}
for s in SEGS:
    pre = 'PHerc0139/segments/%s/mesh/%s-on-20250728140407-9.362um.tifxyz/' % (s, s.split('-')[0])
    T = C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, pre + c + '.tif'))).astype(np.float64) for c in 'xyz']))
    H, W = T.valid.shape
    gy, gx = np.meshgrid(np.arange(1, H - 1), np.arange(1, W - 1), indexing='ij')
    g = np.stack([gy.ravel(), gx.ravel()]).astype(float)
    ok = T.ok_with_normal(g)
    g = g[:, ok]
    X = T.pos(g)
    N = T.normal(g)
    ux = np.interp(X[:, 2], U[:, 2], U[:, 0])
    uy = np.interp(X[:, 2], U[:, 2], U[:, 1])
    r = np.stack([ux - X[:, 0], uy - X[:, 1], np.zeros(len(X))], 1)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    cos = (N * r).sum(1)
    m = np.abs(cos) >= 0.5
    f = float((cos[m] > 0).mean()) if m.any() else None
    half = g[1] < np.median(g[1])
    res[s] = dict(n_vertices=int(len(X)), share_abs_cos_ge05=float(m.mean()), f_toward_center=f,
                  f_half1=float((cos[m & half] > 0).mean()) if (m & half).any() else None,
                  f_half2=float((cos[m & ~half] > 0).mean()) if (m & ~half).any() else None, median_abs_cos=float(np.median(np.abs(cos))))
    print(s, json.dumps(res[s]), flush=True)
fs = [v['f_toward_center'] for v in res.values()]
if all(f >= 0.95 for f in fs) or all(f <= 0.05 for f in fs):
    verdict = 'single convention: normal ' + ('toward' if fs[0] >= 0.95 else 'away from') + ' the center'
elif all(f >= 0.95 or f <= 0.05 for f in fs):
    verdict = 'stable within segment, sign differs between segments'
else:
    verdict = 'unstable'
json.dump(dict(verdict=verdict, segments=res), open(out_json, 'w'), indent=1)
print('RESULT', verdict, [round(f, 3) for f in fs])
