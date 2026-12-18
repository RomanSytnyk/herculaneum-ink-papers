"""Evaluate stos at the 3,000 PHerc0841 points on the native grid.
Usage: python -I 37_p9_eval_native.py <script15> <plan.json> <points.npz> <a3.json> <pkg_dir> <ct_spec> <out.npz> name=weights.pt [...] [--device cpu]
"""
import sys, os, json, time, importlib.util
import numpy as np
from scipy.ndimage import map_coordinates

argv0 = list(sys.argv)
sys.argv = ['15', 'lib']
sp = importlib.util.spec_from_file_location('s15', argv0[1])
S15 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(S15)
sys.argv = argv0
DEVICE = argv0[argv0.index('--device') + 1] if '--device' in argv0 else 'cpu'
args = [a for i, a in enumerate(argv0) if not a.startswith('--') and (i == 0 or argv0[i - 1] != '--device')]
plan_json, pts_npz, a3_json, pkg, ct_spec, out = args[2:8]
models = [a.split('=', 1) for a in args[8:]]
TS = S15.TS
TSN = TS * (2.403 / 9.366)
torch, M, I, IMV = S15.setup(pkg)
dev = torch.device(DEVICE)
plan, A, corr, P, rd = S15.common(plan_json, pts_npz, a3_json, ct_spec)
nat = (P['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr)[:, ::-1]
nn = P['normal_zyx'][:, ::-1] @ A[:, :3].T
nn = (nn / np.linalg.norm(nn, axis=1, keepdims=True))[:, ::-1]
nets = {name: S15.load(torch, M, w, dev)[0] for name, w in models}
N = len(nat)
part = out + '.partial.npz'
R = {}
if os.path.exists(part):
    z = np.load(part, allow_pickle=False)
    R = {k: z[k] for k in z.files}
    start = int(R['done'])
else:
    for name in nets:
        R[f'point_{name}'] = np.full(N, np.nan)
        R[f'prof_{name}'] = np.full((N, len(TS)), np.nan)
    R['zero_frac'] = np.full(N, np.nan)
    start = 0
t0 = time.time()
for i in range(start, N):
    p = nat[i]
    sz, lo, hi = S15.window(p)
    blk = rd.block(lo, hi)
    R['zero_frac'][i] = float((blk == 0).mean())
    j = (p - 1.5) / 4 - sz
    assert ((j >= 15) & (j < 16)).all(), j
    q = ((p[None, :] + TSN[:, None] * nn[i][None, :]) - 1.5) / 4 - sz
    for name, net in nets.items():
        prob = S15.field(I, IMV, net, blk, lo, sz, dev)
        R[f'point_{name}'][i] = float(map_coordinates(prob, j[:, None], order=1)[0])
        R[f'prof_{name}'][i] = map_coordinates(prob, q.T, order=1)
    if (i + 1) % 100 == 0 or i + 1 == N:
        R['done'] = np.array(i + 1)
        np.savez(part, **R)
        print(json.dumps(dict(done=i + 1, of=N, seconds=round(time.time() - t0, 1), missing_chunks=len(rd.missing))), flush=True)
R['done'] = np.array(N)
R['ts'] = TS
R['corr_xyz'] = corr
np.savez_compressed(out, cls=P['cls'], block=P['block'], **R)
print('RUN_DONE', out, 'missing native chunks', len(rd.missing))
