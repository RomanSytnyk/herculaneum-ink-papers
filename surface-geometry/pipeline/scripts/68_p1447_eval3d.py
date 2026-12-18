"""Test U0nat, S9 and S9b on the native 8.64 µm scan at all 3,000 PHerc1447 points.
The window and sampling functions come from script 15.
Usage:
python -I 68_p1447_eval3d.py <out_dir> [--device cpu] [--limit N]
"""
import sys, os, json, time, importlib.util
import numpy as np
from scipy.ndimage import map_coordinates
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
argv0 = list(sys.argv)
sys.argv = ['15', 'lib']
sp = importlib.util.spec_from_file_location('s15', os.path.join(HERE, '15_p3s4_eval_points.py'))
S15 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(S15)
sys.argv = argv0
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
DEV = arg('--device', 'cpu')
LIMIT = int(arg('--limit', 0)) or None
SEED, BOOT = 20261231, 2000
TP = D('external')
PKG = TP + '/villa_stos/pkg'
MODELS = [('U0nat', TP + '/villa_stos/weights/stos-25.57m-linear-fs4.pt'), ('S9', D('runs_p9', 'S9', 'checkpoint-2500.pt')), ('S9b', D('runs_p9', 'S9b', 'checkpoint-2500.pt'))]
TS = S15.TS
TSN = TS * (2.403 / 8.64)
torch, M, I, IMV = S15.setup(PKG)
dev = torch.device(DEV)
P = np.load(D('data', 'p1447_points.npz'))
nat = P['zyx']
nn = P['nrm_b'] / np.linalg.norm(P['nrm_b'], axis=1, keepdims=True)
cls = P['cls'].astype(bool)
blk = P['block']
N = len(cls) if not LIMIT else LIMIT
rd = C.ChunkReader('PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0', C.manifest([D('data', 'p1447_ct') + ':' + D('data', 'p1447_ct_manifest.json')]), cache=200)
nets = {name: S15.load(torch, M, w, dev)[0] for name, w in MODELS}
part = os.path.join(out_dir, 'eval.partial.npz')
if os.path.exists(part):
    z = np.load(part)
    R = {k: z[k] for k in z.files}
    start = int(R['done'])
else:
    R = {}
    for name in nets:
        R[f'point_{name}'] = np.full(N, np.nan)
        R[f'prof_{name}'] = np.full((N, len(TS)), np.nan)
    R['zero_frac'] = np.full(N, np.nan)
    start = 0
t0 = time.time()
for i in range(start, N):
    p = nat[i]
    sz, lo, hi = S15.window(p)
    blkv = rd.block(lo, hi)
    R['zero_frac'][i] = float((blkv == 0).mean())
    j = (p - 1.5) / 4 - sz
    q = ((p[None, :] + TSN[:, None] * nn[i][None, :]) - 1.5) / 4 - sz
    for name, net in nets.items():
        prob = S15.field(I, IMV, net, blkv, lo, sz, dev)
        R[f'point_{name}'][i] = float(map_coordinates(prob, j[:, None], order=1)[0])
        R[f'prof_{name}'][i] = map_coordinates(prob, q.T, order=1)
    if (i + 1) % 100 == 0 or i + 1 == N:
        R['done'] = np.array(i + 1)
        np.savez(part, **R)
        print(json.dumps(dict(done=i + 1, of=N, seconds=round(time.time() - t0, 1), missing_chunks=len(rd.missing))), flush=True)
ub = np.unique(blk[:N])
mem = [np.nonzero(blk[:N] == b)[0] for b in ub]
def auc_ci(v):
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    return C.auc(v[cls[:N]], v[~cls[:N]]), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res = dict(n=N, missing_chunks=len(rd.missing), zero_frac_median=float(np.nanmedian(R['zero_frac'])))
for name in nets:
    a_max = auc_ci(R[f'prof_{name}'].max(1))
    a_pt = auc_ci(R[f'point_{name}'])
    res[name] = dict(auc_max=a_max[0], ci_max=a_max[1], auc_point=a_pt[0], ci_point=a_pt[1])
res['confirmed'] = all(res[n]['auc_max'] < 0.60 for n in nets)
np.savez_compressed(os.path.join(out_dir, 'eval.npz'), cls=cls[:N], block=blk[:N], **R)
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
print(json.dumps(res))
print('PARTB_DONE')
