"""Evaluate intensity and texture features along the reference sheet.
Usage: python -I 62_p32_texture.py <out_json>
"""
import sys, os, json, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

out_json = sys.argv[1]
SEED, BOOT = 20261224, 2000
SV0 = 'PHerc0841/segments/20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0'
H, W, NL, CH = 4220, 4760, 28, 128
LAYERS = np.arange(6, 23)
SVM = C.manifest([D('data', 'p1v2_sv') + ':' + D('data', 'p1v2_sv_manifest.json')])
cache = {}
def chunk(a, b):
    if (a, b) not in cache:
        key = '%s/0/%d/%d' % (SV0, a, b)
        ent = SVM.get(key)
        cache[(a, b)] = None if ent is None or 'error' in ent[1] else np.frombuffer(C.read_bytes(SVM, key), np.uint8).reshape(NL, CH, CH)
    return cache[(a, b)]
def tile(y0, x0, size):
    out = np.zeros((NL, size, size), np.uint8)
    for a in range(max(0, y0 // CH), min((H - 1) // CH, (y0 + size - 1) // CH) + 1):
        for b in range(max(0, x0 // CH), min((W - 1) // CH, (x0 + size - 1) // CH) + 1):
            ch = chunk(a, b)
            if ch is None:
                continue
            gy0, gy1 = max(y0, a * CH), min(y0 + size, (a + 1) * CH, H)
            gx0, gx1 = max(x0, b * CH), min(x0 + size, (b + 1) * CH, W)
            if gy1 > gy0 and gx1 > gx0:
                out[:, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = ch[:, gy0 - a * CH:gy1 - a * CH, gx0 - b * CH:gx1 - b * CH]
    return out

Z = np.load(D('data', 'p3s4_eval_points.npz'))
cls = Z['cls'].astype(bool)
blk = Z['block']
N = len(cls)
cp = np.load(D('data', 'p1v2_canvas_fix.npz'))['cprime']
groups = {'r8': [], 'r32': [], 'r96': [], 'grad': [], 'prof': []}
F = []
for i in range(N):
    cy, cx = int(round(cp[i][0])), int(round(cp[i][1]))
    t = tile(cy - 96, cx - 96, 192)[LAYERS].astype(np.float32)
    valid = (t != 0).any(0)
    v = t[:, valid]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-6
    t = (t - med) / mad
    f = []
    for r in (8, 32, 96):
        s = t[:, 96 - r:96 + r, 96 - r:96 + r]
        m = valid[96 - r:96 + r, 96 - r:96 + r]
        f += [s[:, m].mean(1) if m.any() else np.zeros(17), s[:, m].std(1) if m.any() else np.zeros(17)]
    s = t[:, 96 - 33:96 + 33, 96 - 33:96 + 33]
    gy = (s[:, 2:, 1:-1] - s[:, :-2, 1:-1]) / 2
    gx = (s[:, 1:-1, 2:] - s[:, 1:-1, :-2]) / 2
    m = valid[96 - 32:96 + 32, 96 - 32:96 + 32]
    g = np.sqrt(gy ** 2 + gx ** 2)
    f.append(g[:, m].mean(1) if m.any() else np.zeros(17))
    f.append(t[:, 95:98, 95:98].reshape(17, -1).mean(1))
    F.append(np.concatenate(f))
F = np.array(F)
F[~np.isfinite(F)] = 0
idx = {'r8': np.r_[0:34], 'r32': np.r_[34:68], 'r96': np.r_[68:102], 'grad': np.r_[102:119], 'prof': np.r_[119:136], 'all': np.r_[0:136]}
ub = np.unique(blk)
mem = [np.nonzero(blk == b)[0] for b in ub]
def oof(X, y):
    o = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, blk):
        o[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr]).decision_function(X[te])
    return o
def auc_ci(v):
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    return float(C.auc(v[cls], v[~cls])), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res = {}
for k, ix in idx.items():
    a = auc_ci(oof(F[:, ix], cls))
    res[k] = dict(auc=a[0], ci95=a[1])
yp = cls.copy()
rng = np.random.default_rng(SEED)
for m in mem:
    yp[m] = rng.permutation(yp[m])
o = oof(F, yp)
res['null_auc'] = float(C.auc(o[yp], o[~yp]))
res['null_ok'] = bool(0.45 <= res['null_auc'] <= 0.55)
A = res['all']['auc']
res['verdict'] = 'signal' if A >= 0.70 else ('no_signal' if A < 0.60 else 'intermediate')
json.dump(res, open(out_json, 'w'), indent=1)
print(json.dumps(res))
