"""Fit linear probes to frozen DINOVOL v2 features. Set DINOVOL_WEIGHTS before use.
Usage: python -I 61_p23_dinovol.py <out_dir> [--device mps|cpu] [--limit N] [--batch B]
The study used 64³ crops under amendment D-P23-1.
"""
import sys, os, json, time, types, importlib.util
import numpy as np

os.environ['HF_HUB_OFFLINE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TP = os.path.join(ROOT, 'thirdparty_p1v2', 'src', 'villa_47a9c37')
sys.path.insert(0, os.path.join(TP, 'vesuvius', 'src'))
sys.path.append(os.path.join(ROOT, 'external', 'pyarrow'))
stub = types.ModuleType('vesuvius')
stub.__path__ = [os.path.join(TP, 'vesuvius', 'src', 'vesuvius')]
sys.modules['vesuvius'] = stub
import torch
from scipy.ndimage import map_coordinates
from vesuvius.models.build.pretrained_backbones.dinovol_2_builder import build_dinovol_2_backbone
sp = importlib.util.spec_from_file_location('dvnorm', os.path.join(ROOT, 'thirdparty_dinovol', 'repo_flat', 'dinovol_2__dataset__normalization.py'))
NM = importlib.util.module_from_spec(sp)
sp.loader.exec_module(NM)
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
BATCH = int(sys.argv[sys.argv.index('--batch') + 1]) if '--batch' in sys.argv else 2
D = lambda *p: os.path.join(ROOT, *p)
SEED, BOOT = 20261223, 2000
log = open(os.path.join(out_dir, 'run.log'), 'a')
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()

# ---------------- model ----------------
weights = os.environ.get('DINOVOL_WEIGHTS', D('thirdparty_dinovol', 'weights', 'teacher_step352500.pt'))
p = torch.load(weights, map_location='cpu', weights_only=True)
net = build_dinovol_2_backbone(p['config']['model'])
sd = {k[len('backbone.'):]: v for k, v in p['teacher'].items() if k.startswith('backbone.')}
inc = net.load_state_dict(sd, strict=False)
say('A0 missing', len(inc.missing_keys), inc.missing_keys[:5], 'unexpected', len(inc.unexpected_keys), inc.unexpected_keys[:5])
assert not inc.missing_keys
dev = torch.device(DEV)
net = net.to(dev).eval()


def feats(crops, qs):                                # crops: list of float32 128^3 (normalized); qs: point position in crop (zyx voxels)
    x = torch.from_numpy(np.stack(crops)[:, None]).to(dev)
    with torch.inference_mode():
        t = net.forward_features(x, masks=None, view_kind='local')['x_norm_patchtokens']
    t = t.float().cpu().numpy().reshape(len(crops), G, G, G, -1)
    out = []
    for b, q in enumerate(qs):
        g = (np.asarray(q) - 3.5) / 8.0
        g0 = np.clip(np.floor(g).astype(int), 0, G - 2)
        f = np.clip(g - g0, 0, 1)
        v = 0
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = (f[0] if dz else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dx else 1 - f[2])
                    v = v + w * t[b, g0[0] + dz, g0[1] + dy, g0[2] + dx]
        out.append(v)
    return np.stack(out)


S_CROP = 64
G = S_CROP // 8
def crop_N(block_fn, pt):
    lo = np.floor(pt).astype(int) - S_CROP // 2
    raw = block_fn(lo, lo + S_CROP).astype(np.float32)
    return raw, pt - lo
def crop_U(block_fn, pt):
    lo = np.floor(pt).astype(int) - 12
    raw = block_fn(lo, lo + 24).astype(np.float32)
    k = (np.arange(S_CROP) - (S_CROP - 1) / 2) * 0.25
    zz, yy, xx = np.meshgrid(pt[0] + k - lo[0], pt[1] + k - lo[1], pt[2] + k - lo[2], indexing='ij')
    up = map_coordinates(raw, [zz, yy, xx], order=1, mode='nearest').astype(np.float32)
    return up, np.array([(S_CROP - 1) / 2] * 3), raw
def run_set(name, pts, block_fn):
    f = os.path.join(out_dir, f'feat_{name}.npz')
    if os.path.exists(f):
        z = np.load(f)
        return z['N'].astype(np.float32), z['U'].astype(np.float32), z['zeroN']
    FN, FU, Z0 = [], [], []
    t0 = time.time()
    for s in range(0, len(pts), BATCH):
        cN, qN, cU, qU = [], [], [], []
        for pt in pts[s:s + BATCH]:
            r, q = crop_N(block_fn, pt)
            Z0.append(float((r == 0).mean()))
            cN.append(NM.normalize_robust(r))
            qN.append(q)
            u, q2, _ = crop_U(block_fn, pt)
            cU.append(NM.normalize_robust(u))
            qU.append(q2)
        FN.append(feats(cN, qN))
        FU.append(feats(cU, qU))
        if (s // BATCH + 1) % 50 == 0:
            say(name, s + len(cN), '/', len(pts), round(time.time() - t0, 1), 's')
    FN, FU, Z0 = np.concatenate(FN), np.concatenate(FU), np.array(Z0)
    np.savez(f, N=FN.astype(np.float16), U=FU.astype(np.float16), zeroN=Z0)
    return FN, FU, Z0


# ---------------- 0841 points ----------------
Z = np.load(D('data', 'p3s4_eval_points.npz'))
cls = Z['cls'].astype(bool)
blk = Z['block']
plan = json.load(open(D('data', 'p3s4_eval_plan.json')))
A = np.array(plan['A'])
corr = np.array(json.load(open(D('results', 'p3s4_anchor_a3.json')))['corr_xyz'])
nat = (Z['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr)[:, ::-1]
if LIMIT:
    nat, cls, blk = nat[:LIMIT], cls[:LIMIT], blk[:LIMIT]
rd = C.ChunkReader(plan['nat_root'], C.manifest([D('data', 'p9_eval_ct') + ':' + D('data', 'p3s4_eval_ct_manifest.json') + ',' + D('data', 'p9_evalx_manifest.json')]), cache=400)

# ---------------- 0139 points (mechanical selection, file-existence check only) ----------------
import pyarrow.parquet as pq
tb = pq.read_table(D('data', 'p9b_labels.parquet'), columns=['points_zyx', 'label']).to_pydict()
P39, L39 = [], []
for pts, lab in zip(tb['points_zyx'], tb['label']):
    for q in pts:
        P39.append(q)
        L39.append(lab == 'ink')
P39 = np.array(P39, np.float64)
L39 = np.array(L39)
order = np.random.default_rng(SEED).permutation(len(P39))
Z39 = D('data', 'p9b_ct.zarr', '0')
def has_all(pt):
    lo = np.floor(pt).astype(int) - 64
    return all(os.path.exists(os.path.join(Z39, '%d/%d/%d' % k)) for k in C.chunks_of_box(lo, lo + 128))
sel, ni, nn = [], 0, 0
need = 1500 if not LIMIT else LIMIT // 2
for i in order:
    if (L39[i] and ni >= need) or ((not L39[i]) and nn >= need):
        continue
    if has_all(P39[i]):
        sel.append(i)
        ni += int(L39[i])
        nn += int(not L39[i])
    if ni >= need and nn >= need:
        break
sel = np.array(sel)
P39s, L39s = P39[sel], L39[sel]
say('0139 selected', len(sel), 'ink', int(L39s.sum()))
c39 = {}
def blk39(lo, hi):
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    out = np.zeros(tuple(hi - lo), np.uint8)
    for k in C.chunks_of_box(lo, hi):
        if k not in c39:
            if len(c39) > 300:
                c39.pop(next(iter(c39)))
            f = os.path.join(Z39, '%d/%d/%d' % k)
            c39[k] = np.fromfile(f, np.uint8).reshape(128, 128, 128) if os.path.exists(f) else None
        a = c39[k]
        if a is None:
            continue
        g0 = np.maximum(lo, np.array(k) * 128)
        g1 = np.minimum(hi, (np.array(k) + 1) * 128)
        out[tuple(slice(g0[j] - lo[j], g1[j] - lo[j]) for j in range(3))] = a[tuple(slice(g0[j] - k[j] * 128, g1[j] - k[j] * 128) for j in range(3))]
    return out

F41N, F41U, Z41 = run_set('0841', nat, rd.block)
say('0841 missing chunks', len(rd.missing), 'zeroN>0.5:', int((Z41 > 0.5).sum()))
F39N, F39U, Z39f = run_set('0139', P39s, blk39)
say('0139 zeroN>0.5:', int((Z39f > 0.5).sum()))

# ---------------- probes ----------------
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
ub = np.unique(blk)
mem = [np.nonzero(blk == b)[0] for b in ub]
def auc_ci(v):
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    return float(C.auc(v[cls], v[~cls])), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def probe_A(F, y):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(F, y, blk):
        m = clf().fit(F[tr], y[tr])
        oof[te] = m.decision_function(F[te])
    return oof
res = dict(device=DEV, n0841=int(len(cls)), n0139=int(len(sel)), missing_0841=len(rd.missing))
for arm, F41, F39 in (('N', F41N, F39N), ('U', F41U, F39U)):
    a = auc_ci(probe_A(F41, cls))
    yp = cls.copy()
    rng = np.random.default_rng(SEED)
    for m in mem:
        yp[m] = rng.permutation(yp[m])
    oofp = probe_A(F41, yp)
    a1 = float(C.auc(oofp[yp], oofp[~yp]))
    b = auc_ci(clf().fit(F39, L39s).decision_function(F41))
    res[arm] = dict(A_auc=a[0], A_ci=a[1], A1_null_auc=a1, A1_ok=bool(0.45 <= a1 <= 0.55), B_auc=b[0], B_ci=b[1])
    say(arm, json.dumps(res[arm]))
res['B_pass'] = any(res[a]['B_auc'] >= 0.70 and res[a]['B_ci'][0] > 0.60 for a in ('N', 'U'))
res['A_fail_both'] = all(res[a]['A_auc'] < 0.60 for a in ('N', 'U'))
res['verdict'] = 'transfer' if res['B_pass'] else ('no_linear_signal' if res['A_fail_both'] else 'intermediate')
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
say('VERDICT', res['verdict'])
print('P23_DONE')
