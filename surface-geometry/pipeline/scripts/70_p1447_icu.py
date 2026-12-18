"""Trace from known points on the 120 selected PHerc1447 crops using Vb.
Usage: python -I 70_p1447_icu.py <out_dir> [--device mps|cpu] [--limit N]
"""
import sys, os, json, time, types, glob, importlib.util
import numpy as np
os.environ['HF_HUB_OFFLINE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
TP = D('thirdparty_p1v2', 'src', 'villa_47a9c37')
sys.path.insert(0, os.path.join(TP, 'ink-detection'))
sys.path.insert(1, os.path.join(TP, 'vesuvius', 'src'))
stub = types.ModuleType('vesuvius')
stub.__path__ = [os.path.join(TP, 'vesuvius', 'src', 'vesuvius')]
sys.modules['vesuvius'] = stub
import torch, tifffile
from scipy.ndimage import map_coordinates, gaussian_filter
from koine_machines.inference import infer as KI
from vesuvius.image_proc.intensity.normalization import normalize_robust
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
DEV = arg('--device', 'cpu')
LIMIT = int(arg('--limit', 0)) or None
S, G, R, T384, NL = 289, 257, 128, 384, 31
THR, SW = 0.2, 12.0
SEED, BOOT = 20261232, 2000
SEGS = [('w058', '20260928183143'), ('w060', '20260928183144')]
log = open(os.path.join(out_dir, 'run.log'), 'a')
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()
WP = D('thirdparty_p1v2', 'reader_v3_hf', 'reader-v3.pth')
bundle = KI.build_repo_training_model_bundle(torch.load(WP, map_location='cpu', weights_only=True), WP)
dev = torch.device(DEV)
model = bundle.model.to(dev).eval()
LAYERS = KI.center_crop_layer_indices(np.arange(NL), output_depth=17)
DIR = json.load(open(D('results', 'p1447_partA', 'result.json')))['a']['direction']                 # chosen in part A (no labels)
LORD = LAYERS if DIR == 'forward' else LAYERS[::-1]
def reader(tiles):
    x = torch.from_numpy(np.stack([normalize_robust(t) for t in tiles])[:, None]).to(dev)
    with torch.inference_mode():
        p, _ = KI.logits_to_probabilities(model(x), image_hw=(T384, T384), logged_resize=True)
    return [float(map_coordinates(q, [[192.0], [192.0]], order=1)[0]) for q in p[:, 0].cpu().numpy()]
SVM = C.manifest([D('data', 'p1447_sv') + ':' + D('data', 'p1447_sv_manifest.json')])
svc = {}
SEG = []
for w, sid in SEGS:
    za = json.load(open(glob.glob(D('data', 'p1447_bucket', f'*{sid}-{w}__surface-volumes__*__0__.zarray'))[0]))
    T = C.Tifxyz(np.stack([tifffile.imread(D('data', 'p1447_bucket', f'PHerc1447__segments__{sid}-{w}__mesh__{sid}-on-20250521151220-8.64um.tifxyz__{c}.tif')).astype(np.float64) for c in 'xyz']))
    SEG.append(dict(root=f'PHerc1447/segments/{sid}-{w}/surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr/0', H=za['shape'][1], W=za['shape'][2], T=T))
def sv_tile(si, y0, x0, size):
    H, W = SEG[si]['H'], SEG[si]['W']
    out = np.zeros((NL, size, size), np.uint8)
    for a in range(max(0, y0 // 128), min((H - 1) // 128, (y0 + size - 1) // 128) + 1):
        for b in range(max(0, x0 // 128), min((W - 1) // 128, (x0 + size - 1) // 128) + 1):
            if (si, a, b) not in svc:
                key = '%s/0/%d/%d' % (SEG[si]['root'], a, b)
                ent = SVM.get(key)
                svc[(si, a, b)] = None if ent is None or 'error' in ent[1] else np.frombuffer(C.read_bytes(SVM, key), np.uint8).reshape(NL, 128, 128)
            ch = svc[(si, a, b)]
            if ch is None:
                continue
            gy0, gy1 = max(y0, a * 128), min(y0 + size, (a + 1) * 128, H)
            gx0, gx1 = max(x0, b * 128), min(x0 + size, (b + 1) * 128, W)
            if gy1 > gy0 and gx1 > gx0:
                out[:, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = ch[:, gy0 - a * 128:gy1 - a * 128, gx0 - b * 128:gx1 - b * 128]
    return out
P = np.load(D('data', 'p1447_points.npz'))
cls = P['cls'].astype(bool)
blk = P['block']
seg = P['seg']
cp = P['cp']
nat = P['zyx']
N = len(cls)
crops = json.load(open(D('data', 'p1447_crops.json')))
CL = np.array(crops['crops'])
PC = np.array(crops['point_crop'])
SUB = json.load(open(D('data', 'p1447_subset.json')))['subset_crops']
SUB = SUB[:LIMIT] if LIMIT else SUB
pts = np.nonzero(np.isin(PC, SUB))[0]
gp = ((cp + 0.5) * 0.05).T
XM = np.zeros((N, 3))
NRM = np.zeros((N, 3))
for si in range(2):
    ii = np.nonzero(seg == si)[0]
    XM[ii] = SEG[si]['T'].pos(gp[:, ii])[:, ::-1]
    NRM[ii] = SEG[si]['T'].normal(gp[:, ii])[:, ::-1]
rd = C.ChunkReader('PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0', C.manifest([D('data', 'p1447_ct') + ':' + D('data', 'p1447_ct_manifest.json')]), cache=300)
res = dict(device=DEV, direction=DIR, n_points=int(len(pts)))
# A0: layer calibration on the subset points
TT = np.arange(-24, 24.01, 0.5)
svv = np.zeros((len(pts), NL))
ctp = np.zeros((len(pts), len(TT)))
for n_, i in enumerate(pts[np.argsort(PC[pts], kind='stable')]):
    y, x = cp[i]
    y0, x0 = int(np.floor(y)) - 1, int(np.floor(x)) - 1
    t = sv_tile(seg[i], y0, x0, 4).astype(np.float32)
    svv[n_] = [map_coordinates(t[k], [[y - y0], [x - x0]], order=1)[0] for k in range(NL)]
    lo = np.floor(XM[i]).astype(int) - 30
    b = rd.block(lo, lo + 61).astype(np.float32)
    ctp[n_] = map_coordinates(b, (XM[i][None, :] + TT[:, None] * NRM[i][None, :] - lo).T, order=1)
best = (-2, None, None)
for sg in (1, -1):
    for c0 in np.arange(8, 23.01, 0.5):
        pred = np.stack([np.interp(sg * (np.arange(NL) - c0), TT, ctp[k]) for k in range(len(pts))])
        a_ = svv - svv.mean(1, keepdims=True)
        b_ = pred - pred.mean(1, keepdims=True)
        r = float(np.nanmean((a_ * b_).sum(1) / np.sqrt((a_ ** 2).sum(1) * (b_ ** 2).sum(1) + 1e-9)))
        if r > best[0]:
            best = (r, sg, float(c0))
SG, C0 = best[1], best[2]
OFF = SG * (LORD.astype(np.float64) - C0)
res['A0'] = dict(mean_corr=best[0], sign=SG, c0=C0, ok=bool(best[0] >= 0.9))
say('A0', json.dumps(res['A0']))
# A1: my renderer on official geometry, first 200 subset points (by crop order)
gy, gx = np.meshgrid(np.arange(G) - R, np.arange(G) - R, indexing='ij')
a1 = []
for i in pts[np.argsort(PC[pts], kind='stable')][:200]:
    lo = CL[PC[i]]
    raw = rd.block(lo, lo + S).astype(np.float32)
    T = SEG[seg[i]]['T']
    oy, ox = int(round(cp[i][0])), int(round(cp[i][1]))
    g = np.stack([(gy + oy + 0.5) * 0.05, (gx + ox + 0.5) * 0.05]).reshape(2, -1)
    ok = T.ok_with_normal(g)
    Pp = np.zeros((G * G, 3))
    n = np.zeros((G * G, 3))
    Pp[ok] = T.pos(g[:, ok])[:, ::-1]
    n[ok] = T.normal(g[:, ok])[:, ::-1]
    ins = ok & ((Pp - lo >= 0) & (Pp - lo < S)).all(1)
    ours = np.stack([map_coordinates(raw, (Pp + o * n - lo).T, order=1, cval=0) for o in OFF])
    sv = sv_tile(seg[i], oy - R, ox - R, G)[LORD].reshape(17, -1).astype(np.float32)
    m = ins & (sv.sum(0) > 0)
    if m.sum() > 1000:
        a1.append(float(np.corrcoef(ours[:, m].ravel(), sv[:, m].ravel())[0, 1]))
res['A1'] = dict(n=len(a1), median_corr=float(np.median(a1)) if a1 else None, ok=bool(a1 and np.median(a1) >= 0.9))
say('A1', json.dumps(res['A1']))
# pipeline Vb
ff = os.path.join(out_dir, 'icu_partial.npz')
if os.path.exists(ff):
    z = np.load(ff)
    OUT = {k: z[k] for k in z.files}
    done = set(z['done_crops'].tolist())
else:
    OUT = dict(score=np.full(N, np.nan), found=np.zeros(N, bool), seed_t=np.full(N, np.nan), valid_frac=np.full(N, np.nan))
    done = set()
ring_idx = [np.argwhere(np.maximum(abs(gy), abs(gx)) == r) for r in range(R + 1)]
t0 = time.time()
nd = 0
for k in SUB:
    if k in done:
        continue
    lo = CL[k]
    Pk = np.load(D('results', 'p1447_partC1', 'P', f'crop_{k:03d}.npz'))['P'].astype(np.float32) / 255.0
    raw = rd.block(lo, lo + S).astype(np.float32)
    batch, bidx = [], []
    for i in np.nonzero(PC == k)[0]:
        p = nat[i] - lo
        c = np.round(p).astype(int)
        w0 = np.maximum(c - 16, 0)
        w1 = np.minimum(c + 17, S)
        win = gaussian_filter(Pk[w0[0]:w1[0], w0[1]:w1[1], w0[2]:w1[2]], 1.5)
        gz, gyy, gxx = np.gradient(win)
        J = np.array([[np.sum(a * b) for b in (gz, gyy, gxx)] for a in (gz, gyy, gxx)])
        ev, V = np.linalg.eigh(J)
        n0 = V[:, -1]
        if n0 @ NRM[i] < 0:
            n0 = -n0
        tt = np.arange(-SW, SW + 0.01, 0.5)
        pr = map_coordinates(Pk, (p[None, :] + tt[:, None] * n0[None, :]).T, order=1, cval=0)
        pk = [j for j in range(1, len(tt) - 1) if pr[j] >= THR and pr[j] >= pr[j - 1] and pr[j] >= pr[j + 1]]
        if not pk:
            OUT['score'][i] = 0.0
            continue
        j = min(pk, key=lambda q: abs(tt[q]))
        s = p + tt[j] * n0
        OUT['found'][i] = True
        OUT['seed_t'][i] = tt[j]
        e = np.array([1.0, 0, 0]) if abs(n0[0]) < 0.9 else np.array([0, 1.0, 0])
        t1 = np.cross(n0, e)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n0, t1)
        H = np.full((G, G), np.nan)
        H[R, R] = 0.0
        hh = np.arange(-3, 3.01, 0.5)
        for r in range(1, R + 1):
            ij = ring_idx[r]
            Hp = np.pad(H, 1, constant_values=np.nan)
            nb = np.stack([Hp[ij[:, 0] + 1 + da, ij[:, 1] + 1 + db] for da in (-1, 0, 1) for db in (-1, 0, 1)], 1)
            has = np.isfinite(nb).any(1)
            if not has.any():
                break
            ij = ij[has]
            hp = np.nanmedian(nb[has], 1)
            u = (ij[:, 0] - R).astype(float)
            v = (ij[:, 1] - R).astype(float)
            cand = (s[None, :] + u[:, None] * t1[None, :] + v[:, None] * t2[None, :])[:, None, :] + (hp[:, None] + hh[None, :])[:, :, None] * n0[None, None, :]
            inside = ((cand >= 0) & (cand <= S - 1)).all(2)
            val = map_coordinates(Pk, cand.reshape(-1, 3).T, order=1, cval=0).reshape(cand.shape[:2])
            val[~inside] = 0
            am = val.argmax(1)
            acc = val[np.arange(len(am)), am] >= THR
            H[ij[acc, 0], ij[acc, 1]] = hp[acc] + hh[am[acc]]
        W = np.isfinite(H)
        OUT['valid_frac'][i] = W.mean()
        hs = gaussian_filter(np.where(W, H, 0), 2) / np.maximum(gaussian_filter(W.astype(float), 2), 1e-6)
        hu, hv = np.gradient(hs)
        nl = n0[None, None, :] - hu[..., None] * t1 - hv[..., None] * t2
        nl /= np.linalg.norm(nl, axis=2, keepdims=True)
        Q = s[None, None, :] + gy[..., None] * t1 + gx[..., None] * t2 + hs[..., None] * n0
        tile = np.zeros((17, T384, T384), np.float32)
        for li, o in enumerate(OFF):
            lay = map_coordinates(raw, (Q + o * nl).reshape(-1, 3).T, order=1, cval=0).reshape(G, G)
            lay[~W] = 0
            tile[li, 64:64 + G, 64:64 + G] = lay
        batch.append(tile)
        bidx.append(i)
        if len(batch) == 2:
            for ii, sc in zip(bidx, reader(batch)):
                OUT['score'][ii] = sc
            batch, bidx = [], []
    if batch:
        for ii, sc in zip(bidx, reader(batch)):
            OUT['score'][ii] = sc
    done.add(k)
    nd += 1
    np.savez(ff, done_crops=np.array(sorted(done)), **OUT)
    say('crop', nd, '/', len(SUB), 'k', k, round(time.time() - t0, 1), 's')
# metrics on the subset points
y = cls[pts]
b = blk[pts]
ub = np.unique(b)
mem = [np.nonzero(b == q)[0] for q in ub]
sc = OUT['score'][pts]
A = np.load(D('results', 'p1447_partA', 'crop.npz'))
M = A['M'][pts]
F = A['F'][pts]
rng = np.random.default_rng(SEED)
bs = []
for _ in range(BOOT):
    s_ = np.concatenate([mem[q] for q in rng.integers(0, len(ub), len(ub))])
    yy = y[s_]
    sampled_auc = C.auc(sc[s_][yy], sc[s_][~yy])
    am_ = C.auc(M[s_][yy], M[s_][~yy])
    bs.append((sampled_auc, (sampled_auc - 0.5) / (am_ - 0.5), sampled_auc - am_))
bs = np.array(bs)
q = lambda c: [float(np.percentile(bs[:, c], 2.5)), float(np.percentile(bs[:, c], 97.5))]
seeded_auc, aM, aF = C.auc(sc[y], sc[~y]), C.auc(M[y], M[~y]), C.auc(F[y], F[~y])
Rg = (seeded_auc - 0.5) / (aM - 0.5)
res['ICU'] = dict(n=int(len(pts)), n_blocks=int(len(ub)), auc_icu=seeded_auc, ci_icu=q(0), auc_M_subset=aM, auc_F_subset=aF, R_geom=Rg, R_geom_ci=q(1), diff_icu_M=seeded_auc - aM, diff_ci=q(2),
                  decision='go' if Rg >= 0.85 else ('partial' if Rg >= 0.60 else 'bottleneck'), found_frac=float(OUT['found'][pts].mean()),
                  valid_frac_median=float(np.nanmedian(OUT['valid_frac'][pts])))
say('ICU', json.dumps(res['ICU']))
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
print('PARTC2_DONE')
