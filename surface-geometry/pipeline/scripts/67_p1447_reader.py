"""Compare reader predictions and tile masks on both PHerc1447 segments.
Usage: python -I 67_p1447_reader.py <out_dir> [--device mps|cpu] [--limit N]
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
from scipy.ndimage import map_coordinates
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
NL, CH, T384, STRIDE, S = 31, 128, 384, 192, 289
SEED, BOOT = 20261230, 2000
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
say('device', DEV, 'layers', LAYERS.tolist())
WMAP = KI.compute_importance_map_2d(patch_size=(T384, T384), mode='hann', sigma_scale=0.125).numpy()
def forward(tiles):
    x = torch.from_numpy(np.stack(tiles)[:, None]).to(dev)
    with torch.inference_mode():
        p, _ = KI.logits_to_probabilities(model(x), image_hw=tuple(x.shape[-2:]), logged_resize=True)
    return p[:, 0].cpu().numpy()

SVM = C.manifest([D('data', 'p1447_sv') + ':' + D('data', 'p1447_sv_manifest.json')])
cache = {}
SEG = []
for w, sid in SEGS:
    za = json.load(open(glob.glob(D('data', 'p1447_bucket', f'*{sid}-{w}__surface-volumes__*__0__.zarray'))[0]))
    assert za['shape'][0] == NL
    pub = tifffile.imread(glob.glob(D('data', 'p1447_bucket', f'*{sid}-{w}__ink-detection__*reader-v3*.tif'))[0]).astype(np.float32) / 255.0
    T = C.Tifxyz(np.stack([tifffile.imread(D('data', 'p1447_bucket', f'PHerc1447__segments__{sid}-{w}__mesh__{sid}-on-20250521151220-8.64um.tifxyz__{c}.tif')).astype(np.float64) for c in 'xyz']))
    SEG.append(dict(w=w, root=f'PHerc1447/segments/{sid}-{w}/surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr/0', H=za['shape'][1], W=za['shape'][2], pub=pub, T=T))
def chunk(si, a, b):
    if (si, a, b) not in cache:
        key = '%s/0/%d/%d' % (SEG[si]['root'], a, b)
        ent = SVM.get(key)
        cache[(si, a, b)] = None if ent is None or 'error' in ent[1] else np.frombuffer(C.read_bytes(SVM, key), np.uint8).reshape(NL, CH, CH)
    return cache[(si, a, b)]
def sv_tile(si, y0, x0, size):
    H, W = SEG[si]['H'], SEG[si]['W']
    out = np.zeros((NL, size, size), np.uint8)
    for a in range(max(0, y0 // CH), min((H - 1) // CH, (y0 + size - 1) // CH) + 1):
        for b in range(max(0, x0 // CH), min((W - 1) // CH, (x0 + size - 1) // CH) + 1):
            ch = chunk(si, a, b)
            if ch is None:
                continue
            gy0, gy1 = max(y0, a * CH), min(y0 + size, (a + 1) * CH, H)
            gx0, gx1 = max(x0, b * CH), min(x0 + size, (b + 1) * CH, W)
            if gy1 > gy0 and gx1 > gx0:
                out[:, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = ch[:, gy0 - a * CH:gy1 - a * CH, gx0 - b * CH:gx1 - b * CH]
    return out
def prep(raw, direction, mask=None):
    L = LAYERS if direction == 'forward' else LAYERS[::-1]
    t = raw[L].astype(np.float32)
    if mask is not None:
        t *= mask[None]
    return normalize_robust(t)

P = np.load(D('data', 'p1447_points.npz'))
cls = P['cls'].astype(bool)
blk = P['block']
seg = P['seg']
cp = P['cp']
N = len(cls) if not LIMIT else LIMIT
crops = json.load(open(D('data', 'p1447_crops.json')))
CLO = np.array(crops['crops'])[np.array(crops['point_crop'])]
pub_v = np.array([map_coordinates(SEG[seg[i]]['pub'], cp[i][:, None], order=1)[0] for i in range(N)])
def auc_ci(v):
    ub = np.unique(blk[:N])
    mem = [np.nonzero(blk[:N] == b)[0] for b in ub]
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    return C.auc(v[cls[:N]], v[~cls[:N]]), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res = dict(device=DEV, n_points=N)

# (a) published tiling, per segment
fa = os.path.join(out_dir, 'ref.npz')
if os.path.exists(fa):
    z = np.load(fa)
    ref = {'forward': z['forward'], 'reverse': z['reverse']}
else:
    num = {d: np.zeros(N) for d in ('forward', 'reverse')}
    den = np.zeros(N)
    t0 = time.time()
    nt = 0
    for si in range(len(SEG)):
        PY, PX = KI._sliding_positions_1d(SEG[si]['H'], T384, STRIDE), KI._sliding_positions_1d(SEG[si]['W'], T384, STRIDE)
        cover = {}
        for i in np.nonzero(seg[:N] == si)[0]:
            cy, cx = cp[i]
            for y0 in PY:
                if y0 <= cy <= y0 + T384 - 2:
                    for x0 in PX:
                        if x0 <= cx <= x0 + T384 - 2:
                            cover.setdefault((y0, x0), []).append(i)
        for (y0, x0), pts in sorted(cover.items()):
            raw = sv_tile(si, y0, x0, T384)
            if not raw.any():
                continue
            q = np.array([[cp[i][0] - y0, cp[i][1] - x0] for i in pts]).T
            wv = map_coordinates(WMAP, q, order=1)
            den[pts] += wv
            for d, pr in zip(('forward', 'reverse'), forward([prep(raw, 'forward'), prep(raw, 'reverse')])):
                num[d][pts] += wv * map_coordinates(pr, q, order=1)
            nt += 1
            if nt % 50 == 0:
                say('(a)', nt, 'tiles', round(time.time() - t0, 1), 's')
    ref = {d: num[d] / np.maximum(den, 1e-12) for d in num}
    np.savez(fa, den=den, pub=pub_v, **ref)
corr = {d: float(np.corrcoef(ref[d], pub_v)[0, 1]) for d in ref}
DIR = max(corr, key=corr.get)
a_d, a_o, a_p = auc_ci(ref[DIR]), auc_ci(ref['reverse' if DIR == 'forward' else 'forward']), auc_ci(pub_v)
res['a'] = dict(corr_with_published=corr, direction=DIR, auc=a_d[0], ci95=a_d[1], auc_other_direction=a_o[0], auc_published=a_p[0], ci_published=a_p[1],
                anchor_A1=bool(corr[DIR] >= 0.95 and abs(a_d[0] - 0.8185) <= 0.02)); say('(a)', json.dumps(res['a']))

# (b) centred tile, crop mask
fb = os.path.join(out_dir, 'crop_partial.npz')
if os.path.exists(fb):
    z = np.load(fb)
    R = {k: z[k] for k in z.files}
    start = int(R['done'])
else:
    R = {k: np.full(N, np.nan) for k in ('F', 'M', 'S', 'mask_frac', 'h', 'side')}
    start = 0
yy, xx = np.meshgrid(np.arange(T384), np.arange(T384), indexing='ij')
t0 = time.time()
for i in range(start, N):
    si = seg[i]
    T = SEG[si]['T']
    oy, ox = int(round(cp[i][0])) - T384 // 2, int(round(cp[i][1])) - T384 // 2
    raw = sv_tile(si, oy, ox, T384)
    g = np.stack([(yy + oy + 0.5) * 0.05, (xx + ox + 0.5) * 0.05]).reshape(2, -1)
    ok = T.ok_with_normal(g)
    inside = np.zeros(g.shape[1], bool)
    if ok.any():
        Pp = T.pos(g[:, ok])[:, ::-1]
        n = T.normal(g[:, ok])[:, ::-1]
        lo = CLO[i]
        ins = np.ones(len(Pp), bool)
        for s in (-8.0, 0.0, 8.0):
            q = Pp + s * n
            ins &= ((q >= lo) & (q < lo + S)).all(1)
        inside[ok] = ins
    mask = inside.reshape(T384, T384).astype(np.float32)
    R['mask_frac'][i] = mask.mean()
    qy, qx = cp[i][0] - oy, cp[i][1] - ox
    pF, pM = forward([prep(raw, DIR), prep(raw, DIR, mask)])
    R['F'][i] = map_coordinates(pF, [[qy], [qx]], order=1)[0]
    R['M'][i] = map_coordinates(pM, [[qy], [qx]], order=1)[0]
    c0 = T384 // 2
    h = 0
    while h + 8 <= c0 and mask[c0 - (h + 8):c0 + (h + 8), c0 - (h + 8):c0 + (h + 8)].all():
        h += 8
    side = max(64, (2 * h) // 32 * 32)
    st = c0 - side // 2
    R['h'][i] = h
    R['side'][i] = side
    R['S'][i] = map_coordinates(forward([prep(raw[:, st:st + side, st:st + side], DIR, mask[st:st + side, st:st + side])])[0], [[qy - st], [qx - st]], order=1)[0]
    if (i + 1) % 100 == 0 or i + 1 == N:
        R['done'] = np.array(i + 1)
        np.savez(fb, **R)
        say('(b)', i + 1, '/', N, round(time.time() - t0, 1), 's')
aF, aM, aS = auc_ci(R['F']), auc_ci(R['M']), auc_ci(R['S'])
ub = np.unique(blk[:N])
mem = [np.nonzero(blk[:N] == b)[0] for b in ub]
rng = np.random.default_rng(SEED)
rb = []
for _ in range(BOOT):
    s = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
    c = cls[s]
    rb.append((C.auc(R['M'][s][c], R['M'][s][~c]) - 0.5) / (C.auc(R['F'][s][c], R['F'][s][~c]) - 0.5))
Rt = (aM[0] - 0.5) / (aF[0] - 0.5)
res['b'] = dict(auc_F=aF[0], ci_F=aF[1], auc_M=aM[0], ci_M=aM[1], auc_S=aS[0], ci_S=aS[1], R_tile=Rt, R_tile_ci95=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
                decision='go' if Rt >= 0.85 else ('partial' if Rt >= 0.60 else 'stop'), mask_frac_median=float(np.nanmedian(R['mask_frac'])),
                by_segment={SEG[si]['w']: dict(F=C.auc(R['F'][(seg[:N] == si) & cls[:N]], R['F'][(seg[:N] == si) & ~cls[:N]]),
                                                M=C.auc(R['M'][(seg[:N] == si) & cls[:N]], R['M'][(seg[:N] == si) & ~cls[:N]])) for si in range(len(SEG))})
say('(b)', json.dumps(res['b']))
np.savez(os.path.join(out_dir, 'crop.npz'), **R)
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
print('PARTA_DONE')
