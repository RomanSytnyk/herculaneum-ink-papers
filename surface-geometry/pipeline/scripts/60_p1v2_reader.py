"""Compare the two layer orders and the full, masked and inner tiles on PHerc0841.
F is the full tile, M is the masked tile and S is the largest square inside the crop.
Usage: python -I 60_p1v2_reader.py <out_dir> [--device mps|cpu] [--limit N]
"""
import sys, os, io, json, time, types, importlib.util
import numpy as np

os.environ['HF_HUB_OFFLINE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TP = os.path.join(ROOT, 'thirdparty_p1v2', 'src', 'villa_47a9c37')
sys.path.insert(0, os.path.join(TP, 'ink-detection'))
sys.path.insert(1, os.path.join(TP, 'vesuvius', 'src'))
stub = types.ModuleType('vesuvius')
stub.__path__ = [os.path.join(TP, 'vesuvius', 'src', 'vesuvius')]
sys.modules['vesuvius'] = stub
import torch
import tifffile
from scipy.ndimage import map_coordinates
from koine_machines.inference import infer as KI
from vesuvius.image_proc.intensity.normalization import normalize_robust

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
D = lambda *p: os.path.join(ROOT, *p)
SEG = 'PHerc0841/segments/20260220213127-w00'
SV0 = SEG + '/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0'
MESH = SEG + '/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/'
H, W, NL, CH, T384, STRIDE, S = 4220, 4760, 28, 128, 384, 192, 266
SEED, BOOT = 20261218, 2000
log = open(os.path.join(out_dir, 'run.log'), 'a')
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()

# ---------------- model ----------------
WPATH = D('thirdparty_p1v2', 'reader_v3_hf', 'reader-v3.pth')
payload = torch.load(WPATH, map_location='cpu', weights_only=True)
bundle = KI.build_repo_training_model_bundle(payload, WPATH)
assert bundle.in_chans == 17 and bundle.roi_size == T384 and bundle.preprocessing == 'tifxyz_robust', (bundle.in_chans, bundle.roi_size, bundle.preprocessing)
dev = torch.device(DEV)
model = bundle.model.to(dev).eval()
LAYERS = KI.center_crop_layer_indices(np.arange(NL), output_depth=17)
say('device', DEV, 'layers', LAYERS.tolist())
WMAP = KI.compute_importance_map_2d(patch_size=(T384, T384), mode='hann', sigma_scale=0.125).numpy()


def forward(tiles):                                  # list of float32 (17, h, w) already normalized, same h, w
    x = torch.from_numpy(np.stack(tiles)[:, None]).to(dev)
    with torch.inference_mode():
        logits = model(x)
        p, _ = KI.logits_to_probabilities(logits, image_hw=tuple(x.shape[-2:]), logged_resize=True)
    return p[:, 0].cpu().numpy()


# ---------------- render reader ----------------
SVM = C.manifest([D('data', 'p1v2_sv') + ':' + D('data', 'p1v2_sv_manifest.json')])
cache = {}
def sv_chunk(a, b):
    if (a, b) not in cache:
        key = '%s/0/%d/%d' % (SV0, a, b)
        ent = SVM.get(key)
        cache[(a, b)] = None if ent is None or 'error' in ent[1] else np.frombuffer(C.read_bytes(SVM, key), np.uint8).reshape(NL, CH, CH)
    return cache[(a, b)]
def sv_tile(y0, x0, size):                           # (28, size, size) uint8, zeros outside canvas / absent chunks
    out = np.zeros((NL, size, size), np.uint8)
    for a in range(max(0, y0 // CH), min((H - 1) // CH, (y0 + size - 1) // CH) + 1):
        for b in range(max(0, x0 // CH), min((W - 1) // CH, (x0 + size - 1) // CH) + 1):
            ch = sv_chunk(a, b)
            if ch is None:
                continue
            gy0, gy1 = max(y0, a * CH), min(y0 + size, (a + 1) * CH, H)
            gx0, gx1 = max(x0, b * CH), min(x0 + size, (b + 1) * CH, W)
            if gy1 > gy0 and gx1 > gx0:
                out[:, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = ch[:, gy0 - a * CH:gy1 - a * CH, gx0 - b * CH:gx1 - b * CH]
    return out
def prep(raw28, direction, mask=None):
    L = LAYERS if direction == 'forward' else LAYERS[::-1]
    t = raw28[L].astype(np.float32)
    if mask is not None:
        t *= mask[None]
    return normalize_robust(t)


# ---------------- points ----------------
Z = np.load(D('data', 'p3s4_eval_points.npz'))
cls = Z['cls'].astype(bool)
blk = Z['block']
cp = np.load(D('data', 'p1v2_canvas_fix.npz'))['cprime']
N = len(cls) if LIMIT is None else LIMIT
crops = json.load(open(D('data', 'p1v2_crops.json')))
CLO = np.array(crops['crops'])[np.array(crops['point_crop'])]     # zyx
pub = tifffile.imread([os.path.join(D('data', 'p1v2_meta'), f) for f in os.listdir(D('data', 'p1v2_meta')) if f.endswith('-reader-v3-tile384-stride192.tif')][0]).astype(np.float32) / 255.0
pub_v = map_coordinates(pub, cp.T, order=1)


def auc_ci(v, idx=None):
    ub = np.unique(blk[:N])
    mem = [np.nonzero(blk[:N] == b)[0] for b in ub]
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    return C.auc(v[cls[:N]], v[~cls[:N]]), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


res = dict(device=DEV, n_points=N)
# ---------------- (a) published tiling ----------------
fa = os.path.join(out_dir, 'ref.npz')
if os.path.exists(fa):
    z = np.load(fa)
    ref = {'forward': z['forward'], 'reverse': z['reverse']}
else:
    PY, PX = KI._sliding_positions_1d(H, T384, STRIDE), KI._sliding_positions_1d(W, T384, STRIDE)
    cover = {}
    for i in range(N):
        cy, cx = cp[i]
        for y0 in PY:
            if y0 <= cy <= y0 + T384 - 2:
                for x0 in PX:
                    if x0 <= cx <= x0 + T384 - 2:
                        cover.setdefault((y0, x0), []).append(i)
    say('(a) tiles', len(cover))
    num = {d: np.zeros(N) for d in ('forward', 'reverse')}
    den = np.zeros(N)
    t0 = time.time()
    for k, ((y0, x0), pts) in enumerate(sorted(cover.items())):
        raw = sv_tile(y0, x0, T384)
        if not raw.any():
            continue
        q = np.array([[cp[i][0] - y0, cp[i][1] - x0] for i in pts]).T
        wv = map_coordinates(WMAP, q, order=1)
        den[pts] += wv
        probs = forward([prep(raw, 'forward'), prep(raw, 'reverse')])
        for d, pr in zip(('forward', 'reverse'), probs):
            num[d][pts] += wv * map_coordinates(pr, q, order=1)
        if (k + 1) % 50 == 0:
            say('(a)', k + 1, '/', len(cover), round(time.time() - t0, 1), 's')
    ref = {d: num[d] / np.maximum(den, 1e-12) for d in num}
    np.savez(fa, den=den, pub=pub_v[:N], **ref)
corr = {d: float(np.corrcoef(ref[d], pub_v[:N])[0, 1]) for d in ref}
DIR = max(corr, key=corr.get)
res['a'] = dict(corr_with_published=corr, direction=DIR)
a_dir = auc_ci(ref[DIR])
a_oth = auc_ci(ref['reverse' if DIR == 'forward' else 'forward'])
a_pub = auc_ci(pub_v[:N])
res['a'].update(auc=a_dir[0], ci95=a_dir[1], auc_other_direction=a_oth[0], ci95_other=a_oth[1], auc_published=a_pub[0],
                anchor_A1=bool(corr[DIR] >= 0.95 and abs(a_dir[0] - 0.9157) <= 0.02))
say('(a)', json.dumps(res['a']))

# ---------------- (b) centred tile, crop mask ----------------
MAN = C.manifest([D('data', 'p1_mesh') + ':' + D('data', 'p1_mesh_manifest.json')])
import tifffile as _tf
T = C.Tifxyz(np.stack([_tf.imread(io.BytesIO(C.read_bytes(MAN, MESH + k + '.tif'))).astype(np.float64) for k in 'xyz']))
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
    oy, ox = int(round(cp[i][0])) - T384 // 2, int(round(cp[i][1])) - T384 // 2
    raw = sv_tile(oy, ox, T384)
    g = np.stack([(yy + oy + 0.5) * 0.05, (xx + ox + 0.5) * 0.05]).reshape(2, -1)
    ok = T.ok_with_normal(g)
    inside = np.zeros(g.shape[1], bool)
    if ok.any():
        P = T.pos(g[:, ok])[:, ::-1]
        n = T.normal(g[:, ok])[:, ::-1]
        lo = CLO[i]
        ins = np.ones(len(P), bool)
        for s in (-8.0, 0.0, 8.0):
            q = P + s * n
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
    pS = forward([prep(raw[:, st:st + side, st:st + side], DIR, mask[st:st + side, st:st + side])])[0]
    R['S'][i] = map_coordinates(pS, [[qy - st], [qx - st]], order=1)[0]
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
    f = C.auc(R['F'][s][c], R['F'][s][~c])
    m = C.auc(R['M'][s][c], R['M'][s][~c])
    rb.append((m - 0.5) / (f - 0.5))
Rt = (aM[0] - 0.5) / (aF[0] - 0.5)
res['b'] = dict(auc_F=aF[0], ci_F=aF[1], auc_M=aM[0], ci_M=aM[1], auc_S=aS[0], ci_S=aS[1], R_tile=Rt,
                R_tile_ci95=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
                decision='go' if Rt >= 0.85 else ('partial' if Rt >= 0.60 else 'stop'),
                mask_frac_median=float(np.nanmedian(R['mask_frac'])), side_median=float(np.nanmedian(R['side'])))
say('(b)', json.dumps(res['b']))
np.savez(os.path.join(out_dir, 'crop.npz'), **R)
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
print('STAGE1_DONE')
