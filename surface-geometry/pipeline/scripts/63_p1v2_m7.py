"""Sample m7 profiles at 3,000 PHerc0841 points using only the CT inside each cube.
Usage: python -I 63_p1v2_m7.py <out_dir> [--device mps|cpu] [--patch 128] [--limit N] [--bench]
"""
import sys, os, io, json, time, itertools, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
sys.path.insert(0, D('thirdparty_m7', 'src', 'dna_v0.4.4'))
import torch
from scipy.ndimage import map_coordinates, gaussian_filter
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)

out_dir = sys.argv[1]
os.makedirs(os.path.join(out_dir, 'P'), exist_ok=True)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
DEV = arg('--device', 'cpu')
PATCH = int(arg('--patch', 128))
LIMIT = int(arg('--limit', 0)) or None
BENCH = '--bench' in sys.argv
S = 266
TT = np.arange(-16, 16.01, 0.5)
SEED, BOOT = 20261225, 2000
log = open(os.path.join(out_dir, 'run.log'), 'a')
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()

# ---------------- model ----------------
plans = json.load(open(D('thirdparty_m7', 'files', 'plans.json')))
cfg = plans['configurations']['3d_fullres']
ak = dict(cfg['architecture']['arch_kwargs'])
ak.update(conv_op=torch.nn.Conv3d, norm_op=torch.nn.InstanceNorm3d, dropout_op=None, nonlin=torch.nn.LeakyReLU)
net = ResidualEncoderUNet(input_channels=1, num_classes=2, deep_supervision=False, **ak)
from numpy._core.multiarray import scalar as _npscalar
SAFE = [_npscalar, np.dtype] + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith('DType')]
with torch.serialization.safe_globals(SAFE):
    ck = torch.load(D('thirdparty_m7', 'files', 'fold_0__checkpoint_best.pth'), map_location='cpu', weights_only=True)
net.load_state_dict(ck['network_weights'], strict=True)
del ck
dev = torch.device(DEV)
net = net.to(dev).eval()
FG = plans['foreground_intensity_properties_per_channel']['0']
LO, HI, MU, SD = FG['percentile_00_5'], FG['percentile_99_5'], FG['mean'], FG['std']
say('model ok', 'patch', PATCH, 'norm', LO, HI, round(MU, 4), round(SD, 4))


def steps(size, tile, step=0.5):                    # nnU-Net compute_steps_for_sliding_window (1D)
    n = int(np.ceil((size - tile) / (tile * step))) + 1
    if n == 1:
        return [0]
    a = (size - tile) / (n - 1)
    return [int(np.round(a * i)) for i in range(n)]
def gaussian(tile, sigma_scale=1 / 8, value_scaling_factor=10):
    t = np.zeros((tile,) * 3, np.float32)
    c = tile // 2
    t[c, c, c] = 1
    g = gaussian_filter(t, [tile * sigma_scale] * 3, 0, mode='constant', cval=0)
    g = g / g.max() * value_scaling_factor
    g[g == 0] = g[g != 0].min()
    return g.astype(np.float32)
GW = gaussian(PATCH)
def predict(x):                                      # x: (S,S,S) float32 normalized -> surface prob (S,S,S)
    acc = np.zeros((2,) + x.shape, np.float32)
    wsum = np.zeros(x.shape, np.float32)
    for z0 in steps(x.shape[0], PATCH):
        for y0 in steps(x.shape[1], PATCH):
            for x0 in steps(x.shape[2], PATCH):
                t = torch.from_numpy(np.ascontiguousarray(x[z0:z0 + PATCH, y0:y0 + PATCH, x0:x0 + PATCH]))[None, None].to(dev)
                with torch.inference_mode():
                    lg = net(t)[0].float().cpu().numpy()
                sl = (slice(z0, z0 + PATCH), slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
                acc[(slice(None),) + sl] += lg * GW
                wsum[sl] += GW
    lg = acc / wsum
    e = np.exp(lg - lg.max(0))
    return (e[1] / e.sum(0)).astype(np.float32)

if BENCH:
    x = np.random.default_rng(0).normal(size=(PATCH,) * 3).astype(np.float32)
    for r in range(3):
        t0 = time.time()
        t = torch.from_numpy(x)[None, None].to(dev)
        with torch.inference_mode():
            y = net(t)
            _ = y[0, 0, 0, 0, 0].item()
        say('bench patch', PATCH, r, round(time.time() - t0, 2), 's', 'drv GB', round(torch.mps.driver_allocated_memory() / 1e9, 2) if DEV == 'mps' else '')
    sys.exit(0)

# ---------------- data ----------------
plan = json.load(open(D('data', 'p3s4_eval_plan.json')))
A = np.array(plan['A'])
corr = np.array(json.load(open(D('results', 'p3s4_anchor_a3.json')))['corr_xyz'])
Z = np.load(D('data', 'p3s4_eval_points.npz'))
cls = Z['cls'].astype(bool)
blk = Z['block']
N = len(cls)
nat = (Z['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr)[:, ::-1]
MESH = 'PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/'
import tifffile
MM = C.manifest([D('data', 'p1_mesh') + ':' + D('data', 'p1_mesh_manifest.json')])
T = C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MM, MESH + k + '.tif'))).astype(np.float64) for k in 'xyz']))
cp = np.load(D('data', 'p1v2_canvas_fix.npz'))['cprime']
g = ((cp + 0.5) * 0.05).T
okn = T.ok_with_normal(g)
NRM = np.full((N, 3), np.nan)
NRM[okn] = T.normal(g[:, okn])[:, ::-1]                   # zyx
crops = json.load(open(D('data', 'p1v2_crops.json')))
CL = [tuple(c) for c in crops['crops']]
PC = np.array(crops['point_crop'])
rd = C.ChunkReader(plan['nat_root'], C.manifest([D('data', 'p9_eval_ct') + ':' + D('data', 'p3s4_eval_ct_manifest.json') + ',' + D('data', 'p9_evalx_manifest.json'),
                                                 D('data', 'p1v2_ct') + ':' + D('data', 'p1v2_ct_manifest.json')]), cache=120)
M7 = 'PHerc0841/representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0'
M7M = C.manifest([D('data', 'p1t') + ':' + D('data', 'p1t_manifest.json')])
from numcodecs import get_codec
za = json.loads(C.read_bytes(M7M, M7 + '/.zarray'))
dec = get_codec(za['compressor']) if za['compressor'] else None
def m7chunk(c):
    key = '%s/%d/%d/%d' % ((M7,) + c)
    ent = M7M.get(key)
    if ent is None or 'error' in ent[1]:
        return None
    b = C.read_bytes(M7M, key)
    b = dec.decode(b) if dec else b
    return np.frombuffer(b, np.uint8).reshape(192, 192, 192)

prof_f = os.path.join(out_dir, 'profiles.npz')
if os.path.exists(prof_f):
    z = np.load(prof_f)
    PR = z['prof']
    ZF = z['zero_frac']
    DI = z['dice']
    done = set(z['done_crops'].tolist())
else:
    PR = np.full((N, len(TT)), np.nan, np.float32)
    ZF = np.full(len(CL), np.nan)
    DI = np.full((len(CL), 3), np.nan)
    done = set()
order = list(range(len(CL)))[:LIMIT] if LIMIT else list(range(len(CL)))
t0 = time.time()
for n_done, k in enumerate(order):
    if k in done:
        continue
    lo = np.array(CL[k])
    raw = rd.block(lo, lo + S)
    ZF[k] = float((raw == 0).mean())
    x = (np.clip(raw.astype(np.float32), LO, HI) - MU) / SD
    P = predict(x)
    np.savez_compressed(os.path.join(out_dir, 'P', f'crop_{k:03d}.npz'), P=np.round(P * 255).astype(np.uint8), lo=lo)
    for i in np.nonzero(PC == k)[0]:
        if okn[i]:
            q = nat[i][None, :] + TT[:, None] * NRM[i][None, :] - lo
            PR[i] = map_coordinates(P, q.T, order=1, mode='nearest')
    m = np.zeros((S,) * 3, np.uint8)
    have = np.zeros((S,) * 3, bool)       # anchor A1: bucket m7 mask where available
    for c in itertools.product(*[range(lo[j] // 192, (lo[j] + S - 1) // 192 + 1) for j in range(3)]):
        a = m7chunk(c)
        if a is None:
            continue
        g0 = np.maximum(lo, np.array(c) * 192)
        g1 = np.minimum(lo + S, (np.array(c) + 1) * 192)
        sl = tuple(slice(g0[j] - lo[j], g1[j] - lo[j]) for j in range(3))
        m[sl] = a[tuple(slice(g0[j] - c[j] * 192, g1[j] - c[j] * 192) for j in range(3))]
        have[sl] = True
    inner = np.zeros((S,) * 3, bool)
    inner[32:-32, 32:-32, 32:-32] = True
    sel = have & inner
    if sel.sum() > 1e5:
        a_, b_ = (P >= 0.2)[sel], (m > 0)[sel]
        DI[k] = (2 * (a_ & b_).sum() / max(1, a_.sum() + b_.sum()), sel.sum(), b_.mean())
    done.add(k)
    np.savez(prof_f, prof=PR, zero_frac=ZF, dice=DI, done_crops=np.array(sorted(done)))
    say('crop', n_done + 1, '/', len(order), 'k', k, round(time.time() - t0, 1), 's', 'dice', None if np.isnan(DI[k][0]) else round(float(DI[k][0]), 3))

# ---------------- metric ----------------
dd = np.full(N, np.nan)
for i in range(N):
    p = PR[i]
    if np.isnan(p).any():
        continue
    pk = [j for j in range(1, len(TT) - 1) if p[j] >= 0.5 and p[j] >= p[j - 1] and p[j] >= p[j + 1]]
    if pk:
        dd[i] = TT[min(pk, key=lambda j: abs(TT[j]))]
valid = ~np.isnan(PR).any(1)
ub = np.unique(blk[valid])
mem = [np.nonzero((blk == b) & valid)[0] for b in ub]
def frac(th, idx=None):
    v = np.abs(dd) <= th
    v = np.where(np.isnan(dd), False, v)
    f = float(v[valid].mean())
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([mem[j] for j in rng.integers(0, len(ub), len(ub))])
        bs.append(v[s].mean())
    return f, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res = dict(n_valid=int(valid.sum()), not_found=float(np.isnan(dd[valid]).mean()))
for th in (2, 4, 8):
    res[f'le{th}'] = frac(th)
for nm, msk in (('ink', cls), ('noink', ~cls)):
    v = (np.abs(dd) <= 4) & ~np.isnan(dd)
    res[f'le4_{nm}'] = float(v[valid & msk].mean())
res['median_abs_d'] = float(np.nanmedian(np.abs(dd[valid])))
res['signed_median_d'] = float(np.nanmedian(dd[valid]))
dv = DI[~np.isnan(DI[:, 0])]
res['A1_dice'] = dict(n_crops=int(len(dv)), median=float(np.median(dv[:, 0])) if len(dv) else None,
                                                    weighted=float((dv[:, 0] * dv[:, 1]).sum() / dv[:, 1].sum()) if len(dv) else None)
res['A2_zero_frac_median'] = float(np.nanmedian(ZF))
f4 = res['le4'][0]
res['decision'] = 'go' if f4 >= 0.80 else ('partial' if f4 >= 0.60 else 'stop')
np.save(os.path.join(out_dir, 'd.npy'), dd)
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
say(json.dumps(res))
print('STAGE2A_DONE')
