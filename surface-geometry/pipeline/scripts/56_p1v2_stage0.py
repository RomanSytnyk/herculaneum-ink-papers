"""Assign PHerc0841 points to cubes and list the required CT and surface files.
Usage: python -I 56_p1v2_stage0.py <points.npz> <plan.json> <a3.json> <mesh_dir:manifest> <meta_dir> <ct_spec> <out.json> <out_crops.json>
                                   <out_sv_keys.json> <out_ct_keys.json>
"""
import sys, os, io, glob, json, itertools, importlib.util
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

pts_npz, plan_json, a3_json, mesh_spec, meta_dir, ct_spec, out_json, out_crops, out_sv, out_ct = sys.argv[1:11]
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
SEG = 'PHerc0841/segments/20260220213127-w00'
MESH = SEG + '/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/'
SV0 = SEG + '/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/0'
SV_SHAPE = (28, 4220, 4760)
SV_CH = 128
SV_BYTES = 28 * 128 * 128
CT_BYTES = 128 ** 3
S, STEP = 266, 133
SEED, BOOT = 20261218, 2000
res = {}

Z = np.load(pts_npz)
cls = Z['cls'].astype(bool)
blk = Z['block']
N = len(cls)
p0 = 4.0 * Z['j_level2'] + 1.5
c = p0 * np.array([211 / 823, 238 / 928])                       # native canvas (y, x)
MAN = C.manifest([mesh_spec])
T = C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, MESH + k + '.tif'))).astype(np.float64) for k in 'xyz']))
g = ((c + 0.5) * 0.05).T
ok = T.ok(g)
Xm = np.full((N, 3), np.nan)
Xm[ok] = T.pos(g[:, ok])[:, ::-1]                    # zyx
plan = json.load(open(plan_json))
A = np.array(plan['A'])
corr = np.array(json.load(open(a3_json))['corr_xyz'])
nat = (Z['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr)[:, ::-1]


def boot_auc(v):
    ub = np.unique(blk)
    idx = [np.nonzero(blk == b)[0] for b in ub]
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        s = np.concatenate([idx[k] for k in rng.integers(0, len(ub), len(ub))])
        bs.append(C.auc(v[s][cls[s]], v[s][~cls[s]]))
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# A0: full-resolution published maps at c
for name in ('reader-v3', 'reader-v4'):
    f = glob.glob(os.path.join(meta_dir, f'*-{name}-tile384-stride192.tif'))[0]
    img = tifffile.imread(f).astype(np.float32)
    v = map_coordinates(img, c.T, order=1, mode='nearest')
    shifts = {}
    for dy in range(-8, 9, 2):
        for dx in range(-8, 9, 2):
            w = map_coordinates(img, (c + [dy, dx]).T, order=1, mode='nearest')
            shifts[f'{dy},{dx}'] = round(C.auc(w[cls], w[~cls]), 4)
    best = max(shifts, key=shifts.get)
    res[f'A0_{name}'] = dict(shape=list(img.shape), auc=C.auc(v[cls], v[~cls]), ci95=boot_auc(v), best_shift_px=best, auc_best=shifts[best],
                             ds8_reference=0.9135 if name == 'reader-v3' else 0.8947)
    print(name, json.dumps(res[f'A0_{name}']), flush=True)

# A1: mesh at c vs rev 2 + corr
d = np.linalg.norm(Xm[ok] - nat[ok], axis=1)
res['A1_mesh_vs_transform'] = dict(n_ok=int(ok.sum()), n_bad=int((~ok).sum()), median=float(np.median(d)), p90=float(np.percentile(d, 90)),
                                   max=float(d.max()))
print('A1', json.dumps(res['A1_mesh_vs_transform']), flush=True)

# crops: nearest-centre crop of the 266^3 / stride-133 lattice
P = np.where(ok[:, None], Xm, nat)
kc = np.rint((P - STEP) / STEP).astype(int)
lo = kc * STEP
rel = P - lo
assert ((rel >= 66) & (rel <= 200)).all(), (rel.min(), rel.max())
keys = [tuple(int(v) for v in r) for r in lo]
uk = sorted(set(keys))
per = np.array([keys.count(k) for k in uk])
res['crops'] = dict(size=S, stride=STEP, n_crops=len(uk), points_per_crop_median=float(np.median(per)), points_per_crop_max=int(per.max()),
                    crops_with_ink_and_noink=int(sum(1 for k in uk if len({bool(cls[i]) for i in range(N) if keys[i] == k}) == 2)))
json.dump(dict(rule='nearest centre of 266^3 lattice, stride 133, origin 0 (zyx)', crops=[list(k) for k in uk],
               point_crop=[uk.index(k) for k in keys], position_source=['mesh' if o else 'transform' for o in ok]), open(out_crops, 'w'))

# tile truncation by the crop (window 384 x 384 around c, sampled every 4 px; mesh at d = 0)
off = np.arange(-192, 192, 4)
DY, DX = np.meshgrid(off, off, indexing='ij')
DY = DY.ravel()
DX = DX.ravel()
R = np.maximum(abs(DY), abs(DX))
cov = np.zeros(N)
valid = np.zeros(N)
hmax = np.zeros(N)
for i in range(N):
    gg = ((c[i][:, None] + np.stack([DY, DX])) + 0.5) * 0.05
    v = T.ok(gg)
    inside = np.zeros(len(DY), bool)
    if v.any():
        q = T.pos(gg[:, v])[:, ::-1]
        inside[v] = ((q >= lo[i]) & (q < lo[i] + S)).all(1)
    valid[i] = v.mean()
    cov[i] = (v & inside).mean()
    bad = v & ~inside
    hmax[i] = R[bad].min() if bad.any() else 192
res['tile_truncation'] = dict(window_px=384, sample_step_px=4, valid_frac_median=float(np.median(valid)),
                              in_crop_frac_median=float(np.median(cov)), in_crop_frac_p10=float(np.percentile(cov, 10)),
                              in_crop_frac_p90=float(np.percentile(cov, 90)), half_side_median=float(np.median(hmax)),
                              frac_points_half_side_ge={str(h): float((hmax >= h).mean()) for h in (64, 96, 128, 192)})
print('tile', json.dumps(res['tile_truncation']), flush=True)
np.savez(os.path.join(os.path.dirname(out_crops), 'p1v2_tile_trunc.npz'), in_crop=cov, valid=valid, half_side=hmax)

# stage-1 downloads: render chunks covering c +- 384 (all 28 slices); also +- 192 for reference
def sv_chunks(r):
    out = set()
    for y, x in c:
        y0 = max(0, int((y - r) // SV_CH))
        y1 = min((SV_SHAPE[1] - 1) // SV_CH, int((y + r) // SV_CH))
        x0 = max(0, int((x - r) // SV_CH))
        x1 = min((SV_SHAPE[2] - 1) // SV_CH, int((x + r) // SV_CH))
        out |= set(itertools.product(range(y0, y1 + 1), range(x0, x1 + 1)))
    return out
sv384, sv192 = sv_chunks(384), sv_chunks(192)
json.dump({'objects': [{'key': SV0 + '/.zarray', 'bytes': None}] + [{'key': '%s/0/%d/%d' % (SV0, a, b), 'bytes': SV_BYTES} for a, b in sorted(sv384)]},
          open(out_sv, 'w'), indent=0)
res['stage1_render'] = dict(chunks_pm384=len(sv384), bytes_pm384=len(sv384) * SV_BYTES, chunks_pm192=len(sv192), bytes_pm192=len(sv192) * SV_BYTES,
                            all_level0_chunks=int(np.ceil(4220 / 128) * np.ceil(4760 / 128)))

# stage-2 downloads: native CT chunks covering the crops
CTM = C.manifest([ct_spec])
root = plan['nat_root']
need = set()
for k in uk:
    need |= {q for q in C.chunks_of_box(np.array(k), np.array(k) + S) if min(q) >= 0}
have = {q for q in need if ('%s/%d/%d/%d' % ((root,) + q)) in CTM}
miss = sorted(need - have)
json.dump({'objects': [{'key': '%s/%d/%d/%d' % ((root,) + q), 'bytes': None} for q in miss]}, open(out_ct, 'w'), indent=0)
res['stage2_ct'] = dict(chunks_needed=len(need), on_disk=len(have), missing=len(miss), missing_bytes_if_raw=len(miss) * CT_BYTES)
print(json.dumps({k: res[k] for k in ('crops', 'stage1_render', 'stage2_ct')}), flush=True)
json.dump(res, open(out_json, 'w'), indent=1)
