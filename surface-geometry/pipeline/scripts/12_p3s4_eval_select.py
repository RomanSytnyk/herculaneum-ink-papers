"""Select PHerc0841 evaluation points and plan the registration and surface checks.
Usage: python -I 12_p3s4_eval_select.py <meta_dir:manifest[,manifest]> <index_json> <out_prefix> <have_dir:manifest> [...]
Writes <out_prefix>_points.npz, <out_prefix>_plan.json, <out_prefix>_fetch_keys.json, <out_prefix>_cubes.json."""
import sys, os, io, json, itertools, importlib.util
import numpy as np
import tifffile
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('p3s4c', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

meta_spec, index_json, out = sys.argv[1:4]
MAN = C.manifest([meta_spec])
HAVE = C.manifest(sys.argv[4:]) if len(sys.argv) > 4 else {}
SEED = 20261213
N_PER_CLASS = 1500
TILE = 128
MARGIN_SV = 24
D_SV = 20
SEG = 'PHerc0841/segments/20260220213127-w00'
LAB = SEG + '/ink-labels/2.403um-volume-20260319124803/20260918'
MESH = SEG + '/mesh/20260220213127-on-20260319124803-2.403um.tifxyz'
SV = SEG + '/surface-volumes/2.403um-0.22m-77keV-volume-20260319124803.zarr'
THIN_ROOT = 'PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/0'
NAT_ROOT = 'PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0'
THIN_SHAPE = np.array(json.loads(C.read_bytes(MAN, THIN_ROOT + '/.zarray'))['shape'])
NAT_SHAPE = np.array(json.loads(C.read_bytes(MAN, NAT_ROOT + '/.zarray'))['shape'])
CANVAS = (16460, 18560)

# transform (index rev 2, thin 20260319124803 -> native 20250821151531), axes (x, y, z)
D = json.load(open(index_json))['samples']['PHerc0841']['sample']['properties']['volume_transforms']
A = None
for tr in D:
    if tr['from_volume_id'] == '20260319124803':
        for x in tr['transforms']:
            if x['to_volume_id'] == '20250821151531' and x['revision'] == 2:
                A = np.array(x['matrix'], float)
                rev = x['revision']
assert A is not None and rev == 2

# labels, level 0, all three arrays on the same canvas
L0 = {}
for a in ('inklabels', 'supervision', 'validation'):
    zj = json.loads(C.read_bytes(MAN, f'{LAB}/{a}.zarr/0/zarr.json'))
    assert zj['shape'] == list(CANVAS), zj['shape']
    sh = zj['chunk_grid']['configuration']['chunk_shape']
    L0[a] = C.read_shard_v3(C.read_bytes(MAN, f'{LAB}/{a}.zarr/0/c/0/0'), tuple(sh))[:CANVAS[0], :CANVAS[1]] > 0
Hc, Wc = CANVAS[0] // 4, CANVAS[1] // 4                                       # level-2 grid 4115 x 4640
blk = lambda m: m[:Hc * 4, :Wc * 4].reshape(Hc, 4, Wc, 4)                  # noqa: E731
region = blk(L0['supervision'] & L0['validation']).all((1, 3))
ink_all = blk(L0['inklabels']).all((1, 3))
ink_none = ~blk(L0['inklabels']).any((1, 3))
X = np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, f'{MESH}/{c}.tif'))).astype(np.float64) for c in 'xyz'])   # sha-checked
T = C.Tifxyz(X)
assert X.shape[1:] == (823, 928) and abs(CANVAS[0] / 823 - 20) < 0.01 and abs(CANVAS[1] / 928 - 20) < 0.01, X.shape

cand = {}
counts = {}
for name, m in (('ink', region & ink_all), ('no_ink', region & ink_none)):
    jy, jx = np.nonzero(m)
    g = C.canvas_to_grid(np.stack([4 * jy + 1.5, 4 * jx + 1.5]))
    ok = T.ok_with_normal(g)
    xyz = np.full((len(jy), 3), np.nan)
    xyz[ok] = T.pos(g[:, ok])
    zyx = xyz[:, ::-1]
    nat = xyz @ A[:, :3].T + A[:, 3]
    ok &= np.all((zyx >= 80) & (zyx < THIN_SHAPE - 80), axis=1) & np.all((nat[:, ::-1] >= 24) & (nat[:, ::-1] < NAT_SHAPE - 24), axis=1)
    cand[name] = (jy[ok], jx[ok])
    counts[name] = dict(pixels=int(m.sum()), geometry_ok=int(ok.sum()))
print('candidates', json.dumps(counts))
counts['region_level2_px'] = int(region.sum())
counts['mixed_excluded'] = int((region & ~ink_all & ~ink_none).sum())

rng = np.random.default_rng(SEED)
J, CL = [], []
for name, lab in (('ink', 1), ('no_ink', 0)):
    jy, jx = cand[name]
    k = rng.choice(len(jy), min(N_PER_CLASS, len(jy)), replace=False)
    J.append(np.stack([jy[k], jx[k]], 1))
    CL.append(np.full(len(k), lab, np.int8))
J = np.concatenate(J)
CL = np.concatenate(CL)
g = C.canvas_to_grid(np.stack([4 * J[:, 0] + 1.5, 4 * J[:, 1] + 1.5]))
xyz = T.pos(g)
nrm = T.normal(g)
zyx = xyz[:, ::-1].copy()
nzyx = nrm[:, ::-1].copy()
nat_xyz = xyz @ A[:, :3].T + A[:, 3]
block_id = (J[:, 0] // TILE) * 1000 + (J[:, 1] // TILE)


def eval_box(p):                     # thin window of the point evaluation (as 32d): cells [sz, sz+31), CT block +- 8 voxels
    cp = np.floor((p - 1.5) / 4).astype(np.int64)
    sz = cp - 15
    return 4 * sz - 8, 4 * (sz + 32) + 8


corr0 = np.zeros(3)                  # correction is decided by anchor A3; +-1 native voxel of slack is added below
nat_eval = set()
for p in zyx:
    lo, hi = eval_box(p)
    nlo, nhi = C.native_box(A, corr0, lo, hi)
    nat_eval |= C.chunks_of_box(nlo - 2, nhi + 2)

# A3 cubes (stage-1 method, script 08): centres = native images of seeded eval points, pairwise >= 300 native voxels
order = rng.permutation(len(J))
cubes = []
Mi = np.linalg.inv(A[:, :3])
for i in order:
    cn = np.round(nat_xyz[i]).astype(int)
    if any(np.linalg.norm(cn - np.array(c['centre_nat_xyz'])) < 300 for c in cubes):
        continue
    nlo = (cn - 32)[::-1]
    nk = sorted(C.chunks_of_box(nlo, nlo + 64))
    cor = np.array(list(itertools.product(*[(cn[a] - 26, cn[a] + 26) for a in range(3)])), float)      # native xyz
    th = ((cor - A[:, 3]) @ Mi.T)[:, ::-1]
    tk = sorted(C.chunks_of_box(np.floor(th.min(0)).astype(int) - 2, np.ceil(th.max(0)).astype(int) + 3))
    cubes.append(dict(scroll='PHerc0841', point=int(i), centre_nat_xyz=cn.tolist(), nat_chunks=[list(k) for k in nk], thin_chunks=[list(k) for k in tk]))
    if len(cubes) == 3:
        break

# A4 SV tiles: seeded blocks with >= 20 eval points; render support = tile +- 24 level-2 px, offsets +-20 thin voxels along n
ub, cnt = np.unique(block_id, return_counts=True)
elig = ub[cnt >= 20]
tiles = []
nat_sv = set()
for b in rng.permutation(elig)[:3]:
    by, bx = int(b // 1000), int(b % 1000)
    jy, jx = np.meshgrid(np.arange(by * TILE - MARGIN_SV, (by + 1) * TILE + MARGIN_SV), np.arange(bx * TILE - MARGIN_SV, (bx + 1) * TILE + MARGIN_SV), indexing='ij')
    gg = C.canvas_to_grid(np.stack([4 * jy.ravel() + 1.5, 4 * jx.ravel() + 1.5]))
    ok = T.ok_with_normal(gg)
    P = T.pos(gg[:, ok])
    Nn = T.normal(gg[:, ok])
    for d in (-D_SV, 0, D_SV):
        q = (P + d * Nn) @ A[:, :3].T + A[:, 3]
        for qq in q[::7]:
            nat_sv |= C.chunks_of_box((np.floor(qq) - 2).astype(int)[::-1], (np.floor(qq) + 3).astype(int)[::-1])
    tiles.append(dict(block=[by, bx], sv_key=f'{SV}/2/0/{by}/{bx}', valid_frac=float(ok.mean())))

keys = []
def add(root, ks, nbytes):
    for k in sorted(ks):
        key = '%s/%d/%d/%d' % ((root,) + tuple(int(v) for v in k))
        if key not in HAVE:
            keys.append(dict(key=key, bytes=nbytes))
nat_all = nat_eval | nat_sv | {tuple(k) for c in cubes for k in c['nat_chunks']}
add(NAT_ROOT, nat_all, 2097152)
add(THIN_ROOT, {tuple(k) for c in cubes for k in c['thin_chunks']}, 2097152)
for t in tiles:
    if t['sv_key'] not in HAVE:
        keys.append(dict(key=t['sv_key'], bytes=109 * 128 * 128))
seen = set()
keys = [k for k in keys if not (k['key'] in seen or seen.add(k['key']))]

np.savez_compressed(out + '_points.npz', j_level2=J, cls=CL, thin_zyx=zyx, normal_zyx=nzyx, nat_xyz=nat_xyz, block=block_id)
summary = dict(seed=SEED, counts=counts, n_points=int(len(J)), n_ink=int(CL.sum()), n_noink=int((CL == 0).sum()), n_blocks=int(len(ub)),
               native_chunks_eval=len(nat_eval), native_chunks_sv=len(nat_sv), native_chunks_total=len(nat_all),
               thin_chunks_cubes=len({tuple(k) for c in cubes for k in c['thin_chunks']}), fetch_objects=len(keys),
               fetch_gb=round(sum(k['bytes'] for k in keys) / 1e9, 3), thin_z_range=[float(zyx[:, 0].min()), float(zyx[:, 0].max())])
json.dump(dict(summary=summary, A=A.tolist(), rev=rev, thin_root=THIN_ROOT, nat_root=NAT_ROOT, thin_shape=THIN_SHAPE.tolist(), nat_shape=NAT_SHAPE.tolist(),
               tiles=tiles, sv_root=SV, canvas=list(CANVAS)), open(out + '_plan.json', 'w'), indent=1)
json.dump(dict(seed=SEED, transforms={'PHerc0841': dict(A=A.tolist(), rev=rev, thin_root=THIN_ROOT, nat_root=NAT_ROOT)}, cubes=cubes), open(out + '_cubes.json', 'w'), indent=0)
json.dump(dict(objects=keys), open(out + '_fetch_keys.json', 'w'))
print(json.dumps(summary))
