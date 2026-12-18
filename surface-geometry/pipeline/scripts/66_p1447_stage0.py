"""Select points on w058 and w060, map them to the official surface and assign crops.
Usage: python -I 66_p1447_stage0.py
"""
import os, sys, json, glob, itertools, importlib.util
import numpy as np, tifffile
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
sp = importlib.util.spec_from_file_location('c', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
SEED = 20261228
PER = 750
S, STEP = 289, 144
SVB = 31 * 128 * 128
SEGS = {'w058': '20260928183143', 'w060': '20260928183144'}
VOL = 'PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0'
res = {}
P = dict(zyx=[], nrm_hf=[], nrm_b=[], cp=[], cls=[], block=[], seg=[], dist=[])
sv_keys = []
ct_need = set()
crops = {}

def tifxyz(pre):
    return C.Tifxyz(np.stack([tifffile.imread(pre + c + '.tif').astype(np.float64) for c in 'xyz']))
for si, (w, sid) in enumerate(SEGS.items()):
    lab = np.array(Image.open(D('data', 'p1447_hf', f'{w}__labels__inklabels.png')))[..., 0]
    msk = np.array(Image.open(D('data', 'p1447_hf', f'{w}__labels__mask.png')))[..., 0]
    Th = tifxyz(D('data', 'p1447_hf', f'{w}__tifxyz__'))
    Tb = tifxyz(D('data', 'p1447_bucket', f'PHerc1447__segments__{sid}-{w}__mesh__{sid}-on-20250521151220-8.64um.tifxyz__'))
    vb = np.argwhere(Tb.valid)
    V = Tb.X[:, Tb.valid].T
    tree = cKDTree(V)                     # bucket vertices (xyz) and grid idx
    rng = np.random.default_rng(SEED + si)
    stats = {}
    for cname, cand in (('ink', (lab > 127) & (msk > 0)), ('noink', (lab == 0) & (msk > 0))):
        rc = np.argwhere(cand)
        order = rng.permutation(len(rc))
        got = 0
        tried = 0
        far = 0
        badmesh = 0
        for o in order:
            if got >= PER:
                break
            r, c = rc[o]
            g = np.array([[r / 4.0], [c / 4.0]])
            tried += 1
            if not Th.ok_with_normal(g)[0]:
                badmesh += 1
                continue
            x = Th.pos(g)[0]
            nh = Th.normal(g)[0]
            _, vi = tree.query(x)
            gi = vb[vi]
            c0 = gi / 0.05 - 0.5                               # canvas guess (y, x)
            best = (1e9, None)
            for step, span in ((1.0, 40), (0.25, 1)):
                base = c0 if best[1] is None else best[1]
                o_ = np.arange(-span, span + 1e-9, step)
                OY, OX = np.meshgrid(o_, o_, indexing='ij')
                cc = np.stack([OY.ravel() + base[0], OX.ravel() + base[1]])
                gg = (cc + 0.5) * 0.05
                ok = Tb.ok(gg)
                if not ok.any():
                    break
                q = Tb.pos(gg[:, ok])
                d = np.linalg.norm(q - x, axis=1)
                k = np.argmin(d)
                if d[k] < best[0]:
                    best = (float(d[k]), cc[:, ok][:, k])
            if best[1] is None or best[0] > 2.0:
                far += 1
                continue
            gcp = ((best[1] + 0.5) * 0.05)[:, None]
            if not Tb.ok_with_normal(gcp)[0]:
                far += 1
                continue
            P['zyx'].append(x[::-1])
            P['nrm_hf'].append(nh[::-1])
            P['nrm_b'].append(Tb.normal(gcp)[0][::-1])
            P['cp'].append(best[1])
            P['cls'].append(cname == 'ink')
            P['block'].append(si * 100000 + (r // 256) * 100 + (c // 256))
            P['seg'].append(si)
            P['dist'].append(best[0])
            got += 1
        stats[cname] = dict(candidates=int(len(rc)), tried=tried, accepted=got, far_from_bucket_mesh=far, bad_hf_mesh=badmesh)
    res[w] = stats
    print(w, json.dumps(stats), flush=True)
    # render chunks around c' (+-384) of this segment
    za = json.load(open(glob.glob(D('data', 'p1447_bucket', f'*{sid}-{w}__surface-volumes__*__0__.zarray'))[0]))
    Hh, Ww = za['shape'][1:]
    svp = f'PHerc1447/segments/{sid}-{w}/surface-volumes/8.64um-1.2m-116keV-volume-20250521151220.zarr/0'
    need = set()
    for (y, x_) in np.array(P['cp'])[np.array(P['seg']) == si]:
        for a in range(max(0, int((y - 384) // 128)), min((Hh - 1) // 128, int((y + 384) // 128)) + 1):
            for b in range(max(0, int((x_ - 384) // 128)), min((Ww - 1) // 128, int((x_ + 384) // 128)) + 1):
                need.add((a, b))
    sv_keys += [svp + '/.zarray', svp[:-2] + '/.zattrs'] + ['%s/0/%d/%d' % (svp, a, b) for a, b in sorted(need)]
    res[w]['sv_chunks'] = len(need)
for k in P:
    P[k] = np.array(P[k])
# crops and CT chunks
kc = np.rint((P['zyx'] - STEP) / STEP).astype(int)
lo = kc * STEP
rel = P['zyx'] - lo
assert ((rel >= 70) & (rel <= 219)).all(), (rel.min(), rel.max())
uk = sorted({tuple(r) for r in lo})
pc = np.array([uk.index(tuple(r)) for r in lo])
for k in uk:
    ct_need |= {q for q in C.chunks_of_box(np.array(k), np.array(k) + S) if min(q) >= 0}
win = set()
for p in P['zyx']:
    sz = np.floor((p - 1.5) / 4).astype(np.int64) - 15
    win |= {q for q in C.chunks_of_box(4 * sz - 8, 4 * (sz + 32) + 8) if min(q) >= 0}
allct = ct_need | win
res['crops'] = dict(size=S, stride=STEP, n_crops=len(uk), points_per_crop_median=float(np.median(np.bincount(pc))))
res['downloads'] = dict(sv_chunks=int(sum(res[w]['sv_chunks'] for w in SEGS)), sv_bytes_max=int(sum(res[w]['sv_chunks'] for w in SEGS)) * SVB,
                        ct_chunks_crops=len(ct_need), ct_chunks_eval_windows=len(win), ct_chunks_union=len(allct), ct_bytes_max=len(allct) * 2097152,
                        ct_bytes_eval_windows_only=len(win) * 2097152)
res['A0'] = dict(dist_median=float(np.median(P['dist'])), dist_p90=float(np.percentile(P['dist'], 90)),
                 accepted_frac=float(sum(res[w][c]['accepted'] for w in SEGS for c in ('ink', 'noink')) / sum(res[w][c]['tried'] for w in SEGS for c in ('ink', 'noink'))))
# A1: published reader-v3 map at c'
ub = np.unique(P['block'])
mem = [np.nonzero(P['block'] == b)[0] for b in ub]
v = np.zeros(len(P['cls']))
for si, (w, sid) in enumerate(SEGS.items()):
    m = tifffile.imread(glob.glob(D('data', 'p1447_bucket', f'*{sid}-{w}__ink-detection__*reader-v3*.tif'))[0]).astype(np.float32)
    ii = np.nonzero(P['seg'] == si)[0]
    v[ii] = map_coordinates(m, P['cp'][ii].T, order=1)
y = P['cls']
rng = np.random.default_rng(SEED)
bs = []
for _ in range(2000):
    s_ = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
    bs.append(C.auc(v[s_][y[s_]], v[s_][~y[s_]]))
res['A1_reader_v3_published'] = dict(auc=C.auc(v[y], v[~y]), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                     by_segment={w: C.auc(v[(P['seg'] == si) & y], v[(P['seg'] == si) & ~y]) for si, w in enumerate(SEGS)}, n_blocks=int(len(ub)))
np.savez(D('data', 'p1447_points.npz'), **P, point_crop=pc)
json.dump(dict(rule='nearest centre of 289^3 lattice, stride 144, origin 0 (zyx)', crops=[[int(v) for v in k] for k in uk], point_crop=[int(v) for v in pc]), open(D('data', 'p1447_crops.json'), 'w'))
json.dump({'objects': [{'key': k, 'bytes': None} for k in sv_keys]}, open(D('data', 'p1447_sv_keys.json'), 'w'), indent=0)
json.dump({'objects': [{'key': '%s/%d/%d/%d' % ((VOL,) + q), 'bytes': None} for q in sorted(allct)]}, open(D('data', 'p1447_ct_keys.json'), 'w'), indent=0)
json.dump(res, open(D('results', 'p1447_stage0.json'), 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('crops', 'downloads', 'A0', 'A1_reader_v3_published')}))
