"""Measure the intensity difference between the two faces of a sheet.
Usage: python -I 29_p21_face_diff.py <plan_json> <points_npz> <a3_json> <out_json> <dir:manifest> [...]
"""
import sys, os, json, importlib.util
from collections import Counter
import numpy as np
from scipy.ndimage import map_coordinates

plan_json, pts_npz, a3_json, out_json = sys.argv[1:5]
specs = sys.argv[5:]
SEED = 20261217
BOOT = 2000
TW = 12
MINLEN = 3
NEAR = 2
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
plan = json.load(open(plan_json))
A = np.array(plan['A'], float)
corr = np.array(json.load(open(a3_json))['corr_xyz'], float)
root = plan['nat_root'].rstrip('/')
MAN = C.manifest(specs)
rd = C.ChunkReader(root, MAN, cache=400)
Pz = np.load(pts_npz)
cls = Pz['cls'].astype(int)
blk = Pz['block']
nat = Pz['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr                     # xyz
nv = Pz['normal_zyx'][:, ::-1] @ A[:, :3].T
nv /= np.linalg.norm(nv, axis=1, keepdims=True)
tt = np.arange(-TW, TW + 1, dtype=np.float64)
K = len(tt)
c0 = TW
prof = np.zeros((len(cls), K))
for i in range(len(cls)):
    pts = nat[i][None, :] + tt[:, None] * nv[i][None, :]                          # xyz
    zyx = pts[:, ::-1]
    lo = np.floor(zyx.min(0)).astype(int) - 1
    hi = np.ceil(zyx.max(0)).astype(int) + 2
    B = rd.block(lo, hi)
    prof[i] = map_coordinates(B.astype(np.float32), (zyx - lo).T, order=1, mode='nearest')
assert not rd.missing, sorted(rd.missing)[:5]


def otsu(x):
    h, _ = np.histogram(x, bins=256, range=(0, 256))
    p = h / max(h.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mt = mu[-1]
    return float(np.argmax((mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12))) + 0.5


Tb = {b: otsu(prof[blk == b].ravel()[prof[blk == b].ravel() > 0]) for b in np.unique(blk)}


def runs_of(D):
    e = np.diff(np.concatenate(([0], D.astype(np.int8), [0])))
    st = np.nonzero(e == 1)[0]
    en = np.nonzero(e == -1)[0] - 1
    return [(a, b) for a, b in zip(st, en) if b - a + 1 >= MINLEN]


def faces(p, a, b):
    ip = float(p[b - 1:b + 1].mean())
    im = float(p[a:a + 2].mean())
    m = float(p[a:b + 1].mean())
    return (ip - im) / m if m > 0 else np.nan, ip - im


rows = []
for i in range(len(cls)):
    p = prof[i]
    D = p > Tb[blk[i]]
    R = runs_of(D)
    r = dict(status='ok')
    own = [x for x in R if x[0] <= c0 <= x[1]]
    if not own:
        near = [x for x in R if (0 < x[0] - c0 <= NEAR) or (0 < c0 - x[1] <= NEAR)]
        own = [min(near, key=lambda x: min(abs(x[0] - c0), abs(x[1] - c0)))] if near else []
        if not own:
            r['status'] = 'no_band'
    if own:
        a, b = own[0]
        if a == 0 or b == K - 1:
            r['status'] = 'merged_edge'
        else:
            r['F'], r['raw'] = faces(p, a, b)
            r['thickness'] = int(b - a + 1)
            nxt = [x for x in R if x[0] > b and x[1] < K - 1]
            if nxt:
                r['F_next'] = faces(p, *nxt[0])[0]
    r['ct0'] = float(p[c0])
    rows.append(r)

ok = np.array([r['status'] == 'ok' for r in rows])


def boot_auc(vals, mask):
    v = np.array(vals, float)
    m = mask & np.isfinite(v)
    ub = np.unique(blk[m])
    rng = np.random.default_rng(SEED)
    est = C.auc(v[m & (cls == 1)], v[m & (cls == 0)])
    bs = []
    idx = {b: np.nonzero(m & (blk == b))[0] for b in ub}
    for _ in range(BOOT):
        sel = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        pos = v[sel][cls[sel] == 1]
        neg = v[sel][cls[sel] == 0]
        if len(pos) and len(neg):
            bs.append(C.auc(pos, neg))
    return dict(auc=float(est), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_ink=int((m & (cls == 1)).sum()),
                n_noink=int((m & (cls == 0)).sum()), n_blocks=int(len(ub)))


F = [r.get('F', np.nan) for r in rows]
raw = [r.get('raw', np.nan) for r in rows]
Fn = [r.get('F_next', np.nan) for r in rows]
ct0 = [r['ct0'] for r in rows]
main = boot_auc(F, ok)
lo_, hi_ = main['ci95']
eff = abs(main['auc'] - 0.5)
verdict = 'no signal' if lo_ <= 0.5 <= hi_ else ('signal' if eff >= 0.10 else 'weak signal')
ink = cls == 1
A1 = float(np.mean([r['status'] != 'no_band' for r, k in zip(rows, ink) if k]))
if A1 < 0.60:
    verdict = 'not interpreted (A1 failed): ' + verdict
out = dict(verdict=verdict, main_F=main, A1_ink_band_found=A1, status=dict(Counter('%s|%s' % ('ink' if c else 'no_ink', r['status']) for r, c in zip(rows, ink))),
           descriptive=dict(raw_diff=boot_auc(raw, ok), ct0_same_points=boot_auc(ct0, ok), ct0_all_points=boot_auc(ct0, np.ones(len(cls), bool)),
                            F_next_sheet=boot_auc(Fn, ok),
                            thickness_median={k: float(np.median([r['thickness'] for r, c in zip(rows, ink) if r['status'] == 'ok' and c == (k == 'ink')])) for k in ('ink', 'no_ink')}),
           corr_xyz=corr.tolist(), rows=rows)
json.dump(out, open(out_json, 'w'), indent=1, default=float)
print('RESULT', json.dumps({k: v for k, v in out.items() if k != 'rows'}, default=float))
