"""Select labelled points for the sheet-face analysis without reading CT.
Usage: python -I 03_p2b_select.py <pyarrow_dir> <parquet> <umbilicus.json> <out_points.json> <out_keys.json>"""
import sys, json
import numpy as np
sys.path.insert(0, sys.argv[1])
import pyarrow.parquet as pq, pyarrow.compute as pc     # noqa: E402
parquet, umb, out_pts, out_keys = sys.argv[2:6]
SEED = 20261211
T = 40
CH = 128
SHAPE = (76953, 26511, 26511)
ROOT = 'PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0'
t = pq.read_table(parquet, filters=[('scroll', '=', 'PHerc0139')], columns=['scroll', 'scribble_id', 'label', 'grown', 'points_zyx'])
t = t.filter(pc.equal(t['scroll'], 'PHerc0139'))
allc = {}
for g in (False, True):
    tt = t.filter(pc.equal(t['grown'], g))
    vc = pc.value_counts(tt['label']).to_pylist()
    allc['grown' if g else 'seed'] = {d['values']: d['counts'] for d in vc}
print('PHerc0139 counts', allc)
t = t.filter(pc.equal(t['grown'], False))
ids = t['scribble_id'].to_pylist()
labs = t['label'].to_pylist()
pts = t['points_zyx'].to_pylist()
U = json.load(open(umb))
print('umbilicus metadata', {k: U['metadata'].get(k) for k in ('volume', 'annotated_level', 'voxelsize_um', 'total_points')})
cp = np.array([[c['x'], c['y'], c['z']] for c in U['control_points']], float)
cp = cp[np.argsort(cp[:, 2])]
print('umb ranges x', cp[:, 0].min(), cp[:, 0].max(), 'y', cp[:, 1].min(), cp[:, 1].max(), 'z', cp[:, 2].min(), cp[:, 2].max())
rows = []
for i, (sid, lab, p) in enumerate(zip(ids, labs, pts)):
    a = np.asarray(p, float)
    m = a[len(a) // 2]
    rows.append(dict(scribble_id=sid, label=lab, zyx=[float(v) for v in m], n_points=len(a)))
Z = np.array([r['zyx'] for r in rows])
print('seed rows', len(rows), 'zyx min', Z.min(0), 'max', Z.max(0))


def need(zyx):
    z, y, x = zyx
    cx = np.interp(z, cp[:, 2], cp[:, 0])
    cy = np.interp(z, cp[:, 2], cp[:, 1])
    r = np.array([cx - x, cy - y])
    R = np.linalg.norm(r)
    r /= R
    xs = x + np.array([-T, T]) * r[0]
    ys = y + np.array([-T, T]) * r[1]
    lo = [z - 1, min(ys) - 1, min(xs) - 1]
    hi = [z + 2, max(ys) + 2, max(xs) + 2]
    rng = [(int(max(0, np.floor(l)) // CH), int(min(s - 1, np.ceil(h)) // CH)) for l, h, s in zip(lo, hi, SHAPE)]
    keys = {(a, b, c) for a in range(rng[0][0], rng[0][1] + 1) for b in range(rng[1][0], rng[1][1] + 1) for c in range(rng[2][0], rng[2][1] + 1)}
    return keys, float(R), [float(r[0]), float(r[1])]


rng = np.random.default_rng(SEED)
have = set()
sel = []
for labset, cap in ((('ink',), 170), (('no_ink',), 270), (('verso', 'verso_fibre'), 280)):
    idx = [i for i, r in enumerate(rows) if r['label'] in labset]
    idx = [idx[j] for j in rng.permutation(len(idx))]
    for i in idx:
        k, R, rh = need(rows[i]['zyx'])
        if len(have | k) <= cap:
            have |= k
            sel.append(dict(rows[i], radius=R, rhat_xy=rh, chunks=sorted(k)))
    print(labset, 'candidates', len(idx), 'selected so far', len(sel), 'chunks', len(have))
P = np.array([s['zyx'] for s in sel])
# single-linkage clusters, 200 voxels
lab = -np.ones(len(sel), int)
c = 0
for i in range(len(sel)):
    if lab[i] >= 0:
        continue
    lab[i] = c
    st = [i]
    while st:
        j = st.pop()
        nb = np.nonzero((np.linalg.norm(P - P[j], axis=1) <= 200) & (lab < 0))[0]
        lab[nb] = c
        st.extend(nb.tolist())
    c += 1
for s, l in zip(sel, lab):
    s['cluster'] = int(l)
from collections import Counter
print('selected by label', Counter(s['label'] for s in sel), 'clusters', c, 'radius p5/50/95', np.percentile([s['radius'] for s in sel], [5, 50, 95]).round(0))
json.dump(dict(seed=SEED, volume=ROOT, counts=allc, points=sel), open(out_pts, 'w'), indent=0)
json.dump(dict(objects=[dict(key='%s/%d/%d/%d' % ((ROOT,) + k), bytes=None) for k in sorted(have)]), open(out_keys, 'w'))
