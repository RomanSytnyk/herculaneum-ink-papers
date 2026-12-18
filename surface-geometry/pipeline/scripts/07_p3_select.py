"""Choose registration cubes and sample points before reading CT.
Usage: python -I 07_p3_select.py <pyarrow_dir> <parquet> <index_json> <umb0139.json> <out_cubes> <out_points> <out_keys>"""
import sys, json
import numpy as np
sys.path.insert(0, sys.argv[1])
import pyarrow.parquet as pq, pyarrow.compute as pc     # noqa: E402
parquet, index, umb, out_cubes, out_points, out_keys = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
SEED = 20261212
rng = np.random.default_rng(SEED)
D = json.load(open(index))['samples']
SC = {'PHerc0139': dict(thin='20260102150214', nat='20250728140407', thin_root='PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0',
                        nat_root='PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0', thin_shape=(76953, 26511, 26511)),
      'PHerc0814': dict(thin='20260309142202', nat='20250804134230', thin_root='PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr/0',
                        nat_root='PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0', thin_shape=None)}
for s, c in SC.items():
    for tr in D[s]['sample']['properties']['volume_transforms']:
        if tr['from_volume_id'] == c['thin']:
            for x in tr['transforms']:
                if x['to_volume_id'] == c['nat']:
                    c['A'] = np.array(x['matrix'], float)
                    c['rev'] = x['revision']
    print(s, 'rev', c['rev'], 'scale', np.abs(np.linalg.det(c['A'][:, :3])) ** (1 / 3))
t = pq.read_table(parquet, filters=[('scroll', 'in', ['PHerc0139', 'PHerc0814'])], columns=['scroll', 'scribble_id', 'label', 'grown', 'points_zyx'])
t = t.filter(pc.equal(t['grown'], False))


def to_nat(c, zyx):                      # thin zyx -> native xyz
    p = np.atleast_2d(zyx)[:, ::-1]
    return p @ c['A'][:, :3].T + c['A'][:, 3]


def chunks(lo, hi, cs=128):
    lo = np.floor(lo).astype(int) // cs
    hi = np.ceil(hi).astype(int) // cs
    return {(a, b, cc) for a in range(lo[0], hi[0] + 1) for b in range(lo[1], hi[1] + 1) for cc in range(lo[2], hi[2] + 1)}


cubes = []
keys = set()
rows0139 = None
for s, c in SC.items():
    tt = t.filter(pc.equal(t['scroll'], s))
    ids = tt['scribble_id'].to_pylist()
    labs = tt['label'].to_pylist()
    pts = [np.asarray(p, float) for p in tt['points_zyx'].to_pylist()]
    if s == 'PHerc0139':
        rows0139 = (ids, labs, pts)
    order = rng.permutation(len(pts))
    got = []
    Ainv = np.linalg.inv(c['A'][:, :3])
    for i in order:
        mid = pts[i][len(pts[i]) // 2]
        cn = np.round(to_nat(c, mid)[0]).astype(int)          # native xyz centre
        if np.any(cn - 32 < 0) or any(np.linalg.norm(cn - g['centre_nat_xyz']) < 300 for g in got):
            continue
        # thin bbox of the 48^3 (+0.5 margin) native cube
        cor = np.array([[dx, dy, dz] for dx in (-25, 25) for dy in (-25, 25) for dz in (-25, 25)], float) + cn
        th = (cor - c['A'][:, 3]) @ Ainv.T                                                    # thin xyz
        tlo = th.min(0)[::-1] - 2
        thi = th.max(0)[::-1] + 2                                   # zyx
        kt = chunks(tlo, thi)
        kn = chunks((cn - 32)[::-1], (cn + 31)[::-1])
        got.append(dict(scroll=s, row=int(i), scribble_id=ids[i], label=labs[i], centre_thin_zyx=mid.tolist(), centre_nat_xyz=cn.tolist(),
                        thin_chunks=sorted(kt), nat_chunks=sorted(kn)))
        if len(got) == 4:
            break
    for g in got:
        keys |= {'%s/%d/%d/%d' % ((c['thin_root'],) + k) for k in g['thin_chunks']} | {'%s/%d/%d/%d' % ((c['nat_root'],) + k) for k in g['nat_chunks']}
        print(' cube', s, g['centre_nat_xyz'], 'thin chunks', len(g['thin_chunks']), 'native chunks', len(g['nat_chunks']))
    cubes += got
n_cube_keys = len(keys)
print('cube keys', n_cube_keys)
# stage 3 points (PHerc0139)
c = SC['PHerc0139']
ids, labs, pts = rows0139
U = json.load(open(umb))
cp = np.array([[q['x'], q['y'], q['z']] for q in U['control_points']], float)
cp = cp[np.argsort(cp[:, 2])]
have = set()
sel = []
for i in rng.permutation(len(pts)):
    if labs[i] not in ('ink', 'no_ink'):
        continue
    P = pts[i]
    qs = sorted({int(round(q * (len(P) - 1))) for q in (0.1, 0.3, 0.5, 0.7, 0.9)})
    tz = P[qs]
    nat = to_nat(c, tz)                                                                        # xyz
    k = set()
    for p in nat:
        k |= chunks((p - 12)[::-1], (p + 12)[::-1])
    if len(have | k) > 230:
        continue
    have |= k
    cen = np.stack([np.interp(tz[:, 0], cp[:, 2], cp[:, 0]), np.interp(tz[:, 0], cp[:, 2], cp[:, 1]), tz[:, 0]], 1)   # thin xyz of the centre at the point's z
    cen_nat = cen @ c['A'][:, :3].T + c['A'][:, 3]
    for a in range(len(qs)):
        sel.append(dict(row=int(i), scribble_id=ids[i], label=labs[i], thin_zyx=tz[a].tolist(), nat_xyz=nat[a].tolist(), centre_nat_xyz=cen_nat[a].tolist()))
from collections import Counter
print('stage3 points', len(sel), Counter(s_['label'] for s_ in sel), 'rows', len({s_['row'] for s_ in sel}), 'scribbles', len({s_['scribble_id'] for s_ in sel}), 'native chunks', len(have))
keys |= {'%s/%d/%d/%d' % ((c['nat_root'],) + k) for k in have}
print('total keys', len(keys), '=', len(keys) * 2, 'MB (upper bound; chunks already on disk are in other folders)')
json.dump(dict(seed=SEED, transforms={s: dict(A=SC[s]['A'].tolist(), rev=SC[s]['rev'], thin_root=SC[s]['thin_root'], nat_root=SC[s]['nat_root']) for s in SC}, cubes=cubes), open(out_cubes, 'w'), indent=0)
json.dump(dict(seed=SEED, points=sel, nat_root=c['nat_root']), open(out_points, 'w'), indent=0)
json.dump(dict(objects=[dict(key=k, bytes=None) for k in sorted(keys)]), open(out_keys, 'w'))
