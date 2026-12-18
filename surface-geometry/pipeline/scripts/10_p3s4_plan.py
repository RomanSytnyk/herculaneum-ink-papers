"""Select PHerc0139 seed scribbles and plan a local training volume.
Usage: python -I 10_p3s4_plan.py <pyarrow_dir> <parquet> <cubes.json> <stage12.json> <out_plan.json> <out_labels.parquet> <out_fetch_keys.json> <manifest> [...]"""
import sys, json, itertools
import numpy as np
sys.path.insert(0, sys.argv[1])
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc     # noqa: E402
parquet, cubes_json, s12_json, out_plan, out_labels, out_fetch = sys.argv[2:8]
have = set()
for m in sys.argv[8:]:
    have |= {o['key'] for o in json.load(open(m))['objects'] if 'error' not in o}
SEED = 20261213
MAX_THIN = 5000
MAX_INK_PHASE = 4000
REACH = 192
SHAPE = [76953, 26511, 26511]
S = 'PHerc0139'
tf = json.load(open(cubes_json))['transforms'][S]
A = np.array(tf['A'])
sh = np.array(json.load(open(s12_json))['summary']['median_shift_zyx'][S])
corr = sh[::-1] if np.any(np.abs(sh) > 0.5) else np.zeros(3)
t = pq.read_table(parquet, filters=[('scroll', '=', S)])
t = t.filter(pc.and_(pc.equal(t['scroll'], S), pc.equal(t['grown'], False)))
labs = t['label'].to_pylist()
pts = [np.asarray(p, float) for p in t['points_zyx'].to_pylist()]
n = len(pts)
mid = np.array([p[len(p) // 2] for p in pts])
par = list(range(n))
def find(u):
    while par[u] != u:
        par[u] = par[par[u]]
        u = par[u]
    return u
for i in range(n):
    for j in np.nonzero(np.linalg.norm(mid[i + 1:] - mid[i], axis=1) <= 200)[0]:
        par[find(i)] = find(i + 1 + int(j))
reg = np.array([find(i) for i in range(n)])


def thin_chunks(rows):
    k = set()
    for i in rows:
        lo = np.maximum(pts[i].min(0) - REACH, 0).astype(int) // 128
        hi = np.minimum(pts[i].max(0) + REACH, np.array(SHAPE) - 1).astype(int) // 128
        k |= set(itertools.product(*[range(lo[a], hi[a] + 1) for a in range(3)]))
    return k


regions = [(int(r), np.nonzero(reg == r)[0]) for r in np.unique(reg)]
# rule (fixed before any CT is read): regions with ink first, by ink rows per new thin chunk (descending, ties by id); greedy under
# the budget; then every remaining row whose chunks are already covered is added for free (mostly no_ink).
chosen = []
K = set()
left = [(r, rows) for r, rows in regions if any(labs[i] == 'ink' for i in rows)]
while left:
    sc = []
    for r, rows in left:
        k = thin_chunks(rows)
        newc = len(k - K)
        if len(K | k) <= MAX_INK_PHASE:
            sc.append((-(sum(labs[i] == 'ink' for i in rows) / max(newc, 1)), r, rows, k))
    if not sc:
        break
    sc.sort(key=lambda x: (x[0], x[1]))
    _, r, rows, k = sc[0]
    K |= k
    chosen.append((r, rows))
    left = [x for x in left if x[0] != r]
# second phase: regions without ink, by rows per new thin chunk, up to the full budget
left = [(r, rows) for r, rows in regions if not any(labs[i] == 'ink' for i in rows)]
while left:
    sc = [(-(len(rows) / max(len(thin_chunks(rows) - K), 1)), r, rows, thin_chunks(rows)) for r, rows in left if len(K | thin_chunks(rows)) <= MAX_THIN]
    if not sc:
        break
    sc.sort(key=lambda x: (x[0], x[1]))
    _, r, rows, k = sc[0]
    K |= k
    chosen.append((r, rows))
    left = [x for x in left if x[0] != r]
got = {i for _, rows in chosen for i in rows}
free = [i for i in range(n) if i not in got and thin_chunks([i]) <= K]
chosen.append((-1, np.array(free, int)))
rows_sel = np.sort(np.concatenate([rows for _, rows in chosen]).astype(int))
from collections import Counter
print('regions', len(regions), 'chosen', len(chosen), 'rows', len(rows_sel), Counter(labs[i] for i in rows_sel), 'thin chunks', len(K), '=', round(len(K) * 2.097 / 1000, 2), 'GB local')
nat = set()
for k in K:
    lo = np.array(k) * 128
    cor = np.array(list(itertools.product(*[(lo[i], lo[i] + 127) for i in range(3)])), float)[:, ::-1]
    q = cor @ A[:, :3].T + A[:, 3] + corr
    a = (np.floor(q.min(0)).astype(int) - 1)[::-1] // 128
    b = (np.ceil(q.max(0)).astype(int) + 1)[::-1] // 128
    nat |= set(itertools.product(*[range(a[i], b[i] + 1) for i in range(3)]))
keys = ['%s/%d/%d/%d' % ((tf['nat_root'],) + k) for k in sorted(nat)]
new = [k for k in keys if k not in have]
print('native chunks needed', len(keys), 'on disk', len(keys) - len(new), 'to download', len(new), '=', round(len(new) * 2.097 / 1000, 2), 'GB')
pq.write_table(t.take(pa.array(rows_sel)), out_labels)
json.dump(dict(objects=[dict(key=k, bytes=2097152) for k in new]), open(out_fetch, 'w'))
json.dump(dict(seed=SEED, scrolls={S: dict(A=tf['A'], corr_xyz=corr.tolist(), nat_root=tf['nat_root'], thin_root=tf['thin_root'], thin_shape=SHAPE,
                                          thin_chunks=[list(map(int, k)) for k in sorted(K)], anchor_chunks=[], n_rows=int(len(rows_sel)),
                                          label_counts=dict(Counter(labs[i] for i in rows_sel)))}), open(out_plan, 'w'))
