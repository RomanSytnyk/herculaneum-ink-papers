"""Run the post hoc shuffled-point control for the sheet-face analysis.
Usage: python -I 28b_p2b2_posthoc.py <points.json> <umbilicus.json> <cubes_json> <out_json> <dir:manifest> [...]
"""
import sys, os, json, itertools, importlib.util
from collections import Counter
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

pts_json, umb, cubes_json, out_json = sys.argv[1:5]
specs = sys.argv[5:]
SEED = 20261211
BOOT = 2000
T = 16
MINLEN = 3
NEAR = 1
CH = 128
PAD = T + 2
ROOT = 'PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0'
CORR = np.array([-0.5, -0.25, 0.75])                                                  # x, y, z
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
MAN = C.manifest(specs)
S = {tuple(int(v) for v in k[len(ROOT) + 1:].split('/')) for k, (d, o) in MAN.items() if k.startswith(ROOT + '/') and 'error' not in o}
A = np.array(json.load(open(cubes_json))['transforms']['PHerc0139']['A'], float)
J = json.load(open(pts_json))
pts = J['points']
cp = np.array([[c['x'], c['y'], c['z']] for c in json.load(open(umb))['control_points']], float)
U = cp @ A[:, :3].T + A[:, 3]
U = U[np.argsort(U[:, 2])]


def rule14b(c8):          # copied verbatim from interlayer/scripts/27j_zones_rule14b.py
    ma = int(np.argmax(c8))
    cand = [i for i in range(1, len(c8) - 1) if abs(i - ma) >= 4 and c8[i] > c8[i - 1] and c8[i] >= c8[i + 1]]
    if not cand:
        return None, True
    mb = max(cand, key=lambda i: c8[i])
    lo, hi = sorted((ma, mb))
    va = lo + int(np.argmin(c8[lo:hi + 1]))
    fail = bool(c8[va] >= 0.9 * min(c8[ma], c8[mb]) or va in (lo, hi))
    return 8 * va + 4, fail


tt = np.arange(-T, T + 1)
res = []
for p in pts:
    zt, yt, xt = p['zyx']
    x, y, z = A[:, :3] @ np.array([xt, yt, zt]) + A[:, 3] + CORR
    cx = np.interp(z, U[:, 2], U[:, 0])
    cy = np.interp(z, U[:, 2], U[:, 1])
    r = np.array([cx - x, cy - y])
    r /= np.linalg.norm(r)
    rs = np.array([cy - x, cx - y])
    rs /= np.linalg.norm(rs)
    d = dict(i=len(res), label=p['label'], sid=p['scribble_id'], cluster=p['cluster'], nat_zyx=[float(z), float(y), float(x)], status='ok')
    lo = np.floor(np.array([z - 2, y - PAD, x - PAD])).astype(int)
    hi = np.floor(np.array([z + 2, y + PAD, x + PAD])).astype(int)
    ks = list(itertools.product(*[range(lo[i] // CH, hi[i] // CH + 1) for i in range(3)]))
    if not all(k in S for k in ks):
        d['status'] = 'no_native_chunks'
        res.append(d)
        continue
    k0 = np.array(ks).min(0)
    k1 = np.array(ks).max(0)
    B = C.ChunkReader(ROOT, MAN, cache=64).block(k0 * CH, (k1 + 1) * CH)
    org = k0 * CH
    coords = np.stack([np.full(len(tt), z) - org[0], y + tt * r[1] - org[1], x + tt * r[0] - org[2]])
    assert np.all(coords >= 0) and np.all(coords <= (np.array(B.shape) - 1)[:, None]), 'profile outside block'
    prof = map_coordinates(B, coords, order=1, mode='nearest')
    c8 = np.bincount(B.ravel(), minlength=256).reshape(32, 8).sum(1)
    T0, fail = rule14b(c8)
    d.update(T0=T0, rule_fail=bool(fail), zero_frac=float((B == 0).mean()), ct0=float(prof[T]))
    zi = int(round(z - org[0]))
    yi = int(round(y - org[1]))
    xi = int(round(x - org[2]))
    h = 10
    sl = B[zi, yi - h:yi + h + 1, xi - h:xi + h + 1].astype(np.float32)
    g = gaussian_filter(sl, 1.0)
    gy, gx = np.gradient(g)
    Jxx = gaussian_filter(gx * gx, 2.0)[h, h]
    Jyy = gaussian_filter(gy * gy, 2.0)[h, h]
    Jxy = gaussian_filter(gx * gy, 2.0)[h, h]
    w, v = np.linalg.eigh(np.array([[Jxx, Jxy], [Jxy, Jyy]]))
    nrm = v[:, 1]
    rw = np.array([cx - y, cy - x])
    rw /= np.linalg.norm(rw)
    d['cos_wrongpoint'] = float(abs(nrm @ rw))
    d['cos_true'] = float(abs(nrm @ r))
    d['cos_swap'] = float(abs(nrm @ rs))
    d['coherence'] = float((w[1] - w[0]) / (w[1] + w[0] + 1e-9))
    if fail or T0 is None:
        d['status'] = 'rule_fail'
        res.append(d)
        continue
    D = prof > T0
    e = np.diff(np.concatenate(([0], D.astype(np.int8), [0])))
    st = np.nonzero(e == 1)[0]
    en = np.nonzero(e == -1)[0] - 1
    runs = [(a - T, b - T) for a, b in zip(st, en) if b - a + 1 >= MINLEN]
    own = [rn for rn in runs if rn[0] <= 0 <= rn[1]]
    d['in_dense'] = bool(D[T])
    if not own:
        near = [rn for rn in runs if (0 < rn[0] <= NEAR) or (-NEAR <= rn[1] < 0)]
        if not near:
            d['status'] = 'no_band'
            res.append(d)
            continue
        own = [min(near, key=lambda rn: min(abs(rn[0]), abs(rn[1])))]
        d['outside_band'] = True
    a, b = own[0]
    d.update(t_out=int(a), t_in=int(b), thickness=int(b - a + 1))
    if a == -T or b == T:
        d['status'] = 'merged_edge'
        res.append(d)
        continue
    if abs(b) == abs(a):
        d['status'] = 'tie'
        res.append(d)
        continue
    d['nearer_inner'] = bool(abs(b) < abs(a))
    d['rel_pos'] = float((0 - a) / (b - a))
    res.append(d)

par = {}
def find(u):
    while par.setdefault(u, u) != u:
        par[u] = par[par[u]]
        u = par[u]
    return u
for r in res:
    par[find(('c', r['cluster']))] = find(('s', r['sid']))
for r in res:
    r['boot'] = str(find(('c', r['cluster'])))
ok = [r for r in res if r['status'] == 'ok']
cl = sorted({r['boot'] for r in ok})
rng = np.random.default_rng(SEED)
byc = {c: [r for r in ok if r['boot'] == c] for c in cl}


def frac(rows, lab):
    v = [r['nearer_inner'] for r in rows if r['label'] == lab]
    return (np.mean(v) if v else np.nan), len(v)


est = {lab: frac(ok, lab) for lab in ('ink', 'no_ink')}
bs = {'ink': [], 'no_ink': [], 'diff': []}
for _ in range(BOOT):
    rows = [r for c in rng.choice(cl, len(cl)) for r in byc[c]]
    fi, _n = frac(rows, 'ink')
    fn, _n = frac(rows, 'no_ink')
    bs['ink'].append(fi)
    bs['no_ink'].append(fn)
    bs['diff'].append(fi - fn)
ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bs.items()}
have = [r for r in res if 'cos_true' in r]
anch = dict(cos_wrongpoint_median=float(np.median([r['cos_wrongpoint'] for r in have])), cos_true_median=float(np.median([r['cos_true'] for r in have])), cos_swap_median=float(np.median([r['cos_swap'] for r in have])),
            ink_ct0_gt_T0=float(np.mean([r['ct0'] > r['T0'] for r in res if r['label'] == 'ink' and r.get('T0') is not None])))
anch['b_pass'] = bool(anch['cos_true_median'] - anch['cos_swap_median'] >= 0.10)
anch['c_pass'] = bool(anch['ink_ct0_gt_T0'] >= 0.60)
fi, ni = est['ink']
if ni < 40:
    verdict = 'uninformative (ink n < 40)'
elif fi >= 0.60 and ci['ink'][0] > 0.50:
    verdict = 'H-B2 holds' + ('' if ci['diff'][0] > 0 else ' (consistent with, but not separable from, the labelling convention)')
elif fi <= 0.55:
    verdict = 'negative'
else:
    verdict = 'inconclusive'
if not anch['b_pass']:
    verdict = 'stop: anchor (b) failed; ' + verdict
summ = dict(verdict=verdict, status=dict(Counter('%s|%s' % (r['label'], r['status']) for r in res)),
            nearer_inner={k: dict(frac=float(v[0]), n=v[1], ci95=ci[k]) for k, v in est.items()},
            diff_ink_minus_noink=dict(diff=float(est['ink'][0] - est['no_ink'][0]), ci95=ci['diff']),
            rel_pos_quartiles={lab: [float(q) for q in np.percentile([r['rel_pos'] for r in ok if r['label'] == lab], [25, 50, 75])] for lab in ('ink', 'no_ink') if any(r['label'] == lab for r in ok)},
            thickness_median={lab: float(np.median([r['thickness'] for r in ok if r['label'] == lab])) for lab in ('ink', 'no_ink') if any(r['label'] == lab for r in ok)},
            n_boot_clusters=len(cl), anchors=anch)
json.dump(dict(summary=summ, rows=res), open(out_json, 'w'), indent=1, default=float)
print('RESULT', json.dumps(summ, default=float))
