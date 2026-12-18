"""Estimate sheet orientation from fibre texture on either side of the sheet.
Usage: python -I 24_p5_fiber_side.py synth <out_json>
       python -I 24_p5_fiber_side.py run <crops_json> <out_json> <dir:manifest> [<dir:manifest> ...]
"""
import sys, os, json, time, importlib.util
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy import stats

SEED = 20261216
BOOT = 2000
MIN_SAMPLES = 5000
mode = sys.argv[1] if __name__ == '__main__' else None


def estimate_N(V, lo=16, hi=240, step=4):
    """Same code path as estimate() in 20_p4_curvature.py up to the crop normal N (zyx)."""
    g = [gaussian_filter(V, 1.0, order=tuple(int(i == a) for i in range(3))) for a in range(3)]
    idx = np.arange(lo, hi, step)
    sl = np.ix_(idx, idx, idx)
    n = idx.size ** 3
    J = np.empty((n, 3, 3), np.float64)
    for a in range(3):
        for b in range(a, 3):
            J[:, a, b] = J[:, b, a] = gaussian_filter(g[a] * g[b], 3.0)[sl].ravel()
    del g
    w, v = np.linalg.eigh(J)
    l1, l2 = w[:, 2], w[:, 1]
    e1 = v[:, :, 2]
    tr = w.sum(1)
    coh = (l1 - l2) / np.maximum(l1 + l2, 1e-12)
    m = (tr >= np.percentile(tr, 75)) & (coh >= 0.5)
    E = e1[m]
    return np.linalg.eigh(E.T @ E)[1][:, 2]


def otsu(x):
    h, _ = np.histogram(x, bins=256, range=(0, 256))
    p = h / max(h.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mt = mu[-1]
    sb = (mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(np.argmax(sb)) + 0.5


def side_feature(V):
    V = V.astype(np.float32, copy=False)
    N = estimate_N(V)
    zax = np.array([1.0, 0.0, 0.0])
    nz = float(abs(N @ zax))
    out = dict(N_zyx=N.tolist(), abs_N_z=nz)
    if nz > 0.9:
        out['excluded'] = '|N.z| > 0.9'
        return out
    e1 = zax - (zax @ N) * N
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(N, e1)
    g = [gaussian_filter(V, 1.0, order=tuple(int(i == a) for i in range(3))) for a in range(3)]
    a1 = (g[0] * e1[0] + g[1] * e1[1] + g[2] * e1[2]) ** 2
    a2 = (g[0] * e2[0] + g[1] * e2[1] + g[2] * e2[2]) ** 2
    del g
    Vs = gaussian_filter(V, 1.0)
    t = otsu(Vs[V > 0])
    dense = (Vs > t).astype(np.float32)
    del Vs
    u = np.arange(-90, 91, dtype=np.float64)
    vw = np.arange(-60, 61, 2, dtype=np.float64)
    c = np.full(3, (V.shape[0] - 1) / 2.0)
    P = (c[None, None, None, :] + u[:, None, None, None] * N + vw[None, :, None, None] * e1 + vw[None, None, :, None] * e2).reshape(-1, 3).T
    D = map_coordinates(dense, P, order=1, mode='nearest').reshape(len(u), -1) > 0.5
    S1 = map_coordinates(a1, P, order=1, mode='nearest').reshape(len(u), -1)
    S2 = map_coordinates(a2, P, order=1, mode='nearest').reshape(len(u), -1)
    del a1, a2, dense
    acc = {'m': [0.0, 0.0, 0], 'p': [0.0, 0.0, 0]}
    n_runs = 0
    ii = np.arange(len(u))
    for col in range(D.shape[1]):
        d = D[:, col].astype(np.int8)
        edges = np.diff(np.concatenate([[0], d, [0]]))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0] - 1
        for a, b in zip(starts, ends):
            if b - a + 1 < 10:
                continue
            n_runs += 1
            m = (a + b) / 2.0
            for side, sel in (('m', (ii >= a + 3) & (ii <= m - 1)), ('p', (ii >= m + 1) & (ii <= b - 3))):
                acc[side][0] += float(S1[sel, col].sum())
                acc[side][1] += float(S2[sel, col].sum())
                acc[side][2] += int(sel.sum())
    H = {s: (v[0] - v[1]) / (v[0] + v[1]) if (v[0] + v[1]) > 0 else float('nan') for s, v in acc.items()}
    out.update(otsu=t, n_runs=n_runs, n_minus=acc['m'][2], n_plus=acc['p'][2], H_minus=H['m'], H_plus=H['p'],
               pred_recto_plusN=bool(H['p'] > H['m']))
    if min(acc['m'][2], acc['p'][2]) < MIN_SAMPLES:
        out['excluded'] = 'fewer than %d samples on a side' % MIN_SAMPLES
    return out


def cp_ci(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


if mode == 'synth':
    out_json = sys.argv[2]
    rng = np.random.default_rng(SEED)
    Sz = 256
    c = np.full(3, (Sz - 1) / 2.0)
    rep = []
    for case in range(10):
        null = case >= 8
        r = 1 if case % 2 == 0 else -1
        while True:
            Nt = rng.normal(size=3)
            Nt /= np.linalg.norm(Nt)
            if abs(Nt[0]) <= 0.5:
                break
        e1 = np.array([1.0, 0, 0]) - Nt[0] * Nt
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(Nt, e1)
        off = rng.uniform(0, 24)
        V = np.empty((Sz, Sz, Sz), np.float32)
        yy, xx = np.meshgrid(np.arange(Sz), np.arange(Sz), indexing='ij')
        for z in range(Sz):
            X = np.stack([np.full(yy.shape, z), yy, xx], -1).astype(np.float64) - c
            q = np.mod(X @ Nt + off, 24)
            sheet = q < 12
            plus = q >= 6
            hz = 120 + 15 * np.sin(2 * np.pi * (X @ e1) / 8)
            vt = 120 + 15 * np.sin(2 * np.pi * (X @ e2) / 8)
            recto_half = plus if r == 1 else ~plus
            val = np.where(recto_half, hz, vt) if not null else np.full(yy.shape, 120.0)
            V[z] = np.where(sheet, val, 40)
        V = gaussian_filter(V, 0.8) + rng.normal(0, 15, V.shape).astype(np.float32)
        V = np.clip(V, 1, 255)
        t0 = time.time()
        e = side_feature(V)
        del V
        Ne = np.array(e['N_zyx'])
        e.update(case=case, null=null, recto_sign=r, seconds=round(time.time() - t0, 1))
        if not null:
            e['truth_recto_plusN'] = bool((r * Nt) @ Ne > 0)
            e['ok'] = e['pred_recto_plusN'] == e['truth_recto_plusN']
        rep.append(e)
        print(json.dumps({k: e.get(k) for k in ('case', 'null', 'H_minus', 'H_plus', 'ok', 'excluded', 'seconds')}), flush=True)
    ok = sum(e.get('ok', False) for e in rep if not e['null'])
    nulld = [abs(e['H_plus'] - e['H_minus']) for e in rep if e['null']]
    summ = dict(sides_ok=ok, n=8, null_abs_diff=nulld, A1_pass=bool(ok == 8 and all(d < 0.05 for d in nulld)))
    json.dump(dict(summary=summ, cases=rep), open(out_json, 'w'), indent=1)
    print('A1', json.dumps(summ))

elif mode == 'run':
    crops_json, out_json = sys.argv[2:4]
    specs = sys.argv[4:]
    here = os.path.dirname(os.path.abspath(__file__))
    sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
    C = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(C)
    MAN = C.manifest(specs)
    cj = json.load(open(crops_json))
    rd = C.ChunkReader(cj['root'].rstrip('/'), MAN, cache=16)
    rows = []
    for i, c in enumerate(cj['crops']):
        if 'excluded' in c:
            continue
        t0 = time.time()
        lo = np.array(c['origin_zyx'])
        V = rd.block(lo, lo + 256)
        e = side_feature(V)
        del V
        rhat = np.array(c['r_xyz'][::-1])
        rhat /= np.linalg.norm(rhat)
        N = np.array(e['N_zyx'])
        e.update(i=i, cluster=c['cluster'], r_norm=c['r_norm'], truth_recto_plusN=bool(N @ (-rhat) > 0), seconds=round(time.time() - t0, 1))
        if 'excluded' not in e:
            e['ok'] = e['pred_recto_plusN'] == e['truth_recto_plusN']
            e['H_recto'] = e['H_plus'] if e['truth_recto_plusN'] else e['H_minus']
            e['H_verso'] = e['H_minus'] if e['truth_recto_plusN'] else e['H_plus']
        rows.append(e)
        print(json.dumps({k: e.get(k) for k in ('i', 'abs_N_z', 'n_runs', 'H_minus', 'H_plus', 'ok', 'excluded', 'seconds')}), flush=True)
    assert not rd.missing, rd.missing
    use = [r for r in rows if 'excluded' not in r]
    k = sum(r['ok'] for r in use)
    n = len(use)
    cl = sorted({r['cluster'] for r in use})
    by = {c_: [r['ok'] for r in use if r['cluster'] == c_] for c_ in cl}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        pick = rng.choice(cl, len(cl), replace=True)
        bs.append(np.mean(sum((by[p] for p in pick), [])))
    res = dict(n=n, k=k, frac=k / n if n else None, cp95=cp_ci(k, n) if n else None, n_clusters=len(cl),
               cluster_boot95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if n else None)
    H5a = bool(n and res['cp95'][0] > 0.5)
    H5b = bool(n >= 15 and res['frac'] >= 0.95)
    verdict = ('no verdict (fewer than 15 usable crops)' if n < 15 else
               'positive as a rule' if H5b else 'signal, no rule' if H5a else 'negative')
    desc = dict(mean_H_recto=float(np.mean([r['H_recto'] for r in use])) if use else None,
                mean_H_verso=float(np.mean([r['H_verso'] for r in use])) if use else None,
                share_H_recto_pos=float(np.mean([r['H_recto'] > 0 for r in use])) if use else None,
                share_H_verso_neg=float(np.mean([r['H_verso'] < 0 for r in use])) if use else None,
                excluded=[dict(i=r['i'], reason=r['excluded']) for r in rows if 'excluded' in r])
    out = dict(verdict=verdict, H5a=H5a, H5b=H5b, result=res, descriptive=desc, A2_missing=len(rd.missing), crops=rows)
    json.dump(out, open(out_json, 'w'), indent=1)
    print('RESULT', json.dumps(dict(verdict=verdict, result=res, descriptive={k_: v for k_, v in desc.items() if k_ != 'excluded'}, n_excluded=len(desc['excluded']))))
