"""Choose crops for the transfer test of the fibre rule.
Usage: python -I 26_p5b_select.py meta <index_json> <out_keys_json>
       python -I 26_p5b_select.py select <index_json> <meta_dir> <meta_manifest> <out_prefix> <out_keys_json>
       python -I 26_p5b_select.py mark404 <crops_json> <ct_manifest>
       python -I 26_p5b_select.py pool <out_json> <crops_json>=<result_json> [...]
"""
import sys, os, json, re, hashlib, itertools
import numpy as np
from scipy import stats

ELIGIBLE = ['PHerc0125', 'PHerc0211', 'PHerc0358', 'PHerc0800', 'PHerc0813', 'PHerc0826', 'PHerc1203']
SEED = 20261216
PER_SCROLL = 19
CC = 128
MIN_R = 192
LIMIT_BYTES = 10 ** 9
mode = sys.argv[1]


def chosen():
    return [ELIGIBLE[i] for i in np.random.default_rng(SEED).permutation(len(ELIGIBLE))[:3]]


def volinfo(index_json):
    d = json.load(open(index_json))['samples']
    raw = open(index_json).read()
    out = {}
    for k in sorted(set(re.findall(r'"([^"]*representations/umbilicus/[^"]*\.json)"', raw))):
        sc = k.split('/')[0]
        vid = k.split('/')[-1].split('-umbilicus')[0]
        if sc not in ELIGIBLE:
            continue
        v = d[sc]['volumes'][vid]
        zp = [o['path'] for x in v['data'] if x['type'] == 'ome-zarr' for o in x['origins']][0]
        out[sc] = dict(umbilicus_key=k, volume_id=vid, pixel_um=float(v['properties']['pixel_size_um']), zarr=zp, zarray_key=zp + '0/.zarray')
    return out


def cp_ci(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


if mode == 'meta':
    index_json, out_keys = sys.argv[2:4]
    V = volinfo(index_json)
    ch = chosen()
    json.dump({'objects': [{'key': V[s][k], 'bytes': None} for s in ch for k in ('umbilicus_key', 'zarray_key')]}, open(out_keys, 'w'), indent=1)
    print(json.dumps(dict(chosen=ch, volumes={s: V[s] for s in ch})))

elif mode == 'select':
    index_json, meta_dir, meta_man, out_prefix, out_keys = sys.argv[2:7]
    V = volinfo(index_json)
    MAN = {o['key']: o for o in json.load(open(meta_man))['objects']}

    def rd(key):
        o = MAN[key]
        assert 'error' not in o, key
        data = open(os.path.join(meta_dir, key.replace('/', '__')), 'rb').read()
        assert len(data) == o['bytes'] and hashlib.sha256(data).hexdigest() == o['sha256'], key
        return json.loads(data)

    keys = []
    est = 0
    summ = {}
    for s_idx, sc in enumerate(sorted(chosen())):
        info = V[sc]
        za = rd(info['zarray_key'])
        um = rd(info['umbilicus_key'])
        assert za['chunks'] == [CC, CC, CC] and za['dtype'] == '|u1' and za.get('dimension_separator', '.') == '/', za
        per_chunk = CC ** 3 if za['compressor'] is None else CC ** 3          # upper bound: raw size (compressed is smaller)
        Z, Y, X = za['shape']
        U = np.array([[c['x'], c['y'], c['z']] for c in um['control_points']], float)
        U = U[np.argsort(U[:, 2])]
        zlo = max(256.0, U[0, 2])
        zhi = min(np.floor(2 * Z / 3) - 256, U[-1, 2])
        rng = np.random.default_rng(SEED + s_idx)
        take = []
        tries = 0
        rmin, rmax = 3000 / info['pixel_um'], 12000 / info['pixel_um']
        while len(take) < PER_SCROLL and tries < 2000:
            tries += 1
            z = rng.uniform(zlo, zhi)
            th = rng.uniform(0, 2 * np.pi)
            R = rng.uniform(rmin, rmax)
            u = np.array([np.interp(z, U[:, 2], U[:, i]) for i in range(3)])
            c = np.array([z, u[1] + R * np.sin(th), u[0] + R * np.cos(th)])            # zyx
            o = np.rint((c - 128) / CC).astype(int)
            if (o < 0).any() or ((o + 2) * CC > np.array([Z, Y, X])).any():
                continue
            if any(max(abs(o[i] - t[i]) for i in range(3)) < 2 for t in take):
                continue
            take.append(tuple(int(v) for v in o))
        crops = []
        for o in take:
            cz = np.array([CC * v + CC for v in o], float)
            j = int(np.clip(np.searchsorted(U[:, 2], cz[0]), 1, len(U) - 1))
            u = np.array([np.interp(cz[0], U[:, 2], U[:, i]) for i in range(3)])
            t = U[j] - U[j - 1]
            t /= np.linalg.norm(t)
            r = cz[::-1] - u
            r -= (r @ t) * t
            e = dict(origin_chunk_zyx=list(o), origin_zyx=[CC * v for v in o], centre_zyx=cz.tolist(), r_xyz=r.tolist(),
                     r_norm=float(np.linalg.norm(r)), axis_t_xyz=t.tolist())
            if e['r_norm'] < MIN_R:
                e['excluded'] = 'radius < %d voxels' % MIN_R
            crops.append(e)
            for a, b, c_ in itertools.product(range(2), repeat=3):
                keys.append(info['zarr'] + '0/%d/%d/%d' % (o[0] + a, o[1] + b, o[2] + c_))
                est += per_chunk
        for i, e in enumerate(crops):
            e['cluster'] = i                                                         # placeholder, recomputed below
        lab = list(range(len(take)))
        def f(i):
            while lab[i] != i:
                lab[i] = lab[lab[i]]
                i = lab[i]
            return i
        for i, j_ in itertools.combinations(range(len(take)), 2):
            if max(abs(take[i][k] - take[j_][k]) for k in range(3)) <= 2:
                lab[f(i)] = f(j_)
        roots = {}
        for i, e in enumerate(crops):
            e['cluster'] = roots.setdefault(f(i), len(roots))
        json.dump(dict(scroll=sc, root=info['zarr'] + '0/', volume=info, shape_zyx=[Z, Y, X], z_range=[zlo, zhi], tries=tries,
                       crops=crops), open('%s_%s.json' % (out_prefix, sc), 'w'), indent=1)
        summ[sc] = dict(n=len(crops), tries=tries, shape=[Z, Y, X], pixel_um=info['pixel_um'], compressor=za['compressor'],
                        r_mm=sorted(round(e['r_norm'] * info['pixel_um'] / 1000, 1) for e in crops))
    assert est <= LIMIT_BYTES, est
    json.dump({'objects': [{'key': k, 'bytes': None} for k in keys]}, open(out_keys, 'w'), indent=1)
    print(json.dumps(dict(n_keys=len(keys), est_max_bytes=est, scrolls=summ)))

elif mode == 'mark404':
    crops_json, man = sys.argv[2:4]
    M = {o['key']: o for o in json.load(open(man))['objects']}
    cj = json.load(open(crops_json))
    n = 0
    for e in cj['crops']:
        o = e['origin_chunk_zyx']
        ks = [cj['root'] + '%d/%d/%d' % (o[0] + a, o[1] + b, o[2] + c) for a, b, c in itertools.product(range(2), repeat=3)]
        bad = [k for k in ks if k not in M or 'error' in M[k]]
        if bad and 'excluded' not in e:
            e['excluded'] = 'chunk missing/404 (%d of 8)' % len(bad)
            n += 1
    json.dump(cj, open(crops_json, 'w'), indent=1)
    print(cj['scroll'], 'marked', n)

elif mode == 'pool':
    out_json = sys.argv[2]
    per = {}
    allok = []
    for arg in sys.argv[3:]:
        cjp, rjp = arg.split('=')
        cj = json.load(open(cjp))
        R = json.load(open(rjp))
        use = [r for r in R['crops'] if 'excluded' not in r]
        nr = [abs(np.array(r['N_zyx']) @ (np.array(cj['crops'][r['i']]['r_xyz'][::-1]) / np.linalg.norm(cj['crops'][r['i']]['r_xyz']))) for r in use]
        k = sum(r['ok'] for r in use)
        n = len(use)
        a3 = bool(n and np.median(nr) >= 0.6)
        per[cj['scroll']] = dict(n=n, k=k, frac=k / n if n else None, cp95=cp_ci(k, n) if n else None, median_abs_N_rhat=float(np.median(nr)) if n else None,
                                 A3_pass=a3, n_excluded_selection=sum('excluded' in e for e in cj['crops']),
                                 n_excluded_feature=sum('excluded' in r for r in R['crops']), verdict_single=R['verdict'])
        if a3:
            allok += [r['ok'] for r in use]
    k = sum(allok)
    n = len(allok)
    pooled = dict(n=n, k=k, frac=k / n if n else None, cp95=cp_ci(k, n) if n else None)
    inc = [s for s in per if per[s]['A3_pass']]
    if n < 15:
        verdict = 'no verdict (fewer than 15 usable crops)'
    elif pooled['frac'] >= 0.95 and all(per[s]['n'] >= 8 and per[s]['frac'] >= 0.90 for s in inc):
        verdict = 'transfers as a rule'
    elif pooled['cp95'][0] > 0.5:
        verdict = 'signal transfers'
    else:
        verdict = 'does not transfer'
    out = dict(verdict=verdict, pooled=pooled, per_scroll=per, included=inc)
    json.dump(out, open(out_json, 'w'), indent=1)
    print('POOL', json.dumps(out))
