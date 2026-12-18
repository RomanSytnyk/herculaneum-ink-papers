"""Estimate the outward normal from one crop and compare it with the reference mesh.

R1 uses fibre texture in the central 256³ voxels. R2 compares CT mass on either
side of an m7 ridge. R2c pools votes on a 7 × 7 × 7 grid. The mesh supplies
the reference direction. Only the descriptive AUC calculation uses ink labels.

Usage: python -I 72_orientation_rule.py synth <out_json>
                 python -I 72_orientation_rule.py run <0841|1447> <out_dir> [--limit N]
"""
import sys, os, io, json, time, importlib.util
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
THR, SW, TW = 0.2, 12.0, 6.0
SEED, BOOT = 20261241, 2000
sp = importlib.util.spec_from_file_location('p5', os.path.join(HERE, '24_p5_fiber_side.py'))
F = importlib.util.module_from_spec(sp)
sp.loader.exec_module(F)
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(HERE, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)


def n0_at(Pk, p):
    S = np.array(Pk.shape)
    c = np.round(p).astype(int)
    w0 = np.maximum(c - 16, 0)
    w1 = np.minimum(c + 17, S)
    win = gaussian_filter(Pk[w0[0]:w1[0], w0[1]:w1[1], w0[2]:w1[2]], 1.5)
    gz, gy, gx = np.gradient(win)
    J = np.array([[np.sum(a * b) for b in (gz, gy, gx)] for a in (gz, gy, gx)])
    n = np.linalg.eigh(J)[1][:, -1]
    return n if n[np.argmax(np.abs(n))] > 0 else -n                       # canonical sign, independent of any mesh


def seed_at(Pk, p, n0):
    tt = np.arange(-SW, SW + 0.01, 0.5)
    pr = map_coordinates(Pk, (p[None, :] + tt[:, None] * n0[None, :]).T, order=1, cval=0)
    pk = [j for j in range(1, len(tt) - 1) if pr[j] >= THR and pr[j] >= pr[j - 1] and pr[j] >= pr[j + 1]]
    return None if not pk else p + tt[min(pk, key=lambda q: abs(tt[q]))] * n0


def mass_D(Vs, s, n0, T0):
    t = np.arange(-TW, TW + 0.01, 0.5)
    I = map_coordinates(Vs, (s[None, :] + t[:, None] * n0[None, :]).T, order=1, mode='nearest')
    w = np.maximum(I - T0, 0)
    return float(w[t > 0].sum() - w[t < 0].sum())


def crop_rules(raw, Pk, pts_local, do_r1=True):
    """Returns per-point R2 outward vectors (or None), per-point n0, crop-level N_out for R1 and R2c (or None), info."""
    S = raw.shape[0]
    Vs = gaussian_filter(raw, 1.0)
    T0 = F.otsu(Vs[raw > 0])
    info = dict(T0=T0)
    pn, r2 = [], []
    for p in pts_local:
        n0 = n0_at(Pk, p)
        s = seed_at(Pk, p, n0)
        pn.append(n0)
        if s is None:
            r2.append(None)
            continue
        d = mass_D(Vs, s, n0, T0)
        r2.append(None if d == 0 else np.sign(d) * n0)
    lin = np.linspace(0.2 * (S - 1), 0.8 * (S - 1), 7)
    G = []
    for gz in lin:
        for gy in lin:
            for gx in lin:
                g = np.array([gz, gy, gx])
                n0 = n0_at(Pk, g)
                s = seed_at(Pk, g, n0)
                if s is not None:
                    G.append((n0, mass_D(Vs, s, n0, T0)))
    r2c = None
    info['n_grid'] = len(G)
    if len(G) >= 10:
        Ng = np.array([g[0] for g in G])
        Nref = np.linalg.eigh(Ng.T @ Ng)[1][:, -1]
        votes = [np.sign(d) * np.sign(n @ Nref) for n, d in G if d != 0]
        info['votes'] = float(np.sum(votes))
        info['n_votes'] = len(votes)
        if len(votes) >= 10 and np.sum(votes) != 0:
            r2c = np.sign(np.sum(votes)) * Nref
    r1 = None
    if do_r1:
        off = (S - 256) // 2
        e = F.side_feature(raw[off:off + 256, off:off + 256, off:off + 256])
        info['r1'] = {k: e.get(k) for k in ('abs_N_z', 'n_runs', 'H_minus', 'H_plus', 'pred_recto_plusN', 'excluded')}
        if 'excluded' not in e:
            N = np.array(e['N_zyx'])
            r1 = -N if e['pred_recto_plusN'] else N
    return pn, r2, r1, r2c, info


def synth(out_json):
    rng = np.random.default_rng(SEED)
    S = 160
    rep = []
    for case in range(6):
        null = case >= 4
        while True:
            Nt = rng.normal(size=3)
            Nt /= np.linalg.norm(Nt)
            if abs(Nt[0]) <= 0.6:
                break
        off = rng.uniform(0, 16)
        Z = np.stack(np.meshgrid(*[np.arange(S)] * 3, indexing='ij'), -1).astype(np.float32)
        h = Z @ Nt.astype(np.float32) + off
        q = np.mod(h, 16)
        del Z
        raw = np.where(q < 7, 150, 40).astype(np.float32)
        raw = np.clip(gaussian_filter(raw, 0.8) + rng.normal(0, 12, raw.shape).astype(np.float32), 1, 255)
        rc = 3.5 if null else 0.0
        dq = np.mod(q - rc + 8, 16) - 8
        Pk = np.exp(-dq ** 2 / (2 * 1.5 ** 2)).astype(np.float32)
        del q, dq
        pts = []
        while len(pts) < 40:
            p = rng.uniform(40, S - 40, 3)
            hp = p @ Nt + off
            p = p + (np.round((hp - rc) / 16) * 16 + rc - hp) * Nt + rng.uniform(-1, 1) * Nt
            pts.append(p)
        t0 = time.time()
        pn, r2, r1, r2c, info = crop_rules(raw, Pk, pts, do_r1=False)
        ag = [float(o @ Nt > 0) for o in r2 if o is not None]
        e = dict(case=case, null=null, n_decided=len(ag), r2_agree=float(np.mean(ag)) if ag else None,
                 r2c_ok=None if r2c is None else bool(r2c @ Nt > 0), seconds=round(time.time() - t0, 1), n_votes=info.get('n_votes'))
        rep.append(e)
        print(json.dumps(e), flush=True)
    sig = [e for e in rep if not e['null']]
    nul = [e for e in rep if e['null']]
    ok = all(e['r2_agree'] is not None and e['r2_agree'] >= 0.95 and e['r2c_ok'] for e in sig) and all(e['r2_agree'] is not None and 0.3 <= e['r2_agree'] <= 0.7 for e in nul)
    json.dump(dict(A1_pass=bool(ok), cases=rep), open(out_json, 'w'), indent=1)
    print('A1', 'PASS' if ok else 'FAIL')


def load_scroll(sc):
    import tifffile
    if sc == '0841':
        plan = json.load(open(D('data', 'p3s4_eval_plan.json')))
        A = np.array(plan['A'])
        corr = np.array(json.load(open(D('results', 'p3s4_anchor_a3.json')))['corr_xyz'])
        Z = np.load(D('data', 'p3s4_eval_points.npz'))
        cls = Z['cls'].astype(bool)
        blk = Z['block']
        nat = (Z['thin_zyx'][:, ::-1] @ A[:, :3].T + A[:, 3] + corr)[:, ::-1]
        MESH = 'PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/'
        MM = C.manifest([D('data', 'p1_mesh') + ':' + D('data', 'p1_mesh_manifest.json')])
        T = C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MM, MESH + k + '.tif'))).astype(np.float64) for k in 'xyz']))
        gp = ((np.load(D('data', 'p1v2_canvas_fix.npz'))['cprime'] + 0.5) * 0.05).T
        assert T.ok_with_normal(gp).all()
        NRM = T.normal(gp)[:, ::-1]
        crops = json.load(open(D('data', 'p1v2_crops.json')))
        CL = np.array(crops['crops'])
        PC = np.array(crops['point_crop'])
        rd = C.ChunkReader(plan['nat_root'], C.manifest([D('data', 'p9_eval_ct') + ':' + D('data', 'p3s4_eval_ct_manifest.json') + ',' + D('data', 'p9_evalx_manifest.json'),
                                                         D('data', 'p1v2_ct') + ':' + D('data', 'p1v2_ct_manifest.json')]), cache=64)
        pts = np.arange(len(cls))
        S = 266
        Pdir = D('results', 'p1v2_stage2a', 'P')
        sc_icu = np.load(D('results', 'p1v2_stage2b3v', 'icu_partial.npz'))['Vb_score']
    else:
        SEGS = [('w058', '20260928183143'), ('w060', '20260928183144')]
        P = np.load(D('data', 'p1447_points.npz'))
        cls = P['cls'].astype(bool)
        blk = P['block']
        seg = P['seg']
        cp = P['cp']
        nat = P['zyx']
        gp = ((cp + 0.5) * 0.05).T
        NRM = np.zeros((len(cls), 3))
        for si, (w, sid) in enumerate(SEGS):
            T = C.Tifxyz(np.stack([tifffile.imread(D('data', 'p1447_bucket', f'PHerc1447__segments__{sid}-{w}__mesh__{sid}-on-20250521151220-8.64um.tifxyz__{c}.tif')).astype(np.float64) for c in 'xyz']))
            ii = np.nonzero(seg == si)[0]
            NRM[ii] = T.normal(gp[:, ii])[:, ::-1]
        crops = json.load(open(D('data', 'p1447_crops.json')))
        CL = np.array(crops['crops'])
        PC = np.array(crops['point_crop'])
        SUB = json.load(open(D('data', 'p1447_subset.json')))['subset_crops']
        pts = np.nonzero(np.isin(PC, SUB))[0]
        rd = C.ChunkReader('PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0', C.manifest([D('data', 'p1447_ct') + ':' + D('data', 'p1447_ct_manifest.json')]), cache=64)
        S = 289
        Pdir = D('results', 'p1447_partC1', 'P')
        sc_icu = np.load(D('results', 'p1447_partC2', 'icu_partial.npz'))['score']
    NRM = NRM / np.linalg.norm(NRM, axis=1, keepdims=True)
    return dict(cls=cls, blk=blk, nat=nat, NRM=NRM, CL=CL, PC=PC, rd=rd, pts=pts, S=S, Pdir=Pdir, icu=sc_icu)


def run(sc, out_dir, limit):
    os.makedirs(out_dir, exist_ok=True)
    L = load_scroll(sc)
    pts = L['pts']
    PC = L['PC']
    S = L['S']
    order = sorted(set(PC[pts].tolist()))[:limit] if limit else sorted(set(PC[pts].tolist()))
    N = len(L['cls'])
    A = {r: np.full(N, np.nan) for r in ('R1', 'R2', 'R2c')}
    cosN = {r: np.full(N, np.nan) for r in ('R1', 'R2c')}
    n0dotM = np.full(N, np.nan)
    crops = {}
    t0 = time.time()
    for n_, k in enumerate(order):
        lo = L['CL'][k]
        raw = L['rd'].block(lo, lo + S).astype(np.float32)
        assert raw.max() <= 255
        Pk = np.load(os.path.join(L['Pdir'], f'crop_{k:03d}.npz'))['P'].astype(np.float32) / 255.0
        ii = [i for i in pts if PC[i] == k]
        pn, r2, r1, r2c, info = crop_rules(raw, Pk, [L['nat'][i] - lo for i in ii])
        for i, n0, o2 in zip(ii, pn, r2):
            M = L['NRM'][i]
            n0dotM[i] = n0 @ M
            if o2 is not None:
                A['R2'][i] = float(o2 @ M > 0)
            for nm, No in (('R1', r1), ('R2c', r2c)):
                if No is not None and n0 @ No != 0:
                    A[nm][i] = float((n0 @ No) * (n0 @ M) > 0)
                    cosN[nm][i] = abs(n0 @ No)
        info.update(n_points=len(ii), r1_out=None if r1 is None else r1.tolist(), r2c_out=None if r2c is None else r2c.tolist())
        crops[int(k)] = info
        print('crop', n_ + 1, '/', len(order), 'k', k, 'pts', len(ii), round(time.time() - t0, 1), 's', flush=True)
    assert not L['rd'].missing, L['rd'].missing
    np.savez(os.path.join(out_dir, 'agree.npz'), pts=pts, R1=A['R1'], R2=A['R2'], R2c=A['R2c'], cos_R1=cosN['R1'], cos_R2c=cosN['R2c'], n0dotM=n0dotM)
    json.dump(crops, open(os.path.join(out_dir, 'crops.json'), 'w'), indent=1)
    if limit:
        print('SMOKE_DONE', round(time.time() - t0, 1), 's for', len(order), 'crops')
        return
    P_ = np.array([i for i in pts if PC[i] in set(order)])
    cl = PC[P_]
    ucl = np.unique(cl)
    mem = [np.nonzero(cl == c)[0] for c in ucl]
    y = L['cls'][P_]
    icu = L['icu'][P_]
    rng = np.random.default_rng(SEED)
    res = dict(scroll=sc, n_points=int(len(P_)), n_crops=int(len(ucl)), rules={})
    for nm in ('R1', 'R2', 'R2c'):
        a = A[nm][P_]
        eff = np.where(np.isnan(a), 0.5, a)
        dec = ~np.isnan(a)
        bs = []
        for _ in range(BOOT):
            s_ = np.concatenate([mem[q] for q in rng.integers(0, len(ucl), len(ucl))])
            bs.append(eff[s_].mean())
        r = dict(coverage=float(dec.mean()), agree_decided=float(a[dec].mean()) if dec.any() else None, eff=float(eff.mean()),
                 eff_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                 eff_ink=float(eff[y].mean()), eff_noink=float(eff[~y].mean()))
        if nm in ('R1', 'R2c'):
            cc = cosN[nm][P_]
            r['by_cos'] = {f'{lo_:.1f}-{hi_:.1f}': (int(((cc >= lo_) & (cc < hi_)).sum()), float(a[(cc >= lo_) & (cc < hi_)].mean()) if ((cc >= lo_) & (cc < hi_)).any() else None)
                                              for lo_, hi_ in ((0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01))}
            okc = []
            for c in ucl:
                m = (cl == c) & dec
                if m.any():
                    okc.append(np.mean(a[m]) > 0.5)
            r['crops_majority_ok'] = [int(np.sum(okc)), len(okc)]
        aucs = []
        for _ in range(200):
            fl = np.where(dec, a == 0, rng.random(len(a)) < 0.5)
            s2 = icu.copy()
            s2[fl] = rng.choice(icu, int(fl.sum()))
            aucs.append(C.auc(s2[y], s2[~y]))
        r['auc_icu_oracle'] = float(C.auc(icu[y], icu[~y]))
        r['auc_icu_est'] = float(np.mean(aucs))
        r['n_flip_est'] = float(np.mean(np.where(dec, a == 0, 0.5)) * len(a))
        res['rules'][nm] = r
    d = {nm: res['rules'][nm]['eff'] for nm in res['rules']}
    res['convention_flag'] = bool(all(v < 0.2 for v in d.values()))
    res['n0_vs_mesh_abs_median'] = float(np.nanmedian(np.abs(n0dotM[P_])))
    json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
    print('RESULT', json.dumps(res))
    print('POR_DONE')


if __name__ == '__main__':
    if sys.argv[1] == 'synth':
        synth(sys.argv[2])
    else:
        lim = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else 0
        run(sys.argv[2], sys.argv[3], lim)
