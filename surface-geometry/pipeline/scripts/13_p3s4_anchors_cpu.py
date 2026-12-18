"""Check registration and surface sampling on the CPU.
Usage: python -I 13_p3s4_anchors_cpu.py <mode> ...
"""
import sys, os, io, json, importlib.util
import numpy as np
from scipy.ndimage import map_coordinates
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('p3s4c', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
SEG = 'PHerc0841/segments/20260220213127-w00'
LAB = SEG + '/ink-labels/2.403um-volume-20260319124803/20260918'
MESH = SEG + '/mesh/20260220213127-on-20260319124803-2.403um.tifxyz'
JPG = SEG + '/ink-detection/downsampled/PHerc0841-20260220213127-2.403um-0.22m-77keV-volume-20260319124803-20260417190342-new_canon_autoresearch_recipe-tile256-stride128-ds8.jpg'
mode = sys.argv[1]


def ncc(a, b, m=None):
    if m is not None:
        a = a[m]
        b = b[m]
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float('nan')


def labels_l2(MAN):
    out = {}
    for a in ('inklabels', 'supervision', 'validation'):
        zj = json.loads(C.read_bytes(MAN, f'{LAB}/{a}.zarr/2/zarr.json'))
        out[a] = C.read_shard_v3(C.read_bytes(MAN, f'{LAB}/{a}.zarr/2/c/0/0'), tuple(zj['chunk_grid']['configuration']['chunk_shape']))[:zj['shape'][0], :zj['shape'][1]] > 0
    return out


if mode == 'a5':
    from PIL import Image
    MAN = C.manifest([sys.argv[2]])
    out_json = sys.argv[3]
    img = np.asarray(Image.open(io.BytesIO(C.read_bytes(MAN, JPG))).convert('L'), np.float32)
    L = labels_l2(MAN)
    H2, W2 = L['inklabels'].shape
    H8, W8 = H2 // 2, W2 // 2
    pool = lambda m: m[:H8 * 2, :W8 * 2].reshape(H8, 2, W8, 2)            # noqa: E731
    sup = pool(L['supervision']).all((1, 3))
    ink = pool(L['inklabels']).all((1, 3)) & sup
    non = ~pool(L['inklabels']).any((1, 3)) & sup
    iy, ix = np.nonzero(ink)
    ny, nx = np.nonzero(non)
    res = dict(jpg_shape=list(img.shape), labels_ds8_shape=[H8, W8], n_ink=int(len(iy)), n_noink=int(len(ny)), grid={})
    R = 16
    best = (-1, None)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            yi = np.clip(iy + dy, 0, img.shape[0] - 1)
            xi = np.clip(ix + dx, 0, img.shape[1] - 1)
            yn = np.clip(ny + dy, 0, img.shape[0] - 1)
            xn = np.clip(nx + dx, 0, img.shape[1] - 1)
            a = C.auc(img[yi, xi], img[yn, xn])
            res['grid'][f'{dy},{dx}'] = a
            if a > best[0]:
                best = (a, (dy, dx))
    res.update(best_auc=best[0], best_shift=list(best[1]), auc_zero=res['grid']['0,0'], auc_at_offset_4_10=res['grid']['4,10'],
               auc_at_offset_m4_m10=res['grid']['-4,-10'])
    res['pass'] = bool(max(abs(best[1][0]), abs(best[1][1])) <= 1 and best[0] >= 0.70)
    json.dump(res, open(out_json, 'w'), indent=0)
    print(json.dumps({k: v for k, v in res.items() if k != 'grid'}))

elif mode == 'a3':
    r = json.load(open(sys.argv[2]))['cubes']
    out_json = sys.argv[3]
    ok = [(c['ncc_max'] >= 0.3) and (c['max_abs_shift'] <= 1.0) for c in r]
    med = np.median([c['shift_zyx'] for c in r], axis=0)
    corr = med[::-1] if np.any(np.abs(med) > 0.5) else np.zeros(3)
    res = dict(n=len(r), n_pass=int(sum(ok)), passed=bool(sum(ok) >= 2), median_shift_zyx=med.tolist(), corr_xyz=corr.tolist(),
               ncc_max=[c['ncc_max'] for c in r], ncc_zero=[c['ncc_zero_shift'] for c in r], shifts=[c['shift_zyx'] for c in r],
               control_alt_inside=r[0].get('anchor1_alt_inside'), control_alt_ncc_max=r[0].get('anchor1_alt_ncc_max'),
               anchor2_recovered=r[0].get('anchor2_recovered'), anchor3_roundtrip=r[0].get('anchor3_roundtrip'),
               blur_sigma=[c['blur_sigma'] for c in r])
    ca = res['control_alt_inside']
    cn = res['control_alt_ncc_max']
    res['control_can_detect'] = bool(ca is not None and (ca < 0.5 or (cn is not None and max(res['ncc_max']) - cn >= 0.2)))
    json.dump(res, open(out_json, 'w'), indent=1)
    print(json.dumps(res))

elif mode == 'a4':
    import tifffile
    MAN = C.manifest([sys.argv[2]])
    plan = json.load(open(sys.argv[3]))
    corr = np.array(json.load(open(sys.argv[4]))['corr_xyz'])
    out_json = sys.argv[5]
    CT = C.manifest(sys.argv[6:])
    A = np.array(plan['A'])
    rd = C.ChunkReader(plan['nat_root'], CT)
    T = C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, f'{MESH}/{c}.tif'))).astype(np.float64) for c in 'xyz']))
    TILE, M, DD = 128, 24, 20
    res = dict(corr_xyz=corr.tolist(), tiles=[])
    for t in plan['tiles']:
        by, bx = t['block']
        sv = np.frombuffer(C.read_bytes(CT, t['sv_key']), np.uint8).reshape(109, 128, 128).astype(np.float32)
        jy, jx = np.meshgrid(np.arange(by * TILE - M, (by + 1) * TILE + M), np.arange(bx * TILE - M, (bx + 1) * TILE + M), indexing='ij')
        g = C.canvas_to_grid(np.stack([4 * jy.ravel() + 1.5, 4 * jx.ravel() + 1.5]))
        ok = T.ok_with_normal(g)
        P = np.zeros((g.shape[1], 3))
        N = np.zeros((g.shape[1], 3))
        P[ok] = T.pos(g[:, ok])
        N[ok] = T.normal(g[:, ok])
        S = TILE + 2 * M
        Rr = np.full((2 * DD + 1, S, S), np.nan, np.float32)
        allq = np.concatenate([(P[ok] + d * N[ok]) @ A[:, :3].T + A[:, 3] + corr for d in (-DD, DD)])
        lo = np.floor(allq.min(0)).astype(int)[::-1] - 2
        hi = np.ceil(allq.max(0)).astype(int)[::-1] + 3
        B = rd.block(lo, hi).astype(np.float32)
        for i, d in enumerate(range(-DD, DD + 1)):
            q = (P[ok] + d * N[ok]) @ A[:, :3].T + A[:, 3] + corr
            v = np.full(g.shape[1], np.nan, np.float32)
            v[ok] = map_coordinates(B, (q[:, ::-1] - lo).T, order=1, mode='nearest')
            Rr[i] = v.reshape(S, S)
        cen = Rr[:, M:M + TILE, M:M + TILE]
        m0 = np.isfinite(cen[0]) & (sv[54] > 0)
        tab = np.array([[ncc(sv[k], cen[i], m0) for i in range(2 * DD + 1)] for k in range(109)])
        k_, i_ = np.unravel_index(np.nanargmax(tab), tab.shape)
        d_ = i_ - DD
        sh = {}
        for dy in range(-M, M + 1):
            for dx in range(-M, M + 1):
                w = Rr[i_, M + dy:M + dy + TILE, M + dx:M + dx + TILE]
                mm = np.isfinite(w) & (sv[k_] > 0)
                sh[(dy, dx)] = ncc(sv[k_], w, mm) if mm.sum() > 2000 else float('nan')
        (bdy, bdx) = max(sh, key=lambda kk: -np.inf if np.isnan(sh[kk]) else sh[kk])
        bv = sh[(bdy, bdx)]
        r = dict(block=[by, bx], valid_frac=float(ok.mean()), best_layer=int(k_), best_d=int(d_), ncc_best_pair_zero_shift=float(tab[k_, i_]),
                 ncc_layer54_d0=float(tab[54, DD]), best_shift=[int(bdy), int(bdx)], ncc_best_shift=bv,
                 ncc_at_8_20=sh.get((8, 20)), ncc_at_m8_m20=sh.get((-8, -20)), ncc_profile_layers_at_d=[float(x) for x in tab[:, i_]],
                 ncc_profile_d_at_layer=[float(x) for x in tab[k_, :]])
        r['pass'] = bool(max(abs(bdy), abs(bdx)) <= 1 and bv >= 0.3 and (r['ncc_at_8_20'] is not None and bv - r['ncc_at_8_20'] >= 0.1))
        res['tiles'].append(r)
        print(json.dumps({k: v for k, v in r.items() if not k.startswith('ncc_profile')}), flush=True)
    res['n_pass'] = int(sum(t['pass'] for t in res['tiles']))
    res['passed'] = res['n_pass'] >= 2
    res['missing_native_chunks'] = sorted(map(list, rd.missing))
    json.dump(res, open(out_json, 'w'), indent=0)
    print('A4 pass', res['n_pass'], 'of', len(res['tiles']), 'missing chunks', len(rd.missing))
