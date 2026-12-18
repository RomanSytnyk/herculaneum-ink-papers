"""Compare reader scores at corresponding locations on two surface meshes.
Usage: python -I 40_p1m_mesh.py keys <index_json> <out_keys>
       python -I 40_p1m_mesh.py run <points_npz> <out_json> <teacher_dir> <dir:manifest>[,<dir:manifest>]
"""
import sys, os, json, re, io, importlib.util
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
W00 = '20260220213127-w00'
mode = sys.argv[1]


def others(index_json):
    raw = open(index_json).read()
    d = json.load(open(index_json))['samples']['PHerc0841']['segments']
    out = []
    for k in sorted(set(re.findall(r'"(PHerc0841/segments/[^"]*/ink-detection/downsampled/[^"]*9\.366um[^"]*reader-v3-tile384-stride192-ds8\.jpg)"', raw))):
        seg = k.split('/')[2]
        if seg == W00:
            continue
        ent = [s for sid, s in d.items() if s.get('long_id') == seg or sid == seg][0]
        mesh = [o['path'] for x in ent['data'] if x['type'] == 'tifxyz-transformed' for o in x['origins'] if '9.366um' in o['path']][0]
        out.append(dict(segment=seg, jpg=k, mesh=mesh))
    return out


if mode == 'keys':
    index_json, out_keys = sys.argv[2:4]
    S = others(index_json)
    keys = [s['jpg'] for s in S] + [s['mesh'] + c + '.tif' for s in S for c in 'xyz']
    json.dump({'objects': [{'key': k, 'bytes': None} for k in keys], 'segments': S}, open(out_keys, 'w'), indent=1)
    print(len(S), len(keys))

elif mode == 'run':
    import tifffile
    from PIL import Image
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    pts_npz, out_json, tdir, mspec = sys.argv[2:6]
    MAN = C.manifest(mspec.split(','))
    Sg = json.load(open(os.path.join(os.path.dirname(out_json).replace('results', 'data'), 'p1m_keys.json')))['segments']
    Z = np.load(pts_npz)
    cls = Z['cls'].astype(int)
    blk = Z['block']
    p0 = 4.0 * Z['j_level2'] + 1.5
    def tx(prefix):
        return C.Tifxyz(np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, prefix + c + '.tif'))).astype(np.float64) for c in 'xyz']))
    def jpg(path_or_key, local):
        b = open(path_or_key, 'rb').read() if local else C.read_bytes(MAN, path_or_key)
        return np.asarray(Image.open(io.BytesIO(b)).convert('L'), dtype=np.float64)
    Tw = tx('PHerc0841/segments/%s/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/' % W00)
    cw = p0 * np.array([211 / 823, 238 / 928])
    gw = ((cw + 0.5) * 0.05).T
    okw = Tw.ok(gw)
    Xw = Tw.pos(gw)
    Mw = jpg(os.path.join(tdir, 'PHerc0841__segments__20260220213127-w00__ink-detection__downsampled__PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192-ds8.jpg'), True)
    vw = map_coordinates(Mw, (cw / 8.0).T, order=1, mode='nearest')
    ub = np.unique(blk)
    idx = {b: np.nonzero(blk == b)[0] for b in ub}
    rng = np.random.default_rng(20261221)
    draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]
    BINS = [(0, 2), (2, 4), (4, 8), (8, 16)]
    res = dict(n_points=len(cls), w00_mesh_ok=int(okw.sum()), segments={})
    for s in Sg:
        T = tx(s['mesh'])
        H, W = T.valid.shape
        gy, gx = np.meshgrid(np.arange(0, H - 1, 0.25), np.arange(0, W - 1, 0.25), indexing='ij')
        g = np.stack([gy.ravel(), gx.ravel()])
        ok = T.ok(g)
        g = g[:, ok]
        X = T.pos(g)
        tree = cKDTree(X)
        d, k = tree.query(Xw)
        cs = g[:, k].T / 0.05 - 0.5
        Ms = jpg(s['jpg'], False)
        vs = map_coordinates(Ms, (cs / 8.0).T, order=1, mode='nearest')
        r = dict(segment=s['segment'], grid=[H, W], median_d=float(np.median(d[okw])), q90_d=float(np.percentile(d[okw], 90)), bins={})
        for lo, hi in BINS:
            m = okw & (d > lo if lo > 0 else d >= 0) & (d <= hi)
            ni = int((m & (cls == 1)).sum())
            nn = int((m & (cls == 0)).sum())
            e = dict(n_ink=ni, n_noink=nn)
            if ni >= 10 and nn >= 10:
                def A(v, sel):
                    sel = sel[m[sel]]
                    c_ = cls[sel]
                    return C.auc(v[sel][c_ == 1], v[sel][c_ == 0]) if (c_ == 1).any() and (c_ == 0).any() else np.nan
                al = np.arange(len(cls))
                e['auc_S'] = float(A(vs, al))
                e['auc_w00'] = float(A(vw, al))
                dd = [A(vs, dr) - A(vw, dr) for dr in draws]
                e['diff_S_minus_w00'] = e['auc_S'] - e['auc_w00']
                e['diff_ci95'] = [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]
                e['enough'] = bool(ni >= 100 and nn >= 100)
            r['bins']['%d-%d' % (lo, hi)] = e
        b02, b24 = r['bins']['0-2'], r['bins']['2-4']
        if b02.get('enough') and b24.get('enough'):
            if b02['auc_S'] >= 0.85 and b24['auc_S'] >= 0.85 and b02['diff_ci95'][0] > -0.05 and b24['diff_ci95'][0] > -0.05:
                r['reading'] = 'robust to mesh errors <= 4 voxels'
            elif b24['auc_S'] < 0.75:
                r['reading'] = 'sensitive'
            else:
                r['reading'] = 'intermediate'
        else:
            r['reading'] = 'descriptive (too few points in bins 0-2 or 2-4)'
        res['segments'][s['segment']] = r
        print(json.dumps(r), flush=True)
    json.dump(res, open(out_json, 'w'), indent=1)
