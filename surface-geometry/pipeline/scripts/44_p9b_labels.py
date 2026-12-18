"""Build the S9b training set from five native-resolution PHerc0139 segments.
Usage: python -I 44_p9b_labels.py keys1 <out_keys>
       python -I 44_p9b_labels.py keys2 <dir:manifest> <out_keys>
       python -I 44_p9b_labels.py tiles <pyarrow_dir> <dir:manifest> <out_plan> <out_parquet> <out_ct_keys> <have_spec>[,<have_spec>]
       python -I 44_p9b_labels.py zarr <plan> <dir:manifest> <ct_spec>[,<ct_spec>...] <out_zarr> <pyarrow_dir>
"""
import sys, os, json, io, itertools, importlib.util
import numpy as np

SEED = 20261224
R = 168
CC = 128
BUDGET = int(1.5e9) // (CC ** 3)
TILE = 216
SEGS = ['20250831000000-w040_2025083102', '20260108000000-w041_2026010816', '20260115000000-w044_2026011522',
        '20260302000000-w039_2026030210', '20260317000000-w035_2026031718']
ROOT = 'PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0'
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
mode = sys.argv[1]
LAB = lambda s: 'PHerc0139/segments/%s/ink-labels/9.362um-volume-20250728140407/20260918' % s                     # noqa: E731
MESH = lambda s: 'PHerc0139/segments/%s/mesh/%s-on-20250728140407-9.362um.tifxyz/' % (s, s.split('-')[0])          # noqa: E731

if mode == 'keys1':
    keys = [ROOT + '/.zarray'] + [LAB(s) + '/%s.zarr/%s' % (a, f) for s in SEGS for a in ('inklabels', 'supervision') for f in ('zarr.json', '0/zarr.json')] \
        + [MESH(s) + f for s in SEGS for f in ('x.tif', 'y.tif', 'z.tif', 'meta.json')]
    json.dump({'objects': [{'key': k, 'bytes': None} for k in keys]}, open(sys.argv[2], 'w'), indent=1)
    print(len(keys))

elif mode == 'keys2':
    MAN = C.manifest([sys.argv[2]])
    keys = []
    for s in SEGS:
        for a in ('inklabels', 'supervision'):
            zj = json.loads(C.read_bytes(MAN, LAB(s) + '/%s.zarr/0/zarr.json' % a))
            sh = zj['shape']
            cs = zj['chunk_grid']['configuration']['chunk_shape']
            for i in range(-(-sh[0] // cs[0])):
                for j in range(-(-sh[1] // cs[1])):
                    keys.append(LAB(s) + '/%s.zarr/0/c/%d/%d' % (a, i, j))
    json.dump({'objects': [{'key': k, 'bytes': None} for k in keys]}, open(sys.argv[3], 'w'), indent=1)
    print(len(keys))

elif mode == 'tiles':
    pa_dir, mspec, out_plan, out_parquet, out_ct, have_spec = sys.argv[2:8]
    sys.path.insert(0, pa_dir)
    import pyarrow as pa, pyarrow.parquet as pq, tifffile
    from scipy.ndimage import binary_erosion
    MAN = C.manifest(mspec.split(','))
    HAVE = C.manifest(have_spec.split(','))
    have = {tuple(int(v) for v in k[len(ROOT) + 1:].split('/')) for k, (d, o) in HAVE.items() if k.startswith(ROOT + '/') and 'error' not in o}
    za = json.loads(C.read_bytes(MAN, ROOT + '/.zarray'))
    shape = np.array(za['shape'])
    gmax = (shape - 1) // CC
    assert za['chunks'] == [CC] * 3 and za['dtype'] == '|u1' and za['compressor'] is None, za

    def label(s, a):
        zj = json.loads(C.read_bytes(MAN, LAB(s) + '/%s.zarr/0/zarr.json' % a))
        sh = zj['shape']
        cs = zj['chunk_grid']['configuration']['chunk_shape']
        inner = tuple(zj['codecs'][0]['configuration']['chunk_shape'])
        out = np.zeros(sh, np.uint8)
        for i in range(-(-sh[0] // cs[0])):
            for j in range(-(-sh[1] // cs[1])):
                blk = C.read_shard_v3(C.read_bytes(MAN, LAB(s) + '/%s.zarr/0/c/%d/%d' % (a, i, j)), tuple(cs), inner)
                h = min(cs[0], sh[0] - i * cs[0])
                w = min(cs[1], sh[1] - j * cs[1])
                out[i * cs[0]:i * cs[0] + h, j * cs[1]:j * cs[1] + w] = blk[:h, :w]
        return out > 0
    order = np.random.default_rng(SEED).permutation(len(SEGS))
    chosen = []
    skipped = []
    new = set()
    allc = set()
    rows = {'points_zyx': [], 'label': [], 'scribble_id': [], 'scroll': [], 'grown': []}
    for k in order:
        s = SEGS[int(k)]
        rng = np.random.default_rng(SEED + int(k))
        ink, sup = label(s, 'inklabels'), label(s, 'supervision')
        xyz = np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, MESH(s) + c + '.tif'))).astype(np.float64) for c in 'xyz'])
        H, W = xyz.shape[1:]
        Hc, Wc = ink.shape
        if abs(Hc - H * 20) > 20 or abs(Wc - W * 20) > 20:
            skipped.append(dict(segment=s, reason='A0 size', canvas=[Hc, Wc], grid=[H, W]))
            continue
        T = C.Tifxyz(xyz)
        st = np.ones((5, 5), bool)
        inkm = binary_erosion(ink & sup, st)
        nom = binary_erosion(sup & ~ink, st)
        gy, gx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        vg = T.ok_with_normal(np.stack([gy.ravel().astype(float), gx.ravel().astype(float)])).reshape(H, W)
        cand = []
        for ty in range(0, Hc - TILE + 1, TILE):
            for tx in range(0, Wc - TILE + 1, TILE):
                sl = (slice(ty, ty + TILE), slice(tx, tx + TILE))
                n = TILE * TILE
                gsl = (slice(int((ty + 0.5) * 0.05), int((ty + TILE + 0.5) * 0.05)), slice(int((tx + 0.5) * 0.05), int((tx + TILE + 0.5) * 0.05)))
                if vg[gsl].size and vg[gsl].mean() >= 0.9 and inkm[sl].mean() >= 0.03 and nom[sl].mean() >= 0.2:
                    cand.append((ty, tx))
        if not cand:
            skipped.append(dict(segment=s, reason='no eligible tile'))
            continue
        ty, tx = cand[int(rng.integers(len(cand)))]
        pts = {}
        for name, m in (('ink', inkm), ('no_ink', nom)):
            py, px = np.nonzero(m[ty:ty + TILE, tx:tx + TILE])
            pick = rng.integers(len(py), size=3000)
            yy = ty + py[pick] + rng.uniform(0, 1, 3000)
            xx = tx + px[pick] + rng.uniform(0, 1, 3000)
            gg = np.stack([(yy + 0.5) * 0.05, (xx + 0.5) * 0.05])
            ok = T.ok_with_normal(gg)
            gg = gg[:, ok]
            P = T.pos(gg)
            Nn = T.normal(gg)
            pts[name] = {d: (P + d * Nn)[:, ::-1] for d in (-1, 0, 1)}
        allp = np.concatenate([v for c_ in pts.values() for v in c_.values()])
        lo = np.clip(np.floor((allp - R) / CC).astype(int), 0, gmax)
        hi = np.clip(np.floor((allp + R) / CC).astype(int), 0, gmax)
        ch = set()
        for b in np.unique(np.hstack([lo, hi]), axis=0):
            ch.update(itertools.product(range(b[0], b[3] + 1), range(b[1], b[4] + 1), range(b[2], b[5] + 1)))
        if len(new | (ch - have)) > BUDGET:
            skipped.append(dict(segment=s, reason='budget', new_chunks=len((ch - have) - new)))
            continue
        new |= ch - have
        allc |= ch
        for name in pts:
            for d, v in pts[name].items():
                rows['points_zyx'].append(v.astype(np.float32).tolist())
                rows['label'].append(name)
                rows['scribble_id'].append('%s:%d:%d:%s:%d' % (s, ty, tx, name, d))
                rows['scroll'].append('PHerc0139')
                rows['grown'].append(False)
        chosen.append(dict(segment=s, k=int(k), tile=[ty, tx], n_candidates=len(cand), ink_frac_tile=float(inkm[ty:ty + TILE, tx:tx + TILE].mean()),
                           n_ink=int(len(pts['ink'][0])), n_noink=int(len(pts['no_ink'][0])), n_chunks_tile=len(ch), cum_new=len(new), cum_all=len(allc)))
        print(json.dumps(chosen[-1]), flush=True)
    t = pa.table({'points_zyx': pa.array(rows['points_zyx'], type=pa.list_(pa.list_(pa.float32()))), 'label': rows['label'],
                  'scribble_id': rows['scribble_id'], 'scroll': rows['scroll'], 'grown': rows['grown']})
    pq.write_table(t, out_parquet)
    json.dump({'objects': [{'key': '%s/%d/%d/%d' % ((ROOT,) + c), 'bytes': None} for c in sorted(new)]}, open(out_ct, 'w'), indent=1)
    json.dump(dict(root=ROOT, chosen=chosen, skipped=skipped, n_new=len(new), n_all=len(allc), n_reused=len(allc - new),
                   est_new_bytes=len(new) * CC ** 3, all_chunks=sorted([list(c) for c in allc])), open(out_plan, 'w'), indent=1)
    print(json.dumps(dict(n_tiles=len(chosen), n_new_chunks=len(new), n_reused=len(allc - new), est_new_bytes=len(new) * CC ** 3, skipped=skipped)))

elif mode == 'zarr':
    plan_json, mspec, ctspec, out_zarr, pa_dir = sys.argv[2:7]
    sys.path.insert(0, pa_dir)
    import pyarrow.parquet as pq
    MAN = C.manifest([mspec])
    CTM = C.manifest(ctspec.split(','))
    P = json.load(open(plan_json))
    lvl = os.path.join(out_zarr, '0')
    os.makedirs(lvl, exist_ok=True)
    open(os.path.join(lvl, '.zarray'), 'wb').write(C.read_bytes(MAN, ROOT + '/.zarray'))
    open(os.path.join(out_zarr, '.zgroup'), 'w').write('{"zarr_format": 2}')
    pairs = []
    for c in P['all_chunks']:
        key = '%s/%d/%d/%d' % ((ROOT,) + tuple(c))
        d, o = CTM[key]
        C.read_bytes(CTM, key)
        src = os.path.join(d, key.replace('/', '__'))
        dst = os.path.join(lvl, *map(str, c))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            os.link(src, dst)
        pairs.append((src, dst))
    rng = np.random.default_rng(SEED)
    a2 = all(open(s_, 'rb').read() == open(t_, 'rb').read() for s_, t_ in [pairs[i] for i in rng.choice(len(pairs), 5, replace=False)])
    rd = C.ChunkReader(ROOT, CTM, cache=64)
    t = pq.read_table(os.path.join(os.path.dirname(plan_json), 'p9b_labels.parquet')).to_pydict()
    per = {}
    for pts, lab, sid in zip(t['points_zyx'], t['label'], t['scribble_id']):
        tile = ':'.join(sid.split(':')[:3])
        per.setdefault(tile, {'all': [], 'ink0': []})
        v = [int(rd.block([int(round(q)) for q in p], [int(round(q)) + 1 for q in p])[0, 0, 0]) for p in pts]
        per[tile]['all'] += v
        if lab == 'ink' and sid.endswith(':0'):
            per[tile]['ink0'] += v
    def otsu(x):
        h, _ = np.histogram(x, bins=256, range=(0, 256))
        p = h / max(h.sum(), 1)
        w = np.cumsum(p)
        mu = np.cumsum(p * np.arange(256))
        mt = mu[-1]
        return float(np.argmax((mt * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12))) + 0.5
    a1t = {k: float(np.mean(np.array(v['ink0']) > otsu(np.array(v['all'])))) for k, v in per.items()}
    a1 = float(np.mean(np.concatenate([np.array(v['ink0']) > otsu(np.array(v['all'])) for v in per.values()])))
    print('ZARR', json.dumps(dict(n_links=len(pairs), A2_bytes_equal=a2, A1_ink_on_papyrus=a1, A1_per_tile=a1t, A1_pass=a1 >= 0.6, missing=len(rd.missing))))
