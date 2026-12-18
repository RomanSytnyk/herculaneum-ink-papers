"""Build S9 pseudo-labels from the PHerc0814 reader maps at 1/8 scale.
Use the segment list in data/p9_s1_keys.json or reconstruct it from the index.
See docs/training.md for the tiles and zarr commands.

Usage: python -I 36_p9_labels.py keys1 <index_json> <out_keys>
       python -I 36_p9_labels.py tiles <pyarrow_dir> <dir:manifest>[,<dir:manifest>] <out_plan_json> <out_labels_parquet> <out_ct_keys>
       python -I 36_p9_labels.py zarr <plan_json> <dir:manifest>[,...] <ct_dir:ct_manifest> <out_zarr>
"""
import sys, os, json, re, hashlib, itertools, importlib.util
import numpy as np

SEED = 20261219
R = 168
CC = 128
BUDGET = int(1.5e9) // (CC ** 3)
TILE = 27
INK_T, NO_T = 204, 25
ROOT = 'PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0'
here = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('p3s4_common', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
mode = sys.argv[1]


def segments(index_json):
    raw = open(index_json).read()
    d = json.load(open(index_json))['samples']['PHerc0814']['segments']
    out = []
    for k in sorted(set(re.findall(r'"(PHerc0814/segments/[^"]*/ink-detection/downsampled/[^"]*9\.362um[^"]*reader-v3-tile384-stride192-ds8\.jpg)"', raw))):
        seg = k.split('/')[2]
        ent = [s for sid, s in d.items() if s.get('long_id') == seg or sid == seg][0]
        mesh = [o['path'] for x in ent['data'] if x['type'] == 'tifxyz-transformed' for o in x['origins'] if '9.362um' in o['path']][0]
        out.append(dict(segment=seg, jpg=k, mesh=mesh))
    return out


if mode == 'keys1':
    index_json, out_keys = sys.argv[2:4]
    S = segments(index_json)
    keys = [s['jpg'] for s in S] + [s['mesh'] + c + '.tif' for s in S for c in 'xyz'] + [s['mesh'] + 'meta.json' for s in S] + [ROOT + '/.zarray']
    json.dump({'objects': [{'key': k, 'bytes': None} for k in keys], 'segments': S}, open(out_keys, 'w'), indent=1)
    print(json.dumps(dict(n_segments=len(S), n_keys=len(keys))))

elif mode == 'tiles':
    pa_dir, mspec, out_plan, out_parquet, out_ct = sys.argv[2:7]
    sys.path.insert(0, pa_dir)
    import pyarrow as pa, pyarrow.parquet as pq
    import tifffile, io
    from PIL import Image
    from scipy.ndimage import binary_erosion
    MAN = C.manifest(mspec.split(','))
    S = json.load(open(os.path.join(os.path.dirname(out_ct), 'p9_s1_keys.json')))['segments']
    za = json.loads(C.read_bytes(MAN, ROOT + '/.zarray'))
    shape = np.array(za['shape'])
    grid_max = (shape - 1) // CC
    assert za['chunks'] == [CC] * 3 and za['dtype'] == '|u1' and za['compressor'] is None, za
    order = np.random.default_rng(SEED).permutation(len(S))
    chosen = []
    skipped = []
    all_chunks = set()
    rows = {'points_zyx': [], 'label': [], 'scribble_id': [], 'scroll': [], 'grown': []}
    for k in order:
        s = S[int(k)]
        rng = np.random.default_rng(SEED + int(k))
        img = np.asarray(Image.open(io.BytesIO(C.read_bytes(MAN, s['jpg']))).convert('L'))
        xyz = np.stack([tifffile.imread(io.BytesIO(C.read_bytes(MAN, s['mesh'] + c + '.tif'))).astype(np.float64) for c in 'xyz'])
        H, W = xyz.shape[1:]
        h8, w8 = img.shape
        if abs(h8 - H * 20 / 8) > 1 or abs(w8 - W * 20 / 8) > 1:
            skipped.append(dict(segment=s['segment'], reason='A0 size', jpg=[h8, w8], grid=[H, W]))
            continue
        T = C.Tifxyz(xyz)
        ii, jj = np.meshgrid(np.arange(h8), np.arange(w8), indexing='ij')
        g = np.stack([(8 * ii.ravel() + 3.5 + 0.5) * 0.05, (8 * jj.ravel() + 3.5 + 0.5) * 0.05])
        valid = T.ok_with_normal(g).reshape(h8, w8)
        hi_t, lo_t = np.percentile(img[valid], [99, 50])                       # deviation D-P9-1: per-segment quantiles
        ink = binary_erosion(img >= hi_t, np.ones((3, 3), bool)) & valid
        no = binary_erosion(img <= lo_t, np.ones((3, 3), bool)) & valid
        cand = []
        for ty in range(0, h8 - TILE + 1, TILE):
            for tx in range(0, w8 - TILE + 1, TILE):
                sl = (slice(ty, ty + TILE), slice(tx, tx + TILE))
                n = TILE * TILE
                if valid[sl].sum() >= 0.9 * n and ink[sl].sum() >= 0.01 * n and no[sl].sum() >= 0.2 * n:
                    cand.append((ty, tx))
        if not cand:
            skipped.append(dict(segment=s['segment'], reason='no eligible tile'))
            continue
        ty, tx = cand[int(rng.integers(len(cand)))]
        pts = {}
        for name, m in (('ink', ink), ('no_ink', no)):
            cy, cx = np.nonzero(m[ty:ty + TILE, tx:tx + TILE])
            cy = cy + ty
            cx = cx + tx
            pick = rng.integers(len(cy), size=3000)
            py = 8 * cy[pick] + rng.uniform(0, 8, 3000)
            px = 8 * cx[pick] + rng.uniform(0, 8, 3000)
            gg = np.stack([(py + 0.5) * 0.05, (px + 0.5) * 0.05])
            ok = T.ok_with_normal(gg)
            gg = gg[:, ok]
            P = T.pos(gg)
            Nn = T.normal(gg)
            pts[name] = {d: (P + d * Nn)[:, ::-1] for d in (-1, 0, 1)}
        allp = np.concatenate([v for c_ in pts.values() for v in c_.values()])
        lo = np.floor((allp - R) / CC).astype(int)
        hi = np.floor((allp + R) / CC).astype(int)
        boxes = np.unique(np.hstack([np.clip(lo, 0, grid_max), np.clip(hi, 0, grid_max)]), axis=0)
        ch = set()
        for b in boxes:
            ch.update(itertools.product(range(b[0], b[3] + 1), range(b[1], b[4] + 1), range(b[2], b[5] + 1)))
        if len(all_chunks | ch) > BUDGET:
            skipped.append(dict(segment=s['segment'], reason='budget', new_chunks=len(ch - all_chunks)))
            continue
        all_chunks |= ch
        for name in pts:
            for d, v in pts[name].items():
                rows['points_zyx'].append(v.astype(np.float32).tolist())
                rows['label'].append(name)
                rows['scribble_id'].append('%s:%d:%d:%s:%d' % (s['segment'], ty, tx, name, d))
                rows['scroll'].append('PHerc0814')
                rows['grown'].append(False)
        chosen.append(dict(segment=s['segment'], k=int(k), tile_ds8=[ty, tx], n_candidates=len(cand), thr_ink=float(hi_t), thr_noink=float(lo_t), n_ink=int(len(pts['ink'][0])),
                           n_noink=int(len(pts['no_ink'][0])), n_chunks_tile=len(ch), cum_chunks=len(all_chunks)))
        print(json.dumps(chosen[-1]), flush=True)
    t = pa.table({'points_zyx': pa.array(rows['points_zyx'], type=pa.list_(pa.list_(pa.float32()))), 'label': rows['label'],
                  'scribble_id': rows['scribble_id'], 'scroll': rows['scroll'], 'grown': rows['grown']})
    pq.write_table(t, out_parquet)
    chunks = sorted(all_chunks)
    json.dump({'objects': [{'key': '%s/%d/%d/%d' % ((ROOT,) + c), 'bytes': None} for c in chunks]}, open(out_ct, 'w'), indent=1)
    json.dump(dict(root=ROOT, shape=shape.tolist(), R=R, budget_chunks=BUDGET, chosen=chosen, skipped=skipped, n_chunks=len(chunks),
                   est_bytes=len(chunks) * CC ** 3, n_label_points=int(sum(len(p) for p in rows['points_zyx']))), open(out_plan, 'w'), indent=1)
    print(json.dumps(dict(n_tiles=len(chosen), n_chunks=len(chunks), est_bytes=len(chunks) * CC ** 3, skipped=skipped)))

elif mode == 'zarr':
    plan_json, mspec, ctspec, out_zarr = sys.argv[2:6]
    MAN = C.manifest(mspec.split(','))
    CTM = C.manifest([ctspec])
    lvl = os.path.join(out_zarr, '0')
    os.makedirs(lvl, exist_ok=True)
    open(os.path.join(lvl, '.zarray'), 'wb').write(C.read_bytes(MAN, ROOT + '/.zarray'))
    open(os.path.join(out_zarr, '.zgroup'), 'w').write('{"zarr_format": 2}')
    n = 0
    keys = []
    for key, (d, o) in CTM.items():
        if not key.startswith(ROOT + '/') or 'error' in o:
            continue
        C.read_bytes(CTM, key)                                                        # SHA check
        cz, cy, cx = key[len(ROOT) + 1:].split('/')
        dst = os.path.join(lvl, cz, cy, cx)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        src = os.path.join(d, key.replace('/', '__'))
        if not os.path.exists(dst):
            os.link(src, dst)
        n += 1
        keys.append((src, dst))
    rng = np.random.default_rng(SEED)
    a2 = all(open(s, 'rb').read() == open(t_, 'rb').read() for s, t_ in [keys[i] for i in rng.choice(len(keys), 5, replace=False)])
    # A1: ink labels (d = 0) on papyrus, per tile Otsu over CT at all label points of the tile
    P = json.load(open(plan_json))
    rd = C.ChunkReader(ROOT, CTM, cache=64)
    sys.path.insert(0, os.environ.get('P9_PYARROW', 'external/pyarrow'))
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(os.path.dirname(plan_json), 'p9_labels.parquet')).to_pydict()
    per = {}
    for pts, lab, sid in zip(t['points_zyx'], t['label'], t['scribble_id']):
        tile = ':'.join(sid.split(':')[:3])
        per.setdefault(tile, {'all': [], 'ink0': []})
        v = []
        for p in pts:
            z, y, x = (int(round(c)) for c in p)
            v.append(int(rd.block([z, y, x], [z + 1, y + 1, x + 1])[0, 0, 0]))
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
    a1 = {tile: float(np.mean(np.array(v['ink0']) > otsu(np.array(v['all'])))) for tile, v in per.items()}
    allink = float(np.mean(np.concatenate([np.array(v['ink0']) > otsu(np.array(v['all'])) for v in per.values()])))
    print('ZARR', json.dumps(dict(n_links=n, A2_bytes_equal=a2, A1_ink_on_papyrus=allink, A1_per_tile=a1, A1_pass=allink >= 0.6, missing=len(rd.missing))))
