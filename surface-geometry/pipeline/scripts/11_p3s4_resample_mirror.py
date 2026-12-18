"""Resample the native scan onto the 2.4 µm training grid.
Usage: python -I 11_p3s4_resample_mirror.py build <plan.json> <scroll> <out_root.zarr> <dir:manifest> [...]
       python -I 11_p3s4_resample_mirror.py anchor <plan.json> <scroll> <out_root.zarr> <thin_dir:manifest> [...]
plan.json: {"scrolls": {name: {"A": 3x4, "corr_xyz": [..], "nat_root": .., "thin_root": .., "thin_shape": [z,y,x], "thin_chunks": [[cz,cy,cx],..]}}}"""
import sys, os, json, hashlib, itertools
import numpy as np
from scipy.ndimage import map_coordinates
mode, plan_json, scroll, out_root = sys.argv[1:5]
S = json.load(open(plan_json))['scrolls'][scroll]
A = np.array(S['A'])
corr = np.array(S['corr_xyz'])
MAN = {}
for a in sys.argv[5:]:
    d, m = a.split(':')
    for o in json.load(open(m))['objects']:
        MAN[o['key']] = (d, o)
_c = {}
def chunk(root, k):
    key = '%s/%d/%d/%d' % ((root,) + tuple(k))
    if key not in _c:
        if len(_c) > 400:
            _c.pop(next(iter(_c)))
        if key not in MAN:
            _c[key] = None
        else:
            d, o = MAN[key]
            data = open(os.path.join(d, key.replace('/', '__')), 'rb').read()
            assert hashlib.sha256(data).hexdigest() == o['sha256'], key
            _c[key] = np.frombuffer(data, np.uint8).reshape(128, 128, 128)
    return _c[key]


def resample_chunk(k):
    """Thin chunk k=(cz,cy,cx) -> uint8 128^3 sampled from the native scan, or None if a native chunk is missing."""
    lo = np.array(k) * 128
    cor = np.array(list(itertools.product(*[(lo[i], lo[i] + 127) for i in range(3)])), float)[:, ::-1]      # thin xyz corners
    nat = cor @ A[:, :3].T + A[:, 3] + corr
    nlo = np.floor(nat.min(0)).astype(int) - 1
    nhi = np.ceil(nat.max(0)).astype(int) + 1   # xyz
    c0 = nlo[::-1] // 128
    c1 = nhi[::-1] // 128
    B = np.zeros(tuple((c1 - c0 + 1) * 128), np.uint8)
    for kk in itertools.product(*[range(c0[i], c1[i] + 1) for i in range(3)]):
        a = chunk(S['nat_root'], kk)
        if a is None:
            return None
        o = (np.array(kk) - c0) * 128
        B[o[0]:o[0] + 128, o[1]:o[1] + 128, o[2]:o[2] + 128] = a
    out = np.empty((128, 128, 128), np.uint8)
    yy, xx = np.meshgrid(np.arange(128) + lo[1], np.arange(128) + lo[2], indexing='ij')
    for i in range(128):
        p = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, lo[0] + i)], 1).astype(np.float64) @ A[:, :3].T + A[:, 3] + corr   # native xyz
        v = map_coordinates(B, (p[:, ::-1] - c0 * 128).T, order=1, mode='nearest')
        out[i] = np.clip(np.rint(v), 0, 255).astype(np.uint8).reshape(128, 128)
    return out


if mode == 'build':
    lvl = os.path.join(out_root, '0')
    os.makedirs(lvl, exist_ok=True)
    json.dump(dict(zarr_format=2, shape=S['thin_shape'], chunks=[128] * 3, dtype='|u1', compressor=None, filters=None, order='C', fill_value=0,
                   dimension_separator='/'), open(os.path.join(lvl, '.zarray'), 'w'))
    json.dump(dict(zarr_format=2), open(os.path.join(out_root, '.zgroup'), 'w'))
    done = 0
    skipped = []
    for n, k in enumerate(S['thin_chunks']):
        p = os.path.join(lvl, str(k[0]), str(k[1]), str(k[2]))
        if os.path.exists(p) and os.path.getsize(p) == 128 ** 3:
            done += 1
            continue
        a = resample_chunk(k)
        if a is None:
            skipped.append(k)
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        a.tofile(p + '.part')
        os.replace(p + '.part', p)
        done += 1
        if n % 100 == 0:
            print(n, '/', len(S['thin_chunks']), flush=True)
    json.dump(dict(written=done, skipped=skipped), open(os.path.join(out_root, 'build_index.json'), 'w'))
    print('MIRROR_DONE written', done, 'skipped', len(skipped))
elif mode == 'anchor':      # compare resampled-native chunks with the real thin chunks (must be on disk): NCC, and NCC after 4x pooling
    res = []
    for k in S['anchor_chunks']:
        a = resample_chunk(k)
        t = chunk(S['thin_root'], k)
        if a is None or t is None:
            res.append(dict(chunk=k, status='missing'))
            continue
        def ncc(x, y):
            x = x - x.mean()
            y = y - y.mean()
            return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
        pool = lambda v: v.astype(np.float32).reshape(32, 4, 32, 4, 32, 4).mean((1, 3, 5))           # noqa: E731
        res.append(dict(chunk=k, ncc_full=ncc(a.astype(np.float32), t.astype(np.float32)), ncc_pooled4=ncc(pool(a), pool(t)),
                        mean_resampled=float(a.mean()), mean_thin=float(t.mean()), std_resampled=float(a.std()), std_thin=float(t.std())))
        print(json.dumps(res[-1]), flush=True)
    json.dump(res, open(out_root, 'w'), indent=1)
