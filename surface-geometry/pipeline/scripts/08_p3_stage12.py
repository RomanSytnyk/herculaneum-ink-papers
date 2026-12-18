"""Measure the residual alignment error after applying the published affine transform.
Usage: python -I 08_p3_stage12.py <cubes.json> <out_json> <ct_dir:manifest> [<ct_dir:manifest> ...]"""
import sys, json, os, hashlib, itertools
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
cubes_json, out_json = sys.argv[1:3]
DIRS = [a.split(':') for a in sys.argv[3:]]
MAN = {}
for d, m in DIRS:
    for o in json.load(open(m))['objects']:
        MAN[o['key']] = (d, o)
J = json.load(open(cubes_json))
TF = J['transforms']


def chunk(key):
    d, o = MAN[key]
    data = open(os.path.join(d, key.replace('/', '__')), 'rb').read()
    assert hashlib.sha256(data).hexdigest() == o['sha256'] and len(data) == 128 ** 3, key
    return np.frombuffer(data, np.uint8).reshape(128, 128, 128)


def block(root, ks):
    ks = np.array(ks)
    lo = ks.min(0)
    hi = ks.max(0)
    B = np.zeros(tuple((hi - lo + 1) * 128), np.uint8)
    for k in itertools.product(*[range(lo[i], hi[i] + 1) for i in range(3)]):
        key = '%s/%d/%d/%d' % ((root,) + k)
        if key in MAN:
            o = (np.array(k) - lo) * 128
            B[o[0]:o[0] + 128, o[1]:o[1] + 128, o[2]:o[2] + 128] = chunk(key)
    return B, lo * 128


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def find_shift(P, Nb):
    """P: 48^3 (zyx), Nb: 64^3 native block (zyx), central 48 = [8:56]. Returns best shift (zyx) and NCC."""
    best = (-2, None)
    for s in itertools.product(range(-4, 5), repeat=3):
        v = ncc(P, Nb[8 + s[0]:56 + s[0], 8 + s[1]:56 + s[1], 8 + s[2]:56 + s[2]].astype(np.float32))
        if v > best[0]:
            best = (v, s)
    g = np.stack(np.meshgrid(*[np.arange(8, 56)] * 3, indexing='ij')).astype(np.float64)
    fb = (best[0], np.array(best[1], float))
    for dlt in itertools.product((-1, -0.5, 0, 0.5, 1), repeat=3):
        s = np.array(best[1], float) + np.array(dlt)
        if np.any(np.abs(s) > 4.5):
            continue
        v = ncc(P, map_coordinates(Nb.astype(np.float32), (g + s[:, None, None, None]).reshape(3, -1), order=1, mode='nearest').reshape(48, 48, 48))
        if v > fb[0]:
            fb = (v, s)
    return fb


OFF = np.array(list(itertools.product((-0.375, -0.125, 0.125, 0.375), repeat=3)))


def pooled(tf, cn, thin_root, thin_chunks, order_xyz=True):
    A = np.array(tf['A'])
    M = A[:, :3]
    t = A[:, 3]
    Mi = np.linalg.inv(M)
    B, org = block(thin_root, thin_chunks)                                   # zyx
    gz, gy, gx = np.meshgrid(*[np.arange(-24, 24)] * 3, indexing='ij')
    acc = np.zeros(gz.size, np.float64)
    inside = np.ones(gz.size, bool)
    base = np.stack([gx.ravel() + cn[0], gy.ravel() + cn[1], gz.ravel() + cn[2]], 1).astype(np.float64)     # native xyz
    for o in OFF:
        nat = base + o
        if order_xyz:
            th = (nat - t) @ Mi.T
            zyx = th[:, ::-1]
        else:                                                                # control: matrix read as acting on (z, y, x)
            zyx = (nat[:, ::-1] - t) @ Mi.T
        c = (zyx - org).T
        inside &= np.all((c >= 0) & (c <= (np.array(B.shape) - 1)[:, None]), axis=0)
        acc += map_coordinates(B, c, order=1, mode='nearest')
    return (acc / len(OFF)).reshape(48, 48, 48).astype(np.float32), float(inside.mean())


res = []
for ci, c in enumerate(J['cubes']):
    tf = TF[c['scroll']]
    cn = np.array(c['centre_nat_xyz'])
    kn = np.array(c['nat_chunks'])
    Nfull, norg = block(tf['nat_root'], c['nat_chunks'])
    lo = (cn - 32)[::-1] - norg
    Nb = Nfull[lo[0]:lo[0] + 64, lo[1]:lo[1] + 64, lo[2]:lo[2] + 64]
    assert Nb.shape == (64, 64, 64), Nb.shape
    P, ins = pooled(tf, cn, tf['thin_root'], c['thin_chunks'])
    r = dict(scroll=c['scroll'], centre_nat_xyz=c['centre_nat_xyz'], thin_inside=ins, native_zero_frac=float((Nb == 0).mean()), thin_zero_frac=float((P == 0).mean()),
             ncc_zero_shift=ncc(P, Nb[8:56, 8:56, 8:56].astype(np.float32)))
    v, s = find_shift(P, Nb)
    r.update(ncc_max=v, shift_zyx=[float(x) for x in s], max_abs_shift=float(np.abs(s).max()))
    if ci == 0:                                                              # anchors 1-3 on the first cube
        A = np.array(tf['A'])
        p = np.array([1234.5, 2345.25, 3456.75])
        q = A[:, :3] @ p + A[:, 3]
        r['anchor3_roundtrip'] = float(np.abs(np.linalg.inv(A[:, :3]) @ (q - A[:, 3]) - p).max())
        Palt, insalt = pooled(tf, cn, tf['thin_root'], c['thin_chunks'], order_xyz=False)
        r['anchor1_alt_inside'] = insalt
        r['anchor1_alt_ncc_max'] = find_shift(Palt, Nb)[0] if insalt > 0.5 else None
        g = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing='ij')).astype(np.float64)
        true = np.array([1.5, -2.0, 0.5])
        Ns = map_coordinates(Nb.astype(np.float32), (g + true[:, None, None, None]).reshape(3, -1), order=1, mode='nearest').reshape(64, 64, 64)
        v2, s2 = find_shift(Nb[8:56, 8:56, 8:56].astype(np.float32), Ns)
        r['anchor2_recovered'] = [float(x) for x in s2]
        r['anchor2_expected'] = (-true).tolist()
    # stage 2: blur sigma
    g = np.stack(np.meshgrid(*[np.arange(8, 56)] * 3, indexing='ij')).astype(np.float64)
    Nbest = map_coordinates(Nb.astype(np.float32), (g + s[:, None, None, None]).reshape(3, -1), order=1, mode='nearest').reshape(48, 48, 48)
    sig = [(ncc(gaussian_filter(P, sg) if sg > 0 else P, Nbest), sg) for sg in np.arange(0, 2.01, 0.1)]
    bs = max(sig)
    r.update(blur_sigma=float(bs[1]), ncc_at_blur=float(bs[0]), ncc_gain_blur=float(bs[0] - sig[0][0]),
                            hf_ratio=float(np.std(Nbest - gaussian_filter(Nbest, 1.0)) / np.std(Nbest) / (np.std(P - gaussian_filter(P, 1.0)) / np.std(P))))
    res.append(r)
    print(json.dumps(r), flush=True)
ok = [r for r in res]
summ = dict(n=len(res), h1_pass=int(sum((r['ncc_max'] >= 0.3) and (r['max_abs_shift'] <= 1.0) for r in res)),
            median_max_shift={s: float(np.median([r['max_abs_shift'] for r in res if r['scroll'] == s])) for s in ('PHerc0139', 'PHerc0814')},
            median_shift_zyx={s: np.median([r['shift_zyx'] for r in res if r['scroll'] == s], axis=0).tolist() for s in ('PHerc0139', 'PHerc0814')},
            ncc_max=[round(r['ncc_max'], 3) for r in res], blur_sigma=[r['blur_sigma'] for r in res])
print(json.dumps(summ))
json.dump(dict(summary=summ, cubes=res), open(out_json, 'w'), indent=1)
