"""P3 stage 4: shared helpers (imported by file path; no side effects on import).

* manifest(dir:manifest ...)      key -> (dir, object); every read checks size + SHA-256 against the manifest
* read_shard_v3(path, shape, inner)  decode one zarr v3 `sharding_indexed` shard (inner chunks: bytes -> blosc), index at end
* Tifxyz(prefix)                   x/y/z.tif grid (scale 0.05): bilinear position and unit normal at grid coords (gy, gx)
* canvas_to_grid(p)                canvas level-0 pixel centre -> grid coordinate, g = (p + 0.5) * 0.05 (inkbench canvasmap rule;
                                   the alternative g = p * 0.05 differs by 0.025 grid = 0.5 canvas px)
* ChunkReader(root, MAN)           raw uint8 128^3 chunks of a zarr v2 level; key absent from manifest or recorded as HTTP 404 -> zeros
* resample_block(rd, A, corr, lo, hi)  thin-grid block [lo, hi) (zyx) sampled from the native scan through x_nat = A[:, :3] x_thin
                                   + A[:, 3] + corr (xyz), trilinear, rint, clip to uint8. Same arithmetic, slice by slice, as
                                   `resample_chunk` in 11_p3s4_resample_mirror.py (anchor A2a checks byte equality).
"""
import os, json, hashlib, itertools
import numpy as np
from scipy.ndimage import map_coordinates

CC = 128


def manifest(specs):
    MAN = {}
    for s in specs:
        d, m = s.split(':', 1)
        for mm in m.split(','):
            for o in json.load(open(mm))['objects']:
                if o['key'] in MAN and 'error' not in MAN[o['key']][1]:
                    continue
                MAN[o['key']] = (d, o)
    return MAN


def read_bytes(MAN, key):
    d, o = MAN[key]
    if 'error' in o:
        raise KeyError(key + ' ' + o['error'])
    data = open(os.path.join(d, key.replace('/', '__')), 'rb').read()
    if len(data) != o['bytes'] or hashlib.sha256(data).hexdigest() != o['sha256']:
        raise ValueError(f'Corrupt object: {key}')
    return data


def read_shard_v3(data, shape, inner=(512, 512)):
    from numcodecs import Blosc
    ny, nx = shape[0] // inner[0], shape[1] // inner[1]
    n = ny * nx
    idx = np.frombuffer(data[-(16 * n + 4):-4], dtype='<u8').reshape(n, 2)
    out = np.zeros(shape, np.uint8)
    bl = Blosc()
    for k, (off, nb) in enumerate(idx):
        if off == 2 ** 64 - 1:
            continue
        i, j = divmod(k, nx)
        out[i * inner[0]:(i + 1) * inner[0], j * inner[1]:(j + 1) * inner[1]] = np.frombuffer(bl.decode(data[off:off + nb]), np.uint8).reshape(inner)
    return out


def canvas_to_grid(p, scale=0.05):
    return (np.asarray(p, np.float64) + 0.5) * scale


class Tifxyz:
    def __init__(self, xyz):                      # xyz: (3, H, W) float64 in x, y, z order (thin voxels); invalid = -1
        self.X = xyz
        self.valid = (xyz[2] != -1) & (xyz[0] > 0) & np.isfinite(xyz).all(0)

    def ok(self, g):                              # g: (2, N) grid coords (gy, gx); every bilinear neighbour valid
        H, W = self.valid.shape
        y0 = np.floor(g[0]).astype(int)
        x0 = np.floor(g[1]).astype(int)
        inb = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
        y0c = np.clip(y0, 0, H - 2)
        x0c = np.clip(x0, 0, W - 2)
        v = self.valid
        return inb & v[y0c, x0c] & v[y0c + 1, x0c] & v[y0c, x0c + 1] & v[y0c + 1, x0c + 1]

    def pos(self, g):                             # -> (N, 3) xyz
        return np.stack([map_coordinates(self.X[c], g, order=1, mode='nearest') for c in range(3)], 1)

    def ok_with_normal(self, g):
        o = self.ok(g)
        for dy, dx in ((-.5, 0), (.5, 0), (0, -.5), (0, .5)):
            o &= self.ok(g + np.array([[dy], [dx]]))
        return o

    def normal(self, g):                          # unit normal (N, 3) xyz = d/dgx x d/dgy (sign = grid handedness)
        du = self.pos(g + [[0], [.5]]) - self.pos(g - [[0], [.5]])
        dv = self.pos(g + [[.5], [0]]) - self.pos(g - [[.5], [0]])
        n = np.cross(du, dv)
        return n / np.linalg.norm(n, axis=1, keepdims=True)


class ChunkReader:
    def __init__(self, root, MAN, cache=600):
        self.root = root
        self.MAN = MAN
        self.c = {}
        self.cap = cache
        self.missing = set()

    def chunk(self, k):
        k = tuple(int(v) for v in k)
        if k not in self.c:
            if len(self.c) > self.cap:
                self.c.pop(next(iter(self.c)))
            key = '%s/%d/%d/%d' % ((self.root,) + k)
            ent = self.MAN.get(key)
            if ent is None or ('error' in ent[1] and '404' in ent[1]['error']):
                self.c[k] = None
                if ent is None:
                    self.missing.add(k)
            else:
                self.c[k] = np.frombuffer(read_bytes(self.MAN, key), np.uint8).reshape(CC, CC, CC)
        return self.c[k]

    def block(self, lo, hi):                      # zyx [lo, hi); absent chunk -> 0
        lo = np.asarray(lo, np.int64)
        hi = np.asarray(hi, np.int64)
        out = np.zeros(tuple(hi - lo), np.uint8)
        c0 = np.floor_divide(lo, CC)
        c1 = np.floor_divide(hi - 1, CC)
        for k in itertools.product(*[range(c0[i], c1[i] + 1) for i in range(3)]):
            if min(k) < 0:
                continue
            a = self.chunk(k)
            if a is None:
                continue
            g0 = np.maximum(lo, np.array(k) * CC)
            g1 = np.minimum(hi, (np.array(k) + 1) * CC)
            out[tuple(slice(g0[i] - lo[i], g1[i] - lo[i]) for i in range(3))] = a[tuple(slice(g0[i] - k[i] * CC, g1[i] - k[i] * CC) for i in range(3))]
        return out


def native_box(A, corr, lo, hi):
    """native zyx integer box covering the native images of thin block [lo, hi) (+-1 for trilinear support)."""
    cor = np.array(list(itertools.product(*[(lo[i], hi[i] - 1) for i in range(3)])), float)[:, ::-1]
    nat = cor @ A[:, :3].T + A[:, 3] + corr
    return (np.floor(nat.min(0)).astype(int) - 1)[::-1], (np.ceil(nat.max(0)).astype(int) + 2)[::-1]


def resample_block(rd, A, corr, lo, hi):
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    nlo, nhi = native_box(A, corr, lo, hi)
    c0 = np.floor_divide(nlo, CC)
    c1 = np.floor_divide(nhi - 1, CC)
    B = rd.block(c0 * CC, (c1 + 1) * CC)          # whole chunks, as in 11 (same index origin c0 * 128)
    sh = hi - lo
    out = np.empty(tuple(sh), np.uint8)
    yy, xx = np.meshgrid(np.arange(sh[1]) + lo[1], np.arange(sh[2]) + lo[2], indexing='ij')
    for i in range(sh[0]):
        p = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, lo[0] + i)], 1).astype(np.float64) @ A[:, :3].T + A[:, 3] + corr
        v = map_coordinates(B, (p[:, ::-1] - c0 * CC).T, order=1, mode='nearest')
        out[i] = np.clip(np.rint(v), 0, 255).astype(np.uint8).reshape(sh[1], sh[2])
    return out


def chunks_of_box(lo, hi):
    c0 = np.floor_divide(np.asarray(lo), CC)
    c1 = np.floor_divide(np.asarray(hi) - 1, CC)
    return set(itertools.product(*[range(int(c0[i]), int(c1[i]) + 1) for i in range(3)]))


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    s = allv[order]
    r = np.arange(1, len(allv) + 1, dtype=np.float64)
    _, start, cnt = np.unique(s, return_index=True, return_counts=True)
    for a, c in zip(start, cnt):
        r[a:a + c] = r[a:a + c].mean()
    ranks = np.empty(len(allv))
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
