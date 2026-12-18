"""Trace sheets and project reader scores into a CT volume. See docs/inference.md."""
import sys, os, json, time, math, importlib.util
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = lambda *p: os.path.join(ROOT, *p)
sp = importlib.util.spec_from_file_location('por', os.path.join(HERE, '72_orientation_rule.py'))
POR = importlib.util.module_from_spec(sp)
sp.loader.exec_module(POR)
C = POR.C
THR, SW, G, R, T384, NLAY = 0.2, 12.0, 257, 128, 384, 17
OFF = np.arange(8, -9, -1, dtype=np.float64)              # layer j <-> offset 8-j along the outward normal (A0 on 0841 and 1447)
SEED_STEP, MIN_VALID, CLAIM = 16, 2000, 2
gy_, gx_ = np.meshgrid(np.arange(G) - R, np.arange(G) - R, indexing='ij')
RING = [np.argwhere(np.maximum(abs(gy_), abs(gx_)) == r) for r in range(R + 1)]
WUV = np.clip(1.0 - np.sqrt(gy_ ** 2 + gx_ ** 2) / (R + 1), 0, 1)


def quantize(prob):
    if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise ValueError('Invalid m7 probabilities')
    return np.rint(prob * 255).astype(np.uint8)


def decode(encoded, shape):
    if encoded.dtype != np.uint8 or encoded.shape != shape:
        raise ValueError('Expected one byte per CT voxel')
    return encoded.astype(np.float32) / 255.0


def arg(k, d=None, n=1):
    if k not in sys.argv:
        return d
    i = sys.argv.index(k)
    v = sys.argv[i + 1:i + 1 + n]
    return v[0] if n == 1 else v


# ---------------- models (loaded lazily) ----------------
def external(*parts):
    return os.path.join(os.environ.get('INK_ASSETS', ROOT), *parts)


def verify_asset(path, digest):
    import hashlib
    with open(path, 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError('Unexpected SHA-256 for ' + str(path))


_M = {}
def reader_fn(device):
    if 'reader' in _M:
        return _M['reader']
    import types
    os.environ['HF_HUB_OFFLINE'] = '1'
    TP = external('thirdparty_p1v2', 'src', 'villa_47a9c37')
    sys.path.insert(0, os.path.join(TP, 'ink-detection'))
    sys.path.insert(1, os.path.join(TP, 'vesuvius', 'src'))
    stub = types.ModuleType('vesuvius')
    stub.__path__ = [os.path.join(TP, 'vesuvius', 'src', 'vesuvius')]
    sys.modules['vesuvius'] = stub
    import torch
    from koine_machines.inference import infer as KI
    from vesuvius.image_proc.intensity.normalization import normalize_robust
    WP = external('thirdparty_p1v2', 'reader_v3_hf', 'reader-v3.pth')
    verify_asset(WP, 'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a')
    bundle = KI.build_repo_training_model_bundle(torch.load(WP, map_location='cpu', weights_only=True), WP)
    dev = torch.device(device)
    model = bundle.model.to(dev).eval()
    def run(tiles):                                       # list of (17,384,384) float32 -> list of (384,384) prob
        x = torch.from_numpy(np.stack([normalize_robust(t) for t in tiles])[:, None]).to(dev)
        with torch.inference_mode():
            p, _ = KI.logits_to_probabilities(model(x), image_hw=(T384, T384), logged_resize=True)
        return list(p[:, 0].float().cpu().numpy())
    _M['reader'] = run
    return run


def m7_fn(device, patch=128):
    if 'm7' in _M:
        return _M['m7']
    sys.path.insert(0, external('thirdparty_m7', 'src', 'dna_v0.4.4'))
    import torch
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    verify_asset(external('thirdparty_m7', 'files', 'plans.json'), '5358b6973982815b727384d8ed3d6ef86db047c07ff00d85f8ae390f07c49fbc')
    verify_asset(external('thirdparty_m7', 'files', 'fold_0__checkpoint_best.pth'), '17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e')
    plans = json.load(open(external('thirdparty_m7', 'files', 'plans.json')))
    cfg = plans['configurations']['3d_fullres']
    ak = dict(cfg['architecture']['arch_kwargs'])
    ak.update(conv_op=torch.nn.Conv3d, norm_op=torch.nn.InstanceNorm3d, dropout_op=None, nonlin=torch.nn.LeakyReLU)
    net = ResidualEncoderUNet(input_channels=1, num_classes=2, deep_supervision=False, **ak)
    from numpy._core.multiarray import scalar as _npscalar
    SAFE = [_npscalar, np.dtype] + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith('DType')]
    with torch.serialization.safe_globals(SAFE):
        ck = torch.load(external('thirdparty_m7', 'files', 'fold_0__checkpoint_best.pth'), map_location='cpu', weights_only=True)
    net.load_state_dict(ck['network_weights'], strict=True)
    del ck
    dev = torch.device(device)
    net = net.to(dev).eval()
    FG = plans['foreground_intensity_properties_per_channel']['0']
    LO, HI, MU, SD = FG['percentile_00_5'], FG['percentile_99_5'], FG['mean'], FG['std']
    def steps(size, tile, step=0.5):
        n = int(np.ceil((size - tile) / (tile * step))) + 1
        return [0] if n == 1 else [int(np.round((size - tile) / (n - 1) * i)) for i in range(n)]
    t = np.zeros((patch,) * 3, np.float32)
    c = patch // 2
    t[c, c, c] = 1
    GW = gaussian_filter(t, [patch / 8] * 3, 0, mode='constant', cval=0)
    GW = GW / GW.max() * 10
    GW[GW == 0] = GW[GW != 0].min()
    GW = GW.astype(np.float32)
    def run(raw):                                         # (S,S,S) uint8 -> surface prob float32
        x = ((np.clip(raw.astype(np.float32), LO, HI) - MU) / SD).astype(np.float32)
        acc = np.zeros((2,) + x.shape, np.float32)
        ws = np.zeros(x.shape, np.float32)
        for z0 in steps(x.shape[0], patch):
            for y0 in steps(x.shape[1], patch):
                for x0 in steps(x.shape[2], patch):
                    tt = torch.from_numpy(np.ascontiguousarray(x[z0:z0 + patch, y0:y0 + patch, x0:x0 + patch]))[None, None].to(dev)
                    with torch.inference_mode():
                        lg = net(tt)[0].float().cpu().numpy()
                    sl = (slice(z0, z0 + patch), slice(y0, y0 + patch), slice(x0, x0 + patch))
                    acc[(slice(None),) + sl] += lg * GW
                    ws[sl] += GW
        lg = acc / ws
        e = np.exp(lg - lg.max(0))
        return (e[1] / e.sum(0)).astype(np.float32)
    _M['m7'] = run
    return run


# ---------------- volume access ----------------
class ZarrVol:
    def __init__(self, path):
        import zarr
        a = zarr.open(path, mode='r')
        self.a = a['0'] if hasattr(a, 'keys') and '0' in a else a
        if self.a.dtype != np.uint8 or self.a.ndim != 3:
            raise ValueError('Expected a Z,Y,X array of uint8 CT samples')
        self.shape = tuple(self.a.shape)
    def block(self, lo, hi):
        lo = np.asarray(lo)
        hi = np.asarray(hi)
        out = np.zeros(tuple(hi - lo), np.uint8)
        a0 = np.maximum(lo, 0)
        a1 = np.minimum(hi, self.shape)
        if (a1 > a0).all():
            out[tuple(slice(a0[i] - lo[i], a1[i] - lo[i]) for i in range(3))] = self.a[tuple(slice(a0[i], a1[i]) for i in range(3))]
        return out


class ManifestVol:
    def __init__(self, root, specs, shape):
        self.rd = C.ChunkReader(root, C.manifest(specs), cache=64)
        self.shape = tuple(int(s) for s in shape)
    def block(self, lo, hi):
        return self.rd.block(lo, hi)


class ArrayVol:                                           # in-memory volume (self-test)
    def __init__(self, a):
        self.a = a
        self.shape = a.shape
    def block(self, lo, hi):
        lo = np.asarray(lo)
        hi = np.asarray(hi)
        out = np.zeros(tuple(hi - lo), np.uint8)
        a0 = np.maximum(lo, 0)
        a1 = np.minimum(hi, self.shape)
        out[tuple(slice(a0[i] - lo[i], a1[i] - lo[i]) for i in range(3))] = self.a[tuple(slice(a0[i], a1[i]) for i in range(3))]
        return out


# ---------------- one crop ----------------
def trace(Pk, s, n0):
    """Height field around seed s along normal n0 (copy of the Vb trace in 70_p1447_icu.py). Returns (W, Q, nl) or None."""
    S = Pk.shape[0]
    e = np.array([1.0, 0, 0]) if abs(n0[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n0, e)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)
    H = np.full((G, G), np.nan)
    H[R, R] = 0.0
    hh = np.arange(-3, 3.01, 0.5)
    for r in range(1, R + 1):
        ij = RING[r]
        Hp = np.pad(H, 1, constant_values=np.nan)
        nb = np.stack([Hp[ij[:, 0] + 1 + da, ij[:, 1] + 1 + db] for da in (-1, 0, 1) for db in (-1, 0, 1)], 1)
        has = np.isfinite(nb).any(1)
        if not has.any():
            break
        ij = ij[has]
        hp = np.nanmedian(nb[has], 1)
        u = (ij[:, 0] - R).astype(float)
        v = (ij[:, 1] - R).astype(float)
        cand = (s[None, :] + u[:, None] * t1[None, :] + v[:, None] * t2[None, :])[:, None, :] + (hp[:, None] + hh[None, :])[:, :, None] * n0[None, None, :]
        inside = ((cand >= 0) & (cand <= S - 1)).all(2)
        val = map_coordinates(Pk, cand.reshape(-1, 3).T, order=1, cval=0).reshape(cand.shape[:2])
        val[~inside] = 0
        am = val.argmax(1)
        acc = val[np.arange(len(am)), am] >= THR
        H[ij[acc, 0], ij[acc, 1]] = hp[acc] + hh[am[acc]]
    W = np.isfinite(H)
    if W.sum() < MIN_VALID:
        return W, None, None
    hs = gaussian_filter(np.where(W, H, 0), 2) / np.maximum(gaussian_filter(W.astype(float), 2), 1e-6)
    hu, hv = np.gradient(hs)
    nl = n0[None, None, :] - hu[..., None] * t1 - hv[..., None] * t2
    nl /= np.linalg.norm(nl, axis=2, keepdims=True)
    Q = s[None, None, :] + gy_[..., None] * t1 + gx_[..., None] * t2 + hs[..., None] * n0
    return W, Q, nl


def process_crop(raw, Pk, reader, slab, log=print, skip=0.0, bsz=4):
    """raw: (S,S,S) uint8 crop; Pk: surface prob in [0,1]. Returns (p_u8, touched, info) at crop resolution.
    skip > 0: a traced patch whose +-CLAIM voxels are less than `skip` new (not yet claimed) is claimed but not read (saves reader calls)."""
    S = raw.shape[0]
    info = {}
    _, _, _, r2c, oi = POR.crop_rules(raw.astype(np.float32), Pk, [], do_r1=False)
    info.update(n_votes=oi.get('n_votes'), votes=oi.get('votes'))
    if r2c is None:
        info['skipped'] = 'no R2c decision'
        return None, None, info
    seeds = []
    for z in range(8, S - 8, SEED_STEP):
        for y in range(8, S - 8, SEED_STEP):
            for x in range(8, S - 8, SEED_STEP):
                g = np.array([z, y, x], float)
                if Pk[z, y, x] < 0.05 and Pk[max(z - 8, 0):z + 9, max(y - 8, 0):y + 9, max(x - 8, 0):x + 9].max() < THR:
                    continue
                n0 = POR.n0_at(Pk, g)
                s = POR.seed_at(Pk, g, n0)
                if s is not None:
                    seeds.append((float(map_coordinates(Pk, s[:, None], order=1)[0]), s, n0))
    seeds.sort(key=lambda q: -q[0])
    info['n_seeds'] = len(seeds)
    claimed = np.zeros(raw.shape, bool)
    acc_p = np.zeros(raw.shape, np.float32)
    acc_w = np.zeros(raw.shape, np.float32)
    rawf = raw.astype(np.float32)
    batch, geo = [], []
    n_patch = 0
    n_skipped = 0
    tlist = np.arange(-slab, slab + 1, dtype=np.float64)
    def flush():
        if not batch:
            return
        for pm, (W, Q, nl) in zip(reader(batch), geo):
            pm = pm[64:64 + G, 64:64 + G]
            m = W & np.isfinite(pm)
            w = WUV[m]
            p = pm[m]
            for t in tlist:
                ix = np.round(Q[m] + t * nl[m]).astype(np.int64)
                ok = ((ix >= 0) & (ix < S)).all(1)
                f = np.ravel_multi_index(ix[ok].T, raw.shape)
                np.add.at(acc_p.reshape(-1), f, w[ok] * p[ok])
                np.add.at(acc_w.reshape(-1), f, w[ok])
        batch.clear()
        geo.clear()
    for _, s, n0 in seeds:
        si = np.round(s).astype(int)
        if claimed[tuple(np.clip(si, 0, S - 1))]:
            continue
        n = n0 if n0 @ r2c > 0 else -n0
        W, Q, nl = trace(Pk, s, n)
        if Q is None:
            claimed[tuple(np.clip(si, 0, S - 1))] = True
            continue
        ix = np.concatenate([np.round(Q[W] + t * nl[W]).astype(np.int64) for t in np.arange(-CLAIM, CLAIM + 1)])
        ix = ix[((ix >= 0) & (ix < S)).all(1)]
        nf = 1.0 - claimed[tuple(ix.T)].mean() if len(ix) else 0.0
        claimed[tuple(ix.T)] = True
        if nf < skip:
            n_skipped += 1
            continue
        tile = np.zeros((NLAY, T384, T384), np.float32)
        for j, o in enumerate(OFF):
            lay = map_coordinates(rawf, (Q + o * nl).reshape(-1, 3).T, order=1, cval=0).reshape(G, G)
            lay[~W] = 0
            tile[j, 64:64 + G, 64:64 + G] = lay
        batch.append(tile)
        geo.append((W, Q, nl))
        n_patch += 1
        if len(batch) == bsz:
            flush()
    flush()
    info['n_patches'] = n_patch
    info['n_skipped_redundant'] = n_skipped
    touched = acc_w > 0
    p = np.zeros(raw.shape, np.uint8)
    p[touched] = np.clip(np.round(acc_p[touched] / acc_w[touched] * 255), 0, 255).astype(np.uint8)
    info['touched_frac'] = float(touched.mean())
    return p, touched, info


# ---------------- lattice, assembly ----------------
def lattice(roi, S):
    st = S // 2
    m = (S - st) // 2
    ax = []
    for a in range(3):
        o = roi[a][0] - m
        v = []
        while o + m < roi[a][1]:
            v.append(o)
            o += st
        ax.append(v)
    return [np.array([z, y, x]) for z in ax[0] for y in ax[1] for x in ax[2]]


def tent(S):
    i = np.arange(S)
    t = np.minimum(i + 1, S - i) / ((S + 1) / 2.0)
    return t


def assemble(out_path, shape, roi, origins, S, work, attrs, CH=128):
    import zarr
    files = [os.path.join(work, 'crop_%d_%d_%d.npz' % tuple(o)) for o in origins]
    for f in files:
        if not os.path.isfile(f):
            meta = f[:-4] + '.json'
            if not os.path.isfile(meta) or not json.load(open(meta)).get('skipped'):
                raise FileNotFoundError('Unfinished crop: ' + f)
    have = [(o, f) for o, f in zip(origins, files) if os.path.exists(f)]
    z = zarr.open(out_path, mode='w-', shape=shape, chunks=(CH,) * 3, dtype='u1', fill_value=0, write_empty_chunks=False)
    z.attrs.update(attrs)
    tw = tent(S)
    last = {}
    for i, (o, _) in enumerate(have):
        lo = np.maximum(o, [r[0] for r in roi])
        hi = np.minimum(o + S, [r[1] for r in roi])
        if (hi <= lo).any():
            continue
        for k in np.ndindex(*tuple((hi - 1) // CH - lo // CH + 1)):
            last[tuple(lo // CH + np.array(k))] = i
    acc = {}
    n_written = 0
    for i, (o, f) in enumerate(have):
        dz = np.load(f)
        p = dz['p'].astype(np.float32) / 255.0
        t = np.unpackbits(dz['t'])[:S ** 3].reshape(S, S, S).astype(bool)
        dz.close()
        w = tw[:, None, None] * tw[None, :, None] * tw[None, None, :] * t
        lo = np.maximum(o, [r[0] for r in roi])
        hi = np.minimum(o + S, [r[1] for r in roi])
        if (hi > lo).all():
            for k in np.ndindex(*tuple((hi - 1) // CH - lo // CH + 1)):
                ck = tuple(lo // CH + np.array(k))
                c0 = np.array(ck) * CH
                c1 = np.minimum(c0 + CH, shape)
                a0 = np.maximum(np.maximum(c0, lo), 0)
                a1 = np.minimum(c1, hi)
                if (a1 <= a0).any():
                    continue
                if ck not in acc:
                    acc[ck] = [np.zeros(tuple(c1 - c0), np.float32), np.zeros(tuple(c1 - c0), np.float32)]
                sc = tuple(slice(a0[j] - c0[j], a1[j] - c0[j]) for j in range(3))
                so = tuple(slice(a0[j] - o[j], a1[j] - o[j]) for j in range(3))
                acc[ck][0][sc] += w[so] * p[so]
                acc[ck][1][sc] += w[so]
        for ck in [c for c, li in last.items() if li == i and c in acc]:
            s_, w_ = acc.pop(ck)
            out = np.zeros(s_.shape, np.uint8)
            m = w_ > 0
            out[m] = np.clip(np.round(s_[m] / w_[m] * 255), 0, 255).astype(np.uint8)
            # keep only the ROI part of edge chunks
            c0 = np.array(ck) * CH
            r0 = np.maximum([r[0] for r in roi], c0)
            r1 = np.minimum([r[1] for r in roi], c0 + s_.shape)
            keep = np.zeros(s_.shape, bool)
            keep[tuple(slice(r0[j] - c0[j], r1[j] - c0[j]) for j in range(3))] = True
            out[~keep] = 0
            if out.any():
                z[tuple(slice(c0[j], c0[j] + s_.shape[j]) for j in range(3))] = out
                n_written += 1
    return n_written


def run_volume(vol, roi, origins, S, work, out_path, m7_cache, device, slab, limit, attrs, log=print, reader=None, m7=None, skip=0.0, bsz=4,
               shard=(0, 1), do_assemble=True):
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    done = 0
    todo = origins[:limit] if limit else origins
    mine = [o for i, o in enumerate(todo) if i % shard[1] == shard[0]]
    for n_, o in enumerate(mine):
        f = os.path.join(work, 'crop_%d_%d_%d.npz' % tuple(o))
        fi = f.replace('.npz', '.json')
        if os.path.exists(f) or os.path.exists(fi):
            raise FileExistsError('Use an empty work directory: ' + f)
        raw = vol.block(o, o + S)
        if hasattr(vol, 'rd') and vol.rd.missing:
            raise FileNotFoundError('Incomplete CT inventory: ' + str(sorted(vol.rd.missing)[:3]))
        if (raw > 0).mean() < 0.01:
            json.dump(dict(skipped='outside scan'), open(fi, 'w'))
            continue
        cf = os.path.join(m7_cache, 'P_%d_%d_%d.npz' % tuple(o)) if m7_cache else None
        if cf and os.path.exists(cf):
            with np.load(cf, allow_pickle=False) as archive:
                if 'lo' in archive:
                    np.testing.assert_array_equal(archive['lo'], o)
                encoded = archive['P']
        else:
            encoded = quantize((m7 or m7_fn(device))(raw))
            if cf:
                os.makedirs(m7_cache, exist_ok=True)
                np.savez_compressed(cf, P=encoded, lo=o)
        Pk = decode(encoded, raw.shape)
        p, touched, info = process_crop(raw, Pk, reader or reader_fn(device), slab, skip=skip, bsz=bsz)
        if p is not None:
            np.savez_compressed(f + '.partial.npz', p=p, t=np.packbits(touched))
            os.replace(f + '.partial.npz', f)
        info['seconds'] = round(time.time() - t0, 1)
        with open(fi, 'w') as stream:
            json.dump(info, stream)
        done += 1
        log('crop', n_ + 1, '/', len(mine), 'origin', o.tolist(), json.dumps(info))
    if hasattr(vol, 'rd'):
        log('missing chunks (absent from manifest):', len(vol.rd.missing))
    if not do_assemble:
        log('shard done', shard, round(time.time() - t0, 1), 's')
        return 0
    nw = assemble(out_path, vol.shape, roi, todo, S, work, attrs)
    log('assembled', nw, 'chunks ->', out_path, round(time.time() - t0, 1), 's')
    return nw


# ---------------- self-test ----------------
def selftest(outdir):
    rng = np.random.default_rng(20261242)
    Z = 256
    S = 160
    slab = 2
    Nt = np.array([0.25, 0.85, -0.46])
    Nt /= np.linalg.norm(Nt)
    off = 5.0
    e1 = np.cross(Nt, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(Nt, e1)
    X = np.stack(np.meshgrid(*[np.arange(Z, dtype=np.float32)] * 3, indexing='ij'), -1)
    c = (Z - 1) / 2.0
    h = (X - c) @ Nt.astype(np.float32) + off
    q = np.mod(h, 16)
    a = (X - c) @ e1.astype(np.float32)
    b = (X - c) @ e2.astype(np.float32)
    del X
    k_sheet = np.floor(h / 16)                                  # sheet index; the inked sheet is k = 0 (through the centre)
    ink = (q < 2.5) & (np.abs(a) < 30) & (np.abs(b) < 30) & (k_sheet == 0)
    V = np.where(q < 7, 150.0, 40.0)
    V[ink] = 210.0
    V = np.clip(gaussian_filter(V, 0.8) + rng.normal(0, 8, V.shape), 1, 255).astype(np.uint8)
    dq = np.mod(q + 8, 16) - 8
    PV = np.exp(-dq ** 2 / (2 * 1.5 ** 2)).astype(np.float32)
    def fake_reader(tiles):                                     # stand-in: ink = bright voxels just OUTWARD of the surface (layer j=7, +1)
        return [np.clip((gaussian_filter(t[7], 2) - 160) / 40, 0, 1) for t in tiles]
    roi = ((48, 208),) * 3
    origins = lattice(roi, S)
    cache = os.path.join(outdir, 'm7cache')
    os.makedirs(cache, exist_ok=True)
    for o in origins:
        Pc = np.pad(PV, S)[tuple(slice(o[j] + S, o[j] + 2 * S) for j in range(3))]
        np.savez_compressed(os.path.join(cache, 'P_%d_%d_%d.npz' % tuple(o)), P=np.round(Pc * 255).astype(np.uint8))
    out = os.path.join(outdir, 'out.zarr')
    work = os.path.join(outdir, 'work')
    run_volume(ArrayVol(V), roi, origins, S, work, out, cache, 'cpu', slab, 0, dict(selftest=True), reader=fake_reader)
    import zarr
    O = zarr.open(out, mode='r')[:].astype(np.float32) / 255.0
    inr = np.zeros(V.shape, bool)
    inr[48:208, 48:208, 48:208] = True
    core = ink & (np.abs(a) < 22) & (np.abs(b) < 22) & inr & (q < 1.5)
    face = (q < 1.5) & inr & ~((np.abs(a) < 40) & (np.abs(b) < 40) & (k_sheet == 0))
    nb = (np.abs(a) < 22) & (np.abs(b) < 22) & inr & ((k_sheet == 1) | (k_sheet == -1)) & (q < 1.5)
    far = inr & (np.abs(dq) > slab + 2.5)
    res = dict(n_crops=len(origins), ink_core_median=float(np.median(O[core])), other_faces_p95=float(np.percentile(O[face], 95)),
               neighbour_sheets_max=float(O[nb].max()), far_from_surface_max=float(O[far].max()), face_written_frac=float((O[(q < 1.5) & inr] > 0).mean()))
    # The inward control samples the gap at layer 9 (offset -1).
    inward = lambda tiles: [np.clip((gaussian_filter(t[9], 2) - 160) / 40, 0, 1) for t in tiles]
    out2 = os.path.join(outdir, 'out_inward.zarr')
    run_volume(ArrayVol(V), roi, origins, S, os.path.join(outdir, 'work_inward'), out2, cache, 'cpu', slab, 0, dict(selftest=True), reader=inward)
    res['inward_reader_ink_core_median'] = float(np.median(zarr.open(out2, mode='r')[:][core]) / 255.0)
    ok = (res['ink_core_median'] >= 0.6 and res['other_faces_p95'] <= 0.2 and res['neighbour_sheets_max'] <= 0.3 and res['far_from_surface_max'] <= 0.05
          and res['inward_reader_ink_core_median'] <= 0.2)
    res['pass'] = bool(ok)
    json.dump(res, open(os.path.join(outdir, 'selftest.json'), 'w'), indent=1)
    print('SELFTEST', json.dumps(res))
    if not ok:
        raise RuntimeError('Synthetic control failed')


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('selftest', 'run', 'assemble'):
        sys.exit('Use run, assemble or selftest. See docs/inference.md.')
    if sys.argv[1] == 'selftest':
        selftest(sys.argv[2])
        sys.exit(0)
    vum = float(arg('--voxel-um'))
    S = int(math.floor(2500.0 / vum))
    slab = int(arg('--slab', 2))
    dev = arg('--device', 'cpu')
    if arg('--zarr'):
        vol = ZarrVol(arg('--zarr'))
    else:
        i = sys.argv.index('--manifest')
        root = sys.argv[i + 1]
        specs = []
        for v in sys.argv[i + 2:]:
            if v.startswith('--'):
                break
            specs.append(v)
        vol = ManifestVol(root, specs, arg('--shape', n=3))
    if arg('--example'):
        if arg('--example') != '0841' or abs(vum - 9.366) > 1e-8:
            raise ValueError('The single example uses PHerc0841 at 9.366 micrometres')
        with open(D('summary', 'mps_0841.json')) as stream:
            origins = [np.array(json.load(stream)['origin'])]
        roi = tuple((int(v), int(v) + S) for v in origins[0])
    elif arg('--origins-json'):
        origins = [np.array(o) for o in sorted(tuple(o) for o in json.load(open(arg('--origins-json')))['origins'])]   # raster order: assembly frees chunks early
        roi = tuple((int(min(o[a] for o in origins)), int(max(o[a] for o in origins)) + S) for a in range(3))
    else:
        r = [int(v) for v in arg('--roi', n=6)]
        roi = ((r[0], r[1]), (r[2], r[3]), (r[4], r[5]))
        origins = lattice(roi, S)
    if S < 128 or slab != 2 or not origins or any(not 0 <= a < b <= n for (a, b), n in zip(roi, vol.shape)):
        raise ValueError('Check pitch, ROI, origins and slab (2)')
    attrs = dict(method='in-crop m7 -> R2c orientation -> Vb sheets -> reader-v3 -> +-slab splat -> tent blending', voxel_um=vum, crop_side=S,
                 slab=slab, offsets=OFF.tolist(), roi=[list(r) for r in roi], value='reader score x255 (uint8); use per-crop t for write support')
    log = lambda *a: print(*a, flush=True)
    skip = float(arg('--skip-redundant', 0.05))
    bsz = int(arg('--batch', 4))
    attrs['skip_redundant'] = skip
    if not 0 <= skip <= 1 or bsz < 1:
        raise ValueError('Invalid skip fraction or batch size')
    if arg('--threads'):
        import torch
        torch.set_num_threads(int(arg('--threads')))
    shard = tuple(int(v) for v in arg('--shard', n=2)) if '--shard' in sys.argv else (0, 1)
    if sys.argv[1] == 'assemble':
        todo = origins[:int(arg('--limit', 0))] if int(arg('--limit', 0)) else origins
        nw = assemble(arg('--out'), vol.shape, roi, todo, S, arg('--work'), attrs)
        log('assembled', nw, 'chunks ->', arg('--out'))
        sys.exit(0)
    log('crop side', S, 'crops', len(origins), 'roi', roi, 'shard', shard, 'skip', skip)
    run_volume(vol, roi, origins, S, arg('--work'), arg('--out'), arg('--m7-cache'), dev, slab, int(arg('--limit', 0)), attrs, log=log, skip=skip, bsz=bsz,
               shard=shard, do_assemble=(shard[1] == 1 and '--no-assemble' not in sys.argv))
