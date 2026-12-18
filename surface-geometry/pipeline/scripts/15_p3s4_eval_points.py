"""Evaluate one or more stos checkpoints on the interpolated PHerc0841 grid.

For point p, centre the 32-cell window at floor((p - 1.5) / 4). Resample the CT
with the A3 correction, run infer_bbox in float32 and sample the predicted field
at offsets -12 through +12 along the normal. The primary score is the maximum.
The original reduced run used U0 only. The wrapper also accepts fine-tuned weights.

Modes
  run     <plan.json> <points.npz> <a3.json> <pkg_dir> <ct_spec> <out.npz> name=weights.pt [...] [--device cpu|mps] [--limit N]
          (resumes from <out.npz>.partial.npz; saves every 100 points)
  anchors <plan.json> <points.npz> <a3.json> <pkg_dir> <ct_spec> <weights.pt> <out.json> [--device cpu|mps]
          A1 loader == direct torch.load (max |d| = 0); A6 one window MPS vs CPU (max |dp| <= 1e-4);
          A7 3 points (seeded order, first 3 whose ROI-style block is covered by downloaded chunks): single window vs
             ROI-style bbox (cells cp +- 16, volume [4 c0 - 128, 4 c1 + 256)), median |dp| <= 0.05
  metrics <points.npz> <out.json> name=result.npz [...]
          AUC_max (primary), AUC_point, recall/FPR@0.5 (point, max), mean p; block bootstrap (2000, seed 20261213),
          paired differences for every pair of models.
"""
import sys, os, json, time, importlib.util
import numpy as np
from scipy.ndimage import map_coordinates
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('p3s4c', os.path.join(here, 'p3s4_common.py'))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
SEED = 20261213
BOOT = 2000
TS = np.arange(-12, 13)
argv = [a for a in sys.argv if not a.startswith('--')]
DEVICE = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'
LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
for f in ('--device', '--limit'):
    if f in sys.argv:
        argv.remove(sys.argv[sys.argv.index(f) + 1])
mode = argv[1]


def setup(pkg):
    sys.path.insert(0, pkg)
    import torch
    from vesuvius.ink_detection.stos import model as M
    from vesuvius.ink_detection.stos import infer as I
    from vesuvius.ink_detection.volume_io import InMemoryVolume
    return torch, M, I, InMemoryVolume


def load(torch, M, path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = M.stos(M.config_from_settings(ck['settings']))
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in ck['teacher'].items()}, strict=True)
    model = model.to(device).eval()
    orig = model.forward

    def fwd(ct_VDHW, valid_VDHW, spacing_V=None):       # MPS has no float64 (same shim as 29/32c/32d)
        if spacing_V is None:
            spacing_V = torch.ones(ct_VDHW.shape[0], dtype=torch.float32, device=ct_VDHW.device)
        return orig(ct_VDHW, valid_VDHW, spacing_V)
    model.forward = fwd
    return model, ck


def window(p):
    cp = np.floor((p - 1.5) / 4).astype(np.int64)
    sz = cp - 15
    return sz, 4 * sz - 8, 4 * (sz + 32) + 8


def field(I, IMV, model, block, lo, sz, device):
    import torch
    with torch.no_grad():
        prob = I.infer_bbox(model, IMV(block, lo), tuple(int(v) for v in np.r_[4 * sz, 4 * (sz + 31)]), batch_size=1, step=64, device=device,
                            use_autocast=False, output_stride=4)
    assert prob.shape == (31, 31, 31), prob.shape
    return prob


def sample(prob, p, n, sz):
    j = (p - 1.5) / 4 - sz
    assert ((j >= 15) & (j < 16)).all(), j
    pt = float(map_coordinates(prob, j[:, None], order=1)[0])
    q = ((p[None, :] + TS[:, None] * n[None, :]) - 1.5) / 4 - sz
    prof = map_coordinates(prob, q.T, order=1)
    return pt, prof


def common(plan_json, pts_npz, a3_json, ct_spec):
    plan = json.load(open(plan_json))
    A = np.array(plan['A'])
    corr = np.array(json.load(open(a3_json))['corr_xyz'])
    P = np.load(pts_npz, allow_pickle=False)
    rd = C.ChunkReader(plan['nat_root'], C.manifest([ct_spec]), cache=700)
    return plan, A, corr, P, rd


if mode == 'run':
    plan_json, pts_npz, a3_json, pkg, ct_spec, out = argv[2:8]
    models = [a.split('=', 1) for a in argv[8:]]
    torch, M, I, IMV = setup(pkg)
    dev = torch.device(DEVICE)
    plan, A, corr, P, rd = common(plan_json, pts_npz, a3_json, ct_spec)
    zyx = P['thin_zyx']
    nz = P['normal_zyx']
    N = len(zyx) if LIMIT is None else min(LIMIT, len(zyx))
    nets = {name: load(torch, M, w, dev)[0] for name, w in models}
    part = out + '.partial.npz'
    R = {}
    if os.path.exists(part):
        z = np.load(part, allow_pickle=False)
        R = {k: z[k] for k in z.files}
        start = int(R['done'])
    else:
        for name in nets:
            R[f'point_{name}'] = np.full(N, np.nan)
            R[f'prof_{name}'] = np.full((N, len(TS)), np.nan)
        R['zero_frac'] = np.full(N, np.nan)
        start = 0
    t0 = time.time()
    for i in range(start, N):
        sz, lo, hi = window(zyx[i])
        blk = C.resample_block(rd, A, corr, lo, hi)
        R['zero_frac'][i] = float((blk == 0).mean())
        for name, net in nets.items():
            prob = field(I, IMV, net, blk, lo, sz, dev)
            pt, prof = sample(prob, zyx[i], nz[i], sz)
            R[f'point_{name}'][i] = pt
            R[f'prof_{name}'][i] = prof
        if (i + 1) % 100 == 0 or i + 1 == N:
            R['done'] = np.array(i + 1)
            np.savez(part, **R)
            print(json.dumps(dict(done=i + 1, of=N, seconds=round(time.time() - t0, 1), missing_chunks=len(rd.missing))), flush=True)
    R['done'] = np.array(N)
    R['ts'] = TS
    R['corr_xyz'] = corr
    np.savez_compressed(out, cls=P['cls'][:N], block=P['block'][:N], **R)
    print('RUN_DONE', out, 'missing native chunks', len(rd.missing))

elif mode == 'anchors':
    plan_json, pts_npz, a3_json, pkg, ct_spec, weights, out_json = argv[2:9]
    torch, M, I, IMV = setup(pkg)
    dev = torch.device(DEVICE)
    cpu = torch.device('cpu')
    plan, A, corr, P, rd = common(plan_json, pts_npz, a3_json, ct_spec)
    res = {}
    net, ck = load(torch, M, weights, dev)
    direct = {k.removeprefix('_orig_mod.'): v for k, v in ck['teacher'].items()}
    sd = net.state_dict()
    assert set(sd) == set(direct)
    res['A1_state_dict_max_abs'] = max(float((sd[k].cpu().float() - direct[k].float()).abs().max()) if sd[k].numel() else 0.0 for k in sd)
    zyx = P['thin_zyx']
    nz = P['normal_zyx']
    # A6
    sz, lo, hi = window(zyx[0])
    blk = C.resample_block(rd, A, corr, lo, hi)
    f_dev = field(I, IMV, net, blk, lo, sz, dev)
    net_cpu, _ = load(torch, M, weights, cpu)
    f_cpu = field(I, IMV, net_cpu, blk, lo, sz, cpu)
    res['A6_device'] = DEVICE
    res['A6_max_abs_dp'] = float(np.abs(f_dev - f_cpu).max())
    res['A6_field_max'] = float(f_cpu.max())
    # A7
    have = {tuple(int(v) for v in k.split('/')[-3:]) for k in rd.MAN if k.startswith(plan['nat_root'] + '/') and 'error' not in rd.MAN[k][1]}
    order = np.random.default_rng(SEED).permutation(len(zyx))
    a7 = []
    for i in order:
        p = zyx[i]
        cp = np.floor((p - 1.5) / 4).astype(np.int64)
        c0 = cp - 16
        c1 = cp + 16
        vlo = 4 * c0 - 128
        vhi = 4 * c1 + 256
        nlo, nhi = C.native_box(A, corr, vlo, vhi)
        if not C.chunks_of_box(nlo, nhi) <= have:
            continue
        sz, lo, hi = window(p)
        single = sample(field(I, IMV, net, C.resample_block(rd, A, corr, lo, hi), lo, sz, dev), p, nz[i], sz)[0]
        big = C.resample_block(rd, A, corr, vlo, vhi)
        with torch.no_grad():
            prob = I.infer_bbox(net, IMV(big, vlo), tuple(int(v) for v in np.r_[4 * c0, 4 * c1]), batch_size=4, step=64, device=dev,
                                use_autocast=False, output_stride=4)
        roi = float(map_coordinates(prob, ((p - 1.5) / 4 - c0)[:, None], order=1)[0])
        a7.append(dict(point=int(i), cls=int(P['cls'][i]), single=single, roi_style=roi))
        print('A7', a7[-1], flush=True)
        if len(a7) == 3:
            break
    res['A7'] = a7
    res['A7_median_abs'] = float(np.median([abs(a['single'] - a['roi_style']) for a in a7])) if a7 else None
    res['pass'] = dict(A1=res['A1_state_dict_max_abs'] == 0.0, A6=res['A6_max_abs_dp'] <= 1e-4, A7=(res['A7_median_abs'] is not None and res['A7_median_abs'] <= 0.05 and len(a7) == 3))
    json.dump(res, open(out_json, 'w'), indent=1)
    print(json.dumps(res))

elif mode == 'metrics':
    pts_npz, out_json = argv[2:4]
    runs = [a.split('=', 1) for a in argv[4:]]
    P = np.load(pts_npz, allow_pickle=False)
    cls = P['cls'].astype(bool)
    blk = P['block']
    vals = {}
    for name, f in runs:
        z = np.load(f, allow_pickle=False)
        for key in [k for k in z.files if k.startswith('point_')]:
            m = key[len('point_'):]
            assert np.isfinite(z[key]).all()
            vals[m] = dict(point=z[key], max=z['prof_' + m].max(1))

    def metrics(v, idx):
        c = cls[idx]
        o = {}
        for s in ('max', 'point'):
            x = v[s][idx]
            o[f'auc_{s}'] = C.auc(x[c], x[~c])
            o[f'recall05_{s}'] = float((x[c] >= 0.5).mean())
            o[f'fpr05_{s}'] = float((x[~c] >= 0.5).mean())
            o[f'mean_ink_{s}'] = float(x[c].mean())
            o[f'mean_noink_{s}'] = float(x[~c].mean())
        return o
    ub = np.unique(blk)
    members = [np.flatnonzero(blk == b) for b in ub]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(ub), len(ub))]) for _ in range(BOOT)]
    allidx = np.arange(len(cls))
    res = dict(n_ink=int(cls.sum()), n_noink=int((~cls).sum()), n_blocks=int(len(ub)), boot=BOOT, seed=SEED, models={}, paired={})
    bs = {}
    for m, v in vals.items():
        est = metrics(v, allidx)
        bs[m] = [metrics(v, d) for d in draws]
        res['models'][m] = dict(estimates=est, ci95={k: [float(np.percentile([b[k] for b in bs[m]], q)) for q in (2.5, 97.5)] for k in est})
        per_block = []
        for b, mem in zip(ub, members):
            c = cls[mem]
            if c.sum() >= 5 and (~c).sum() >= 5:
                per_block.append(dict(block=int(b), n_ink=int(c.sum()), n_noink=int((~c).sum()), auc_max=C.auc(v['max'][mem][c], v['max'][mem][~c])))
        res['models'][m]['per_block'] = per_block
    names = list(vals)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ea, eb = res['models'][a]['estimates'], res['models'][b]['estimates']
            res['paired'][f'{b}-{a}'] = {k: dict(diff=eb[k] - ea[k], ci95=[float(np.percentile([bs[b][t][k] - bs[a][t][k] for t in range(BOOT)], q)) for q in (2.5, 97.5)]) for k in ea}
    json.dump(res, open(out_json, 'w'), indent=1)
    print(json.dumps({m: {k: round(v, 4) for k, v in res['models'][m]['estimates'].items()} for m in res['models']}))
    print(json.dumps({m: {k: [round(x, 4) for x in v] for k, v in res['models'][m]['ci95'].items() if k.startswith('auc')} for m in res['models']}))
