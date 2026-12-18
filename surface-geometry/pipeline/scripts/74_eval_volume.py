"""Sample five positions along each reference normal from the unblended PVOL crop files."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sample(work, origins, side, positions, normals):
    """Match the accumulation order in the volume writer. Return bytes and support separately."""
    offsets = np.arange(-2, 3)[None, :, None]
    voxels = np.rint(positions[:, None] + offsets * normals[:, None]).astype(int).reshape(-1, 3)
    total = np.zeros(len(voxels), np.float32)
    weights = np.zeros_like(total)
    ramp = np.minimum(np.arange(1, side + 1), np.arange(side, 0, -1)) / ((side + 1) / 2)
    for origin in sorted(map(tuple, origins)):
        file = work / ('crop_%d_%d_%d.npz' % origin)
        if not file.exists():
            meta = file.with_suffix('.json')
            if meta.is_file() and json.loads(meta.read_text()).get('skipped'):
                continue
            raise FileNotFoundError(f'No prediction or skip record for {origin}')
        local = voxels - origin
        ids = np.flatnonzero(((local >= 0) & (local < side)).all(axis=1))
        if not len(ids):
            continue
        coords = local[ids].T
        flat = np.ravel_multi_index(coords, (side,) * 3)
        with np.load(file, allow_pickle=False) as crop:
            packed = crop['t']
            touched = (packed[flat // 8] >> (7 - flat % 8)) & 1
            values = crop['p'][tuple(coords)].astype(np.float32) / 255
        w = np.prod(ramp[coords], axis=0) * touched
        weights[ids] += w
        total[ids] += values * w
    seen = weights > 0
    values = np.divide(total, weights, out=np.zeros_like(total), where=seen)
    return np.rint(values * 255).astype(np.uint8).reshape(-1, 5), seen.reshape(-1, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scroll', choices=['0841', '1447'])
    parser.add_argument('work', type=Path)
    parser.add_argument('--check', type=Path, help='Compare samples with a previous local output')
    parser.add_argument('--output', type=Path, help='Save the samples and support as an NPZ file')
    args = parser.parse_args()
    sc = args.scroll
    origins = json.loads((ROOT / 'results/infer_full' / sc / 'origins.json').read_text())['origins']
    with np.load(ROOT / 'data' / f'{sc}_probes.npz') as points:
        ids = points['subset_ids']
        values, bits = sample(args.work, origins, 266 if sc == '0841' else 289,
                              points['zyx'], points['normal_zyx'])
    written = bits.any(axis=1)
    score = values.max(axis=1) / 255.0
    labels = "p3s4_eval_points.npz" if sc == "0841" else "p1447_points.npz"
    with np.load(ROOT / "data" / labels) as data:
        y = data['cls'][ids].astype(bool)
    from scipy.stats import rankdata
    n = y.sum()
    auc = (rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())
    if args.check:
        with np.load(args.check) as ref:
            np.testing.assert_array_equal(ids, ref['pts'])
            np.testing.assert_array_equal(values, ref['offset_score'])
            np.testing.assert_array_equal(bits, ref['offset_written'])
    if args.output:
        with args.output.open('xb') as f:
            np.savez_compressed(f, pts=ids, vol=score, offset_score=values,
                                offset_written=bits, written=written)
    print(f'PHerc{sc}  written {written.sum()}/{len(ids)}  AUC {auc:.8f}')


if __name__ == '__main__':
    main()
