"""Recompute the surface and orientation diagnostics in Section 3.5."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def interval(values, block, generator):
    ids, groups = np.unique(block, return_inverse=True)
    size = np.bincount(groups)
    total = np.bincount(groups, weights=values)
    draw = generator.integers(len(ids), size=(2000, len(ids)))
    boot = total[draw].sum(axis=1) / size[draw].sum(axis=1)
    return [float(np.mean(values)), *np.percentile(boot, [2.5, 97.5]).tolist()]


def diagnose(sc, plan):
    root = HERE.parent
    inputs, results = root / 'data', root / 'results'
    first = sc == '0841'
    with np.load(inputs / f'{sc}_probes.npz') as probes:
        idx = probes['subset_ids']
    with np.load(inputs / ('p3s4_eval_points.npz' if first else 'p1447_points.npz')) as points:
        block = points['block'][idx]
    table = json.loads((inputs / plan).read_text())
    crop = np.asarray(table['point_crop'])[idx]
    trace = results / ('p1v2_stage2b3v' if first else 'p1447_partC2')
    ridge = results / ('p1v2_stage2a' if first else 'p1447_partC1')
    key = 'Vb_' if first else ''
    with np.load(trace / 'icu_partial.npz') as tracings:
        seeded = tracings[key+'score'][idx]
        data = {'found': tracings[key+'found'][idx]}
    with np.load(ridge / 'profiles.npz') as profiles:
        data['prof'] = profiles['prof'][idx]
    data['shift'] = np.load(ridge / 'd.npy')[idx]
    with np.load(results / 'por' / sc / 'agree.npz') as agreement:
        np.testing.assert_array_equal(idx, agreement['pts'])
        for rule in ['R1', 'R2', 'R2c']:
            data[rule] = agreement[rule][idx]
    d = data['prof']
    if not np.isfinite(d).all() or d.shape != (len(idx), 65):
        raise ValueError(f'Invalid ridge profiles for {sc}')
    offsets = np.linspace(-16, 16, 65)[1:-1]
    mid = d[:, 1:-1]
    peaks = (mid >= 0.5) & (mid >= d[:, :-2]) & (mid >= d[:, 2:])
    shift = offsets[np.where(peaks, np.abs(offsets), np.inf).argmin(axis=1)]
    shift[~peaks.any(axis=1)] = np.nan
    np.testing.assert_array_equal(shift, data['shift'])
    out = {}
    for cutoff in [4, 8]:
        out[f'le{cutoff}'] = interval(np.abs(shift) <= cutoff, block, np.random.default_rng(20261225))
    np.testing.assert_equal(seeded[~data['found']], 0)
    out['found_fraction'] = float(data['found'].mean())

    # The original driver used one random stream for all three orientation rules.
    rng = np.random.default_rng(20261241)
    for rule in ['R1', 'R2', 'R2c']:
        a = data[rule]
        ok = np.isfinite(a)
        estimate = interval(np.where(ok, a, 0.5), crop, rng)
        if rule != 'R2c':
            for _ in range(200):
                flip = np.where(ok, a == 0, rng.random(len(a)) < .5)
                rng.choice(seeded, int(flip.sum()))
    out['orientation'] = estimate
    majority = [np.mean(a[(crop == i) & ok]) > .5 for i in np.unique(crop[ok])]
    out['majority'] = [int(sum(majority)), len(majority)]
    out['correct_wrong_missing'] = [int((a == 1).sum()), int((a == 0).sum()), int((~ok).sum())]
    return out


if __name__ == '__main__':
    results = {}
    for scroll, plan in [('0841', 'p1v2_crops.json'), ('1447', 'p1447_crops.json')]:
        results[scroll] = diagnose(scroll, plan)
    print(json.dumps(results, indent=2))
