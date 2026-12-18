"""Estimate paired AUCs on local predictions with the study block bootstrap."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


RESAMPLES = 2000


def load_scores(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def auc(scores, ink):
    positive = int(ink.sum())
    ranks = rankdata(scores, axis=0)
    return (ranks[ink].sum(axis=0) - positive * (positive + 1) / 2) / (
        positive * (len(ink) - positive)
    )


def resampled_aucs(scores, ink, block, seed):
    groups = [np.flatnonzero(block == value) for value in np.unique(block)]
    generator = np.random.default_rng(seed)
    samples = []
    for _ in range(RESAMPLES):
        indices = np.concatenate([groups[index] for index in generator.integers(len(groups), size=len(groups))])
        labels = ink[indices]
        if labels.any() and (~labels).any():
            samples.append(auc(scores[indices], labels))
    check("two-class resamples", len(samples), RESAMPLES)
    return np.asarray(samples)


def check(label, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=label)


def retention(target, reference):
    return (target - 0.5) / (reference - 0.5)


def estimate(ink, blocks, scores, seed, contrasts):
    x = np.column_stack(list(scores.values()))
    if len(ink) != len(x) or len(blocks) != len(x) or not np.isfinite(x).all():
        raise ValueError("Missing or misaligned predictions")
    if len(np.unique(ink)) != 2:
        raise ValueError("Expected both classes")
    draws = resampled_aucs(x, ink, blocks, seed)
    matrix = np.vstack((auc(x, ink), draws))
    values = {key: matrix[:, i] for i, key in enumerate(scores)}
    for name, left, right, operation in contrasts:
        values[name] = operation(values[left], values[right])
    for key, series in values.items():
        low, high = np.percentile(series[1:], [2.5, 97.5])
        print(f"{key:24s} {series[0]: .3f} [{low: .3f}, {high: .3f}]")


def analyse(root, sc):
    first = sc == "0841"
    data, results = root / "data", root / "results"
    labels = load_scores(data / ("p3s4_eval_points.npz" if first else "p1447_points.npz"))
    idx = load_scores(data / f"{sc}_probes.npz")["subset_ids"]
    tile_dir = results / ("p1v2_stage1" if first else "p1447_partA")
    tile = load_scores(tile_dir / "crop.npz")
    ref = load_scores(tile_dir / "ref.npz")
    y, b = labels["cls"].astype(bool), labels["block"]
    print(f"PHerc{sc}   full sample, n = {len(y)}")
    estimate(y, b, {"Reader": ref["forward"], "F": tile["F"], "M": tile["M"]},
             20261218 if first else 20261230, [("R_tile", "M", "F", retention)])
    ptan = load_scores(results / "ptan" / f"pairs_{sc}.npz")
    pv = load_scores(results / "infer_full" / sc / "eval_points.npz")
    np.testing.assert_array_equal(idx, ptan["ids"])
    np.testing.assert_array_equal(idx, pv["pts"])
    if not ptan["done"].all() or np.any(ptan["mask_counts"] < 1024):
        raise ValueError("Expected a complete set of eligible PTAN pairs")
    y, b = y[idx], b[idx]
    print(f"Local sample, n = {len(y)}, ink = {y.sum()}, blocks = {len(np.unique(b))}")
    estimate(y, b, dict(zip(("Surface", "Tangent"), ptan["scores"].T)), 20261244,
             [("Surface minus tangent", "Surface", "Tangent", np.subtract)])
    folder = "p1v2_stage2b3v" if first else "p1447_partC2"
    vb = load_scores(results / folder / "icu_partial.npz")["Vb_score" if first else "score"][idx]
    m = tile["M"][idx]
    estimate(y, b, {"Vb": vb, "Matched M": m}, 20261227 if first else 20261232,
             [("R_geom", "Vb", "Matched M", retention)])
    recorded = pv["offset_written"].astype(bool)
    if recorded.shape != (len(idx), 5) or pv["offset_score"].shape != recorded.shape:
        raise ValueError("Expected five samples per point")
    written = recorded.any(axis=1)
    np.testing.assert_array_equal(written, pv["written"])
    np.testing.assert_equal(np.count_nonzero(pv["offset_score"][~recorded]), 0)
    vol = pv["offset_score"].max(axis=1) / 255.
    np.testing.assert_array_equal(vol, pv["vol"])
    print(f"Written {written.sum()}/{len(idx)} ({written.mean():.1%})")
    print("Volume comparison, paired draws with seed 20261243")
    estimate(y, b, {"PVOL": vol, "Vb": vb, "M": m}, 20261243,
             [("PVOL minus Vb", "PVOL", "Vb", np.subtract),
              ("R_vol", "PVOL", "Vb", retention), ("R_vol_M", "PVOL", "M", retention)])
    print("Exploratory comparison on written points")
    estimate(y[written], b[written], {"PVOL": vol[written], "Vb": vb[written]}, 20261243,
             [("Written PVOL minus Vb", "PVOL", "Vb", np.subtract)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scroll", choices=["0841", "1447"])
    args = parser.parse_args()
    analyse(Path(__file__).resolve().parents[1], args.scroll)
