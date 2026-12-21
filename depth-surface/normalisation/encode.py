"""Convert two complete private DS-N1 score archives to block pair counts."""
from pathlib import Path
import argparse
import hashlib
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


# SHA-256 over ids, blk, y, valid (little-endian int64), then the two
# archived reference columns (little-endian float64), all in C order.
COHORT = {
    "0841": (3000, 1500, 125, "48188d6514e8de9833aefb6f94ca16107b7020f88a761baa3ed9304d75fc3b73"),
    "1447": (861, 429, 105, "e657f389b3ce0ca3a113ffd4d689efb9395a10b20a69d3bad46d4299fe86e0cd"),
}
MODES = ("S0", "J0", "S1", "J1")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def count_pairs(y, index, scores, blocks):
    # Accumulate 2 for a win and 1 for a tie, with the ink block on rows.
    # This implementation compares the scores directly, without rank rounding.
    ink = np.bincount(index[y], minlength=blocks)
    bg = np.bincount(index[~y], minlength=blocks)
    sizes = np.stack((ink, bg)).astype("<u4")
    wins2 = np.zeros((5, 2, blocks, blocks), dtype="<u4")
    bg_blocks = index[~y]
    for i in np.flatnonzero(ink):
        a = scores[y & (index == i)]
        for k, view in np.ndindex(5, 2):
            u = a[:, k, view, None]
            v = scores[~y, k, view]
            twice = (u > v).sum(axis=0) * 2 + (u == v).sum(axis=0)
            wins2[k, view, i] = np.bincount(bg_blocks, weights=twice, minlength=blocks)
    area = wins2.sum(axis=(-2, -1)) / (2 * ink.sum() * bg.sum())
    diff = area[0] - area[-1]
    check(max(abs(diff[0]), abs(diff[1]), abs(diff[0] - diff[1])) <= 0.0005,
          "S0 control against archived AUCs failed")
    return sizes, wins2


def diagnostics(y, index, scores, valid, flags, centre):
    n = len(y)
    check(flags.shape == (n, 4, 2) and flags.dtype.kind == "b", "Invalid fallback flags")
    check(centre.shape == (n, 4) and np.isfinite(centre).all() and (centre >= 0).all(),
          "Invalid central profile errors")
    over = valid * 2 < 384**2
    sizes, wins = count_pairs(y, over.astype(int), scores, 2)
    delta = abs(scores[:, 0] - scores[:, -1])
    # Per mode, code 0 = no fallback, 1 = tangent, 2 = surface, 3 = each view.
    state = 2 * flags[:, :, 0] + flags[:, :, 1]
    result = {
        "sizes": sizes.tolist(),
        "wins2": wins.tolist(),
        "max_abs_error": delta.max(axis=0).tolist(),
        "scores_changed": int(np.count_nonzero(delta)),
        "central_pairs_changed": np.count_nonzero(centre, axis=0).tolist(),
        "median_central_mae": np.median(centre, axis=0).tolist(),
        "median_valid": float(np.median(valid)),
        "groups": [],
    }
    for mask in (~over, over):
        result["groups"].append({
            "blocks": int(np.unique(index[mask]).size),
            "median_valid": float(np.median(valid[mask])),
            "fallback": [np.bincount(s, minlength=4).tolist() for s in state[mask].T],
        })
    return result


def encode(path, scroll):
    n, n_ink, blocks, digest = COHORT[scroll]
    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(z["modes"], MODES), "Unexpected mode order")
        check(z["done"].shape == (n,) and np.all(z["done"] == 1), "Incomplete scores")
        flags, centre = z["fallback"], z["centre_error"]
        keys = ("ids", "blk", "y", "valid")
        v = [z[k] for k in keys]
        check(all(x.shape == (n,) and x.dtype.kind in "bui" for x in v), "Invalid cohort")
        score, ref = z["score"], z["reference"]
        check(score.shape == (n, 4, 2) and ref.shape == (n, 2), "Invalid score shape")
        check(all(x.dtype.kind == "f" and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
                  for x in (score, ref)), "Missing or invalid scores")
        h = hashlib.sha256()
        for x in v:
            h.update(x.astype("<i8").tobytes())
        h.update(ref.astype("<f8").tobytes())
        check(h.hexdigest() == digest, f"Original cohort or reference changed on {scroll}")
    _, index = np.unique(v[1], return_inverse=True)
    y = v[2].astype(bool)
    check(int(y.sum()) == n_ink and index.max() + 1 == blocks, "Cohort size changed")
    scores = np.concatenate((score, ref[:, None, :]), axis=1)
    sizes, wins = count_pairs(y, index, scores, blocks)
    return sizes, wins, diagnostics(y, index, scores, v[3], flags, centre)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, metavar="SCORES")
    parser.add_argument("output", type=Path, metavar="OUTPUT")
    args = parser.parse_args()
    out = args.output.resolve()
    check(out != args.scores.resolve(), "Use a separate output directory")
    check(not out.exists() or not any(out.iterdir()), "OUTPUT must be new or empty")
    data = {sc: encode(args.scores / f"results_{sc}.npz", sc) for sc in COHORT}
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for sc, (sizes, wins2, _) in data.items():
        p = out / f"blocks_{sc}.npz"
        with p.open("xb") as fp:
            np.savez_compressed(fp, sizes=sizes, wins2=wins2)
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
        print(sc, "blocks", sizes.shape[1], "ink and background", *sizes.sum(axis=1))
    p = out / "diagnostics.json"
    with p.open("x", encoding="ascii") as fp:
        json.dump({sc: x[2] for sc, x in data.items()}, fp, allow_nan=False, sort_keys=True)
        fp.write("\n")
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    with (out / "SHA256SUMS").open("x", encoding="ascii") as fp:
        fp.writelines(lines)
    print("PASS. Block counts and aggregate checks written.")


if __name__ == "__main__":
    main()
