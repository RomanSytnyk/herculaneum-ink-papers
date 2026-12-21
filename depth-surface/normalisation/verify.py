"""Reproduce Table 7B from block counts with NumPy."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


# Ink, background, occupied blocks, SHA-256 of sizes followed by the two
# reference matrices. The digest uses little-endian uint32 in C order.
DESIGN = {
    "0841": (1500, 1500, 125, "ca3e38cbc1e0237c7b20b596131b233f7071a6b301c112b53b00b6fae521818d"),
    "1447": (429, 432, 105, "646321fb0759f6fc64cda671d8645a5482a98e6fdad3e59b187a42f44fd0e4b0"),
}
VIEWS = ("surface", "tangent", "gain")
MODES = ("S0", "J0", "S1", "J1")
LIMIT = 1e-12


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def counts(folder, sc, checksums):
    n1, n0, blocks, pin = DESIGN[sc]
    path = folder / f"blocks_{sc}.npz"
    check(checksums[path.name] == hashlib.sha256(path.read_bytes()).hexdigest(),
          f"{path.name} checksum mismatch")
    with np.load(path, allow_pickle=False) as z:
        check(sorted(z.files) == ["sizes", "wins2"], "Unexpected arrays")
        sizes, wins = z["sizes"], z["wins2"]
    check(sizes.shape == (2, blocks) and wins.shape == (5, 2, blocks, blocks),
          "Unexpected dimensions")
    check(all(x.dtype.str == "<u4" for x in (sizes, wins)), "Expected uint32 counts")
    check(hashlib.sha256(sizes.tobytes() + wins[-1].tobytes()).hexdigest() == pin,
          f"{sc} reference matrices or block order changed")
    check(tuple(sizes.sum(axis=1)) == (n1, n0) and np.all(sizes.sum(axis=0) > 0),
          "Incorrect class or block counts")
    check(np.all(wins <= 2 * np.outer(*sizes)), "Too many wins for block size")
    return sizes.astype(np.int64), wins.astype(np.float64)


def resample(sizes, wins):
    m = sizes.shape[1]
    # Weight row 0 is the full cohort. Later rows resample intact blocks.
    w = np.ones((2001, m))
    rng = np.random.default_rng(20261244)
    for row in w[1:]:
        chosen = rng.integers(m, size=m)
        row[:] = np.bincount(chosen, minlength=m)
    ink, bg = sizes @ w.T
    denom = 2 * ink * bg
    check((denom > 0).all() and denom.max() < 2**53, "Invalid pair denominator")
    # Counts and products are exact integers in float64 up to this bound.
    # Columns use the same draw as rows. A repeated block with multiplicity
    # k contributes k^2 times on the diagonal.
    scores = np.empty((5, 3, len(w)))
    for k, view in np.ndindex(5, 2):
        numerator = np.einsum("ni,ij,nj->n", w, wins[k, view], w, optimize=True)
        scores[k, view] = numerator / denom
    scores[:, 2] = scores[:, 0] - scores[:, 1]
    errors = abs(scores[0, :, 0] - scores[4, :, 0])
    check(errors.max() <= 0.0005, "S0 control against archived AUCs failed")
    return scores


def report(rows, tags, values):
    lo, hi = np.quantile(values[1:], [0.025, 0.975], method="linear")
    rows.append({**tags, "estimate": float(values[0]), "lower": float(lo), "upper": float(hi)})


def integers(values, shape):
    a = np.asarray(values)
    check(a.shape == shape and a.dtype.kind in "iu" and np.all(a >= 0),
          "Unexpected aggregate counts")
    return a


def diagnostics(sc, info, sizes, wins, reference, controls, descriptive):
    # A second partition of the same pairs. Index 1 means over half padding.
    c = integers(info["sizes"], (2, 2))
    t = integers(info["wins2"], (5, 2, 2, 2))
    check(np.array_equal(c.sum(axis=1), sizes.sum(axis=1)) and (c > 0).all(),
          "Class totals differ by partition")
    check(np.all(t <= 2 * np.outer(*c)) and
          np.array_equal(t.sum(axis=(-2, -1)), wins.sum(axis=(-2, -1))),
          "Pair totals differ by partition")
    n1, n0, blocks, _ = DESIGN[sc]
    n = n1 + n0
    check(np.array_equal(wins[0], wins[-1]) and np.array_equal(t[0], t[-1]),
          "S0 and the archived pair counts differ")
    check(info["scores_changed"] == 0 and info["max_abs_error"] == [0, 0],
          "S0 score summary differs from the original run")
    controls.append(dict(scroll=sc, n=n, ink=n1, background=n0, blocks=blocks,
                         reference_surface=reference[0], reference_tangent=reference[1],
                         reference_gain=reference[2], abs_error_surface=0, abs_error_tangent=0,
                         abs_error_gain=0, max_abs_score_error=0, max_abs_surface_error=0,
                         max_abs_tangent_error=0, scores_changed=0, total_scores=2*n))
    changed = integers(info["central_pairs_changed"], (4,))
    med = np.asarray(info["median_central_mae"], dtype=float)
    check(np.array_equal(changed, [n, 0, n, 0]) and med.shape == (4,) and
          np.isfinite(med).all() and (med >= 0).all() and np.array_equal(med > 0, changed > 0),
          "Central profile summary changed")
    groups = info["groups"]
    # Columns count no fallback, tangent only, surface only and joint fallback.
    states = integers([g["fallback"] for g in groups], (2, 4, 4))
    # Every recorded fallback occurred on the same pair in the two views.
    expected = np.zeros_like(states)
    expected[0, :, 0] = c[:, 0].sum()
    expected[1, :2, 3] = expected[1, 2:, 0] = c[:, 1].sum()
    check(np.array_equal(states, expected), "Fallback and padding disagree")
    print(sc, "recorded S0 score matches", 2*n, "over half padding and S0 fallback", c[:, 1].sum(),
          "central pairs changed (S0 J0 S1 J1)", *changed)
    for name, g in (("all", None), ("over_half", 1), ("at_most_half", 0)):
        if g is None:
            ink, bg, b = n1, n0, blocks
            f, z, valid = states.sum(axis=0), t.sum(axis=(-2, -1)), info["median_valid"]
        else:
            ink, bg = c[:, g]
            b, valid = groups[g]["blocks"], groups[g]["median_valid"]
            f, z = states[g], t[:, :, g, g]
            check((valid < 384**2 / 2) == bool(g), "Padding group mismatch")
        check(0 < valid <= 384**2 and 0 < b <= blocks, "Invalid group summary")
        total = ink + bg
        for mode, (a, v), (_, tg, sf, pair) in zip(MODES, z[:4] / (2 * ink * bg), f):
            descriptive.append(dict(
                scroll=sc, padding=name, n=total, ink=ink, background=bg, blocks=b,
                median_padding=1 - valid / 384**2, mode=mode, surface=a, tangent=v,
                gain=a-v, fallback_surface=sf+pair, fallback_tangent=tg+pair,
                fallback_either=sf+tg+pair, fallback_both=pair,
                fraction_fallback_surface=(sf+pair)/total,
                fraction_fallback_tangent=(tg+pair)/total))


def summarise(sc, result, estimates, contrasts):
    for k, mode in enumerate(MODES):
        for j, metric in enumerate(VIEWS):
            report(estimates, dict(scroll=sc, mode=mode, metric=metric), result[k, j])
    s0, j0, s1, j1 = result[:4, 2]
    for name, value in [
        ("J1-S1", j1 - s1), ("J0-S0", j0 - s0),
        ("S1-S0", s1 - s0), ("J1-J0", j1 - j0),
        ("(J1-S1)-(J0-S0)", (j1 - s1) - (j0 - s0)), ("J1-S0", j1 - s0),
    ]:
        report(contrasts, dict(scroll=sc, contrast=name), value)


def build(folder):
    lines = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    checksums = {s[66:]: s[:64] for s in lines if s[64:66] == "  "}
    path = folder / "diagnostics.json"
    files = {f"blocks_{sc}.npz" for sc in DESIGN} | {path.name}
    check(len(lines) == len(files) and set(checksums) == files, "Missing count digests")
    check(hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name],
          "Diagnostic checksum mismatch")
    info = json.loads(path.read_text(encoding="ascii"))
    check(set(info) == set(DESIGN), "Unexpected scrolls")
    controls, descriptive = [], []
    estimates, contrasts = [], []
    for sc in DESIGN:
        sizes, wins = counts(folder, sc, checksums)
        result = resample(sizes, wins)
        diagnostics(sc, info[sc], sizes, wins, result[-1, :, 0], controls, descriptive)
        print(sc, "archived surface, tangent, gain", *(f"{v:.10f}" for v in result[-1, :, 0]))
        summarise(sc, result, estimates, contrasts)
    return ({"estimates.csv": estimates, "contrasts.csv": contrasts},
            {"controls.csv": controls, "descriptive.csv": descriptive})


def compare(path, rows):
    with path.open(encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        check(reader.fieldnames == list(rows[0]), f"Unexpected header in {path}")
        target = list(reader)
    check(len(rows) == len(target), f"Incorrect row count in {path}")
    max_error = 0.0
    for line, (got, expected) in enumerate(zip(rows, target), start=2):
        check(got.keys() == expected.keys(), f"Unexpected columns at {path}:{line}")
        for key, x in got.items():
            where = f"{path.name}:{line} {key}"
            if isinstance(x, str):
                check(x == expected[key], f"{where} label mismatch")
            else:
                y = float(expected[key])
                check(math.isclose(x, y, rel_tol=0, abs_tol=LIMIT), f"{where} {x} vs {y}")
                max_error = max(max_error, abs(x-y))
    print(path.name, len(rows), "rows. Maximum absolute error", max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, metavar="COUNTS")
    parser.add_argument("tables", type=Path, metavar="STATISTICS")
    parser.add_argument("--out", type=Path, metavar="NEW_DIR", help="Save a copy of the recalculated tables")
    args = parser.parse_args()
    tables, checks = build(args.counts)
    for name, rows in {**tables, **checks}.items():
        compare(args.tables / name, rows)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            with (args.out / name).open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    print("PASS. 24 estimates and 12 paired contrasts with 95% block intervals.")


if __name__ == "__main__":
    main()
