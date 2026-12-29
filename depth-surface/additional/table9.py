"""Recalculate Table 9 from the block pair counts and check the printed values."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
HEAD = ["sample", "points", "block_grouping", "groups", "gain", "lower", "upper"]
PRINT_HEAD = ["Sample", "Points", "Block grouping", "Groups", "ΔAUC [95% CI]"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def delta_ci(sizes, delta, group, seed=20261244, draws=2000):
    """The first row has weight one per block. The others resample spatial groups."""
    groups, ix = np.unique(group, return_inverse=True)
    m = len(groups)
    pick = np.random.default_rng(seed).integers(m, size=(draws, m))
    counts = np.zeros((draws + 1, m))
    counts[0] = 1
    np.add.at(counts[1:], (np.arange(draws)[:, None], pick), 1)
    w = counts[:, ix.ravel()]
    npos, nneg = sizes @ w.T
    require((npos * nneg > 0).all(), "A sample has no ink or no background")
    # wins2 counts two for a win and one for a tie. Include pairs across groups.
    diff = np.sum((w @ delta) * w, axis=1) / (2 * npos * nneg)
    return diff[0], *np.quantile(diff[1:], [.025, .975], method="linear")


def surface(base):
    folder = base / "surface-geometry/data"
    rows = []
    for sc in ("0841", "1447"):
        with np.load(base / f"depth-surface/normalisation/counts/blocks_{sc}.npz") as z:
            size, wins = z["sizes"].astype(float), z["wins2"].astype(float)
        with np.load(folder / f"{sc}.npz") as z:
            require(np.array_equal(size, [z["all_pos"], z["all_neg"]]), f"{sc} block sizes")
            require(np.array_equal(wins[0], [z["all_surface"], z["all_tangent"]]),
                    f"{sc} reference counts")
        n = size.shape[1]
        subsets = {f"PHerc. {int(sc)}": np.ones(n, dtype=bool)}
        with np.load(folder / f"{sc}_groups.npz") as g:
            groups = {1: np.arange(n), 2: g["2"], 4: g["4"]}
            if sc == "1447":
                info = json.loads((folder / "blocks.json").read_text(encoding="utf-8"))
                shared = np.asarray(info["shared"], dtype=bool)
                require(shared.shape == (n,) and shared.sum() == 18, "18 shared blocks expected")
                subsets["1447, 18 blocks omitted"] = ~shared
                seg = g["segment"]
                require(np.isin(seg, [0, 1]).all(), "Unexpected segment")
                subsets["1447, w058"] = seg == 0
                subsets["1447, w060"] = seg == 1
                for group in groups.values():
                    require(not np.intersect1d(group[seg == 0], group[seg == 1]).size,
                            "One group spans two segments")
        # Index 3 is J1. The shared scale uses measured samples only.
        gain = wins[3, 0] - wins[3, 1]
        for label, keep in subsets.items():
            delta = gain[np.ix_(keep, keep)]
            for factor, group in groups.items():
                if label.startswith("1447, w") and factor > 1:
                    continue
                g = group[keep]
                estimate = delta_ci(size[:, keep], delta, g)
                name = "Original" if factor == 1 else f"{factor} × {factor}"
                rows.append((label, int(size[:, keep].sum()), name, len(np.unique(g)), *estimate))
    require(len(rows) == 11, "Expected 11 rows")
    return rows


def csv_rows(rows):
    return [HEAD] + [[s, str(n), g, str(k), *(f"{v:.12f}" for v in values)]
                     for s, n, g, k, *values in rows]


def paper_rows(rows):
    result = []
    for sample, n, grouping, groups, gain, lower, upper in rows:
        ci = f"{gain:+.4f} [{lower:+.4f}, {upper:+.4f}]".replace("-", "−")
        result.append([sample, f"{n:,}", grouping, str(groups), ci])
    return result


def check_paper(file, expected):
    text = file.read_text(encoding="utf-8")
    captions = list(re.finditer(r"(?m)^Table 9\.[ \t]+.*$", text))
    require(len(captions) == 1, "Expected one Table 9 caption")
    table = text[captions[0].end():].lstrip()
    block = re.match(r"(?:\|[^\n]*\|[ \t]*(?:\n|$))+", table)
    require(block is not None, "Missing Table 9")
    lines = [[s.strip() for s in r.strip().strip("|").split("|")]
             for r in block.group().splitlines()]
    require(len(lines) == 13 and lines[0] == PRINT_HEAD, "Table 9 header or row count differs")
    require(len(lines[1]) == 5 and all(re.fullmatch(r":?-{3,}:?", c) for c in lines[1]),
            "Table 9 column alignment row is invalid")
    for number, (a, b) in enumerate(zip(lines[2:], expected), 1):
        require(a == b, f"Table 9 row {number} differs from the calculated values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=HERE.parents[1])
    parser.add_argument("manuscript", nargs="?", type=Path, help="Optional Markdown file")
    parser.add_argument("--paper", type=Path, help="Check Table 9 in a Markdown manuscript")
    parser.add_argument("--out", type=Path, help="Write a new CSV file")
    args = parser.parse_args()
    if args.paper and args.manuscript:
        parser.error("Supply the manuscript once")
    paper = args.paper or args.manuscript
    rows = surface(args.archive)
    values = csv_rows(rows)
    with (HERE / "table9.csv").open("r", encoding="utf-8", newline="") as stream:
        require(list(csv.reader(stream)) == values, "table9.csv differs from the paired estimates")
    printed = paper_rows(rows)
    if paper:
        check_paper(paper, printed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(values)
    for row in printed:
        print("| " + " | ".join(row) + " |")
    print("PASS. All 11 rows of Table 9 agree with table9.csv" +
          (" and the manuscript." if paper else "."))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
