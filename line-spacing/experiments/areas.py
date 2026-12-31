"""Rerun the second test, including all control images. See README."""

import csv
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import spacing as sp
from audit import recheck


def read(f):
    return list(csv.DictReader((root / f).open()))


def write(name, rows):
    with open(name, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def median(q):
    a = [x for x in q if x is not None and np.isfinite(x)]
    return float(np.median(a)) if len(a) >= 2 else np.nan


def diff(x, r):
    return abs(x / r - 1) * 100


def run():
    marks = recheck.new_marks()
    original = {
        int(r["sheet"]): r for r in read("audit/results.csv") if r["test"] == "2"
    }
    arrays = np.load(root / "data/areas.npz")
    out = []
    for i, row in enumerate(read("data/areas.csv")):
        if row["set"] != "test2":
            continue
        j = int(row["sheet"])
        seed = int(row["seed"])
        p, c, q, d = [arrays[f"{t}{i}"].astype(float) for t in "pcqd"]
        scores = sp.measure(p, c, q, d, seed)
        k = marks["2", str(j)]
        hand = median(k.values())
        base = (
            sp.peak(
                abs(np.fft.rfft(p.mean(0) * np.hanning(p.shape[1]), sp.NF)[sp.BAND])
                ** 2
            )
            if len(p)
            else np.nan
        )
        cross = scores["spacing"]
        accepted = int(scores["answer"])
        a = original[j]
        assert bool(a["program_mm"]) == accepted
        for x, key in [
            (hand, "second_panel_mm"),
            (base, "single_profile_mm"),
            (cross if accepted else np.nan, "program_mm"),
        ]:
            assert np.isclose(
                x, float(a[key] or np.nan), equal_nan=True, rtol=0, atol=1e-8
            ), (j, key, x, a[key])
        out.append(
            dict(
                id=j,
                roll=row["scroll"],
                segment=row["segment"],
                turned=int(row["turned"]),
                K=k["K"],
                M=k["M"],
                R=k["R"],
                manual=hand,
                single=base,
                raw_cross=cross,
                halves=int(scores["halves"]),
                shifts=int(scores["chance"]),
                transpose=int(scores["turn"]),
                accepted=accepted,
                single_pct=diff(base, hand),
                raw_cross_pct=diff(cross, hand),
                **{"omit_" + t: median([k[u] for u in "KMR" if u != t]) for t in "KMR"},
            )
        )
    out.sort(key=lambda t: t["id"])
    write("areas_all.csv", out)
    B = [r for r in out if not r["turned"] and np.isfinite(r["manual"])]
    assert len(B) == 23 and sum(r["accepted"] for r in B) == 16 and len(out) == 34
    write("areas_23.csv", B)
    sums = []
    for sample, group, key in (
        [
            ("all", B, "manual"),
            ("accepted", [r for r in B if r["accepted"]], "manual"),
            ("rejected", [r for r in B if not r["accepted"]], "manual"),
        ]
        + [
            (name, [r for r in B if r["roll"] == name], "manual")
            for name in sorted(set(r["roll"] for r in B))
        ]
        + [
            ("without " + k, [r for r in B if np.isfinite(r["omit_" + k])], "omit_" + k)
            for k in "KMR"
        ]
    ):
        for method in ("single", "raw_cross", "screened_cross", "screened_single"):
            field = "single" if method.endswith("single") else "raw_cross"
            vals = [
                diff(r[field], r[key])
                for r in group
                if np.isfinite(r[field])
                and (not method.startswith("screened") or r["accepted"])
            ]
            sums.append(
                dict(
                    group=sample,
                    method=method,
                    ref_n=len(group),
                    reported=len(vals),
                    within3=sum(x <= 3 for x in vals),
                    within5=sum(x <= 5 for x in vals),
                    over5=sum(x > 5 for x in vals),
                    median_pct=np.median(vals) if vals else "",
                    max_pct=max(vals) if vals else "",
                )
            )
    write("summary.csv", sums)
    for r in out:
        if r["turned"]:
            assert not r["accepted"] and not np.isfinite(r["manual"])
    print(
        "Recomputed", len(out), "including", sum(v["turned"] for v in out), "controls."
    )
    print(
        "Single on controls", sum(r["turned"] and np.isfinite(r["single"]) for r in out)
    )
    print(
        "Single on 4 without reference",
        sum(
            not r["turned"]
            and not np.isfinite(r["manual"])
            and np.isfinite(r["single"])
            for r in out
        ),
    )


if __name__ == "__main__":
    run()
