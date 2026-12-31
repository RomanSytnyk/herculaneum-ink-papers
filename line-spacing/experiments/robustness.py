"""Seed sensitivity and exclusion of known segment overlaps."""

import csv
import numpy as np
from areas import read, root, write
from audit.sensitivity import chance_check


def go():
    raw = read("data/areas.csv")
    A = {int(r["id"]): r for r in csv.DictReader(open("areas_all.csv"))}
    previous = {r["segment"] for r in read("data/test1_program.csv")}
    z = np.load(root / "data/areas.npz")
    trials = []
    unique = []
    reasons = []
    for i, r in enumerate(raw):
        if r["set"] != "test2" or r["turned"] == "1":
            continue
        j = int(r["sheet"])
        v = A[j]
        fixed = int(v["halves"]) and int(v["transpose"])
        runs = (
            chance_check(z[f"p{i}"].astype(float), z[f"c{i}"], range(1001, 1021))
            if fixed
            else [False] * 20
        )
        trials.append(
            dict(
                id=j,
                base=v["accepted"],
                manual=v["manual"],
                accepted=sum(runs),
                **{"seed" + str(1001 + n): int(q) for n, q in enumerate(runs)},
            )
        )
        if r["segment"] in previous:
            reason = "prior identifier"
        elif r["scroll"] == "PHerc0139" and int(r["winding"]) == 46:
            reason = "overlap w045"
        else:
            reason = "kept"
            unique.append(v)
        reasons.append(
            dict(
                id=j,
                roll=r["scroll"],
                wind=r["winding"],
                segment=r["segment"],
                status=reason,
            )
        )
    write("seeds.csv", trials)
    write("prior_overlap.csv", reasons)
    print(
        "Changed",
        [
            (r["id"], r["accepted"], r["manual"])
            for r in trials
            if r["accepted"] != 20 * int(r["base"])
        ],
    )
    print("Distinct", len(unique), len(set(r["segment"] for r in unique)))
    fresh = [r for r in unique if np.isfinite(float(r["manual"]))]
    print(
        "Of these, manual",
        len(fresh),
        "distinct",
        len(set(r["segment"] for r in fresh)),
    )
    for k in ("single", "raw_cross", "screened"):
        e = [
            float(r["single_pct" if k == "single" else "raw_cross_pct"])
            for r in fresh
            if k != "screened" or int(r["accepted"])
        ]
        print("Restricted ", k, len(e), sum(x <= 5 for x in e), np.median(e), max(e))
    print(
        "areas with no reference accepted",
        [
            (r["id"], r["accepted"])
            for r in trials
            if not np.isfinite(float(r["manual"]))
        ],
    )


if __name__ == "__main__":
    go()
