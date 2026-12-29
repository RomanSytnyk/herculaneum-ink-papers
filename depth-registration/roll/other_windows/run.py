"""Recalculate the shuffle and storage checks for the five windows outside Table 2."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import fmean, median
import tempfile

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ORDER = ("w035", "w039", "w040", "w041", "w044")
# The formulas are the ones used for the five windows in the paper.
BASE = runpy.run_path(str(HERE.parent / "run.py"))
for name in ("crossings", "shuffle", "storage"):
    BASE[name].__globals__["ORDER"] = ORDER
require, read, write = BASE["require"], BASE["read"], BASE["write"]


def verify_inputs():
    lines = (HERE / "inputs.sha256").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ")
        require(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest,
                "Checksum mismatch for " + name)
    require(len(lines) == 5, "Expected five input files")


def alignment():
    starts, patches = read(DATA / "origins.csv"), read(DATA / "patches.csv")
    windows = json.loads((DATA / "windows.json").read_text(encoding="utf-8"))
    result = []
    for name in ORDER:
        rows = [r for r in patches if r["window"] == name]
        train = [r for r in rows if r["group"] == "0"]
        test = [r for r in rows if r["group"] == "1"]
        dy, dx = [round(median(int(r[k]) for r in train)) for k in ("dy", "dx")]
        errors = [math.hypot(int(r["dy"]) - dy, int(r["dx"]) - dx) for r in test]
        ncc = median(float(r["score"]) for r in test)
        lead = median(float(r["score"]) - float(r["wrong"]) for r in test)
        gate = (min(len(train), len(test)) >= 10 and ncc >= .35 and lead >= .15
                and median(errors) <= 3 and BASE["p90"](errors) <= 6
                and min(windows[name]["coverage"]) >= .85)
        for role, size in (("fine", 109), ("coarse", 28)):
            entry, = [r for r in starts if r["window"] == name and r["role"] == role]
            p = float(entry["peak"])
            gate = gate and float(entry["rise"]) >= 5 and min(p, size-1-p)*float(entry["step"]) >= 85
        result.append(dict(window=name, train=len(train), test=len(test), dy=dy, dx=dx,
                           median_r=ncc, median_lead=lead, median_error=median(errors),
                           p90_error=BASE["p90"](errors), passed=gate))
    return result


def direct(values, support):
    # The function in roll/run.py keeps its last window out of the mean. Here all five are windings.
    rows = [r for r in BASE["crossings"](values, support) if r["window"] != "roll_mean"]
    mean = dict(window="mean", triples=sum(r["triples"] for r in rows), cells="", sites="")
    for tag in BASE["DIRECT"]:
        for metric in ("r", "Q"):
            mean[metric + tag] = fmean(r[metric + tag] for r in rows)
    return rows + [mean]


def check(reg, cross, perm, limits):
    require(all(r["passed"] for r in reg), "Failed alignment")
    for r in cross:
        for m in ("r", "Q"):
            require(r[m+"FF"] > r[m+"LF"] and r[m+"LL"] > r[m+"FL"], "Crossed order differs")
    require([round(r["gap"], 3) for r in perm] == [.060, .084, .208, .134, .150],
            "Gains differ from Section 3.2")
    require([r["passed"] for r in perm] == [False, False, True, True, True], "Decisions differ")
    lim = {(r["step"], r["width"]): r for r in limits}
    require(round(lim[5, 45]["max_NRMSE"]*100, 2) == 6.67 and lim[5, 45]["passed"] == 5,
            "Storage error differs from Section 3.2")


def compare(out):
    count = 0
    for path in sorted((HERE / "expected").glob("*.csv")):
        new, old = read(out / path.name), read(path)
        require(len(new) == len(old), "Row count differs in " + path.name)
        for a, b in zip(new, old):
            require(a.keys() == b.keys(), "Columns differ in " + path.name)
            for k in b:
                if a[k] != b[k]:
                    require("." in b[k] and math.isclose(float(a[k]), float(b[k]), rel_tol=1e-10, abs_tol=1e-9),
                            f"{path.name}, {b['window'] if 'window' in b else ''} {k} differs")
        count += 1
    require(count == 6, "Expected six reference tables")


def run(out):
    verify_inputs()
    values, support = BASE["groups"](DATA)
    require(set(support) == set(ORDER), "Unexpected windows")
    reg, cross = alignment(), direct(values, support)
    draws, perm = BASE["shuffle"](values)
    detail, limits = BASE["storage"](values)
    check(reg, cross, perm, limits)
    for name, rows in (("registration", reg), ("direct", cross), ("draws", draws),
                       ("shuffle", perm), ("storage", detail), ("storage_limits", limits)):
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", help="new directory for the six tables")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        target = args.out or Path(tmp)
        if args.out:
            target.mkdir(parents=True, exist_ok=False)
        run(target)
        compare(target)
    print("PASS. Five windows, 160 shuffles and 135 storage settings. Six tables match.")
