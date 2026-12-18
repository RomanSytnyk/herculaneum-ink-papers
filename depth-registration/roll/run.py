"""Recalculate the roll and development fragment results using the standard library."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, fmean

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ORDER = ("w029", "w033", "w047", "w051", "343")
DIRECT = ("FF", "LF", "FL", "LL")
CONTROLS = ("coupled", "independent", "zero", "own", "intact_coupled", "intact_independent")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs():
    for line in (HERE/"inputs.sha256").read_text(encoding="utf-8").splitlines():
        digest, filename = line.split("  ")
        require(hashlib.sha256((DATA/filename).read_bytes()).hexdigest() == digest,
                "Checksum mismatch for " + filename)


def p90(values):
    z = sorted(values)
    i = .9*(len(z)-1)
    j = math.floor(i)
    return z[j] + (i-j)*(z[math.ceil(i)]-z[j])


def alignment(src):
    starts = read(src/"origins.csv")
    patches = read(src/"patches.csv")
    windows = json.loads((DATA/"windows.json").read_text(encoding="utf-8"))
    require(len(starts) == 10 and len(patches) == 261, "Incomplete alignment records")
    result = []
    for name in ORDER:
        rows = [r for r in patches if r["window"] == name]
        train = [r for r in rows if r["group"] == "0"]
        test = [r for r in rows if r["group"] == "1"]
        require(min(len(train), len(test)) >= 10, "Not enough patches for " + name)
        dy, dx = [round(median(int(r[k]) for r in train)) for k in ("dy", "dx")]
        errors = [math.hypot(int(r["dy"])-dy, int(r["dx"])-dx) for r in test]
        ncc = median(float(r["score"]) for r in test)
        lead = median(float(r["score"])-float(r["wrong"]) for r in test)
        gate = ncc >= .35 and lead >= .15 and median(errors) <= 3 and p90(errors) <= 6
        if name != "343":
            gate = gate and min(windows[name]["coverage"]) >= .85
        for role, size in (("fine", 118 if name == "343" else 109),
                           ("coarse", 31 if name == "343" else 28)):
            entry, = [r for r in starts if r["window"] == name and r["role"] == role]
            p = float(entry["peak"])
            gate = gate and float(entry["rise"]) >= 5 and min(p, size-1-p)*float(entry["step"]) >= 85
        result.append(dict(window=name, train=len(train), test=len(test), dy=dy, dx=dx,
                           median_r=ncc, median_lead=lead, median_error=median(errors),
                           p90_error=p90(errors), passed=gate))
    return result


def pooled(rows):
    # Equal weight per occupied cell, equal weight per observation inside a cell.
    def moment(column):
        return fmean(float(r[column])/int(r["n"]) for r in rows)
    x, y = moment("sx"), moment("sy")
    xx, yy, xy = moment("sxx"), moment("syy"), moment("sxy")
    require(xx > x*x and yy > y*y, "A contrast has zero variance")
    rho = (xy-x*y) / math.sqrt((xx-x*x)*(yy-y*y))
    q = 1 - (xx-2*xy+yy)/yy
    return rho, q, xx, moment("reconstruction_sse")


def groups(src):
    groups = defaultdict(list)
    for r in read(src/"cells.csv"):
        key = (r["window"], r["mode"], int(r["draw"]), int(r["step"]), int(r["width"]))
        groups[key].append(r)
    require(len(groups) == 5*(4 + 32*6 + 27), "Unexpected number of cell groups")
    support = {}
    values = {}
    for key, rows in groups.items():
        name = key[0]
        counts = {int(r["cell"]):int(r["n"]) for r in rows}
        require(len(counts) == len(rows) and min(counts.values()) > 0, "Invalid cell counts")
        meta, = {(int(r["sites"]), int(r["matched"]), int(r["clipped"])) for r in rows}
        require(support.setdefault(name, (counts, meta[0])) == (counts, meta[0]),
                "Support changed for " + name)
        values[key] = (*pooled(rows), *meta)
    return values, support


def crossings(values, support):
    rows = []
    for name in ORDER:
        counts, sites = support[name]
        entry = dict(window=name, triples=sum(counts.values()), cells=len(counts), sites=sites)
        for tag in DIRECT:
            entry["r"+tag], entry["Q"+tag] = values[name, tag, -1, 0, 0][:2]
        rows.append(entry)
    # The development fragment has no weight in either roll mean.
    windings = rows[:-1]
    result = dict(window="roll_mean", triples=sum(r["triples"] for r in windings), cells="", sites="")
    for tag in DIRECT:
        for metric in ("r", "Q"):
            result[metric+tag] = fmean(r[metric+tag] for r in windings)
    return windings + [result, rows[-1]]


def shuffle(values):
    draws, summary = [], []
    for name in ORDER:
        rows = []
        for j in range(32):
            d = dict(window=name, draw=j)
            for tag in CONTROLS:
                rho, q, _, _, sites, matched, _ = values[name, tag, j, 0, 0]
                d[tag] = rho
                d[tag+"_Q"] = q
                if tag == "coupled":
                    d["matched"] = matched/sites
            d["gap"] = d["coupled"] - d["independent"]
            rows.append(d)
        draws.extend(rows)
        row = dict(window=name, repeats=len(rows))
        for k in ("coupled", "independent", "gap", "coupled_Q", "independent_Q", "matched"):
            row[k] = fmean(d[k] for d in rows)
        row["min_gap"] = min(d["gap"] for d in rows)
        row["max_gap"] = max(d["gap"] for d in rows)
        row["passed"] = row["gap"] >= .10 and abs(row["independent"]) <= .05
        summary.append(row)
    return draws, summary


def storage(values):
    rows, summary = [], []
    for step in (5, 10, 20):
        for width in range(15, 56, 5):
            checks = []
            for name in ORDER:
                _, q0, power = values[name, "FF", -1, 0, 0][:3]
                _, q, _, sse, sites, _, clipped = values[name, "storage", -1, step, width]
                err = math.sqrt(sse/power)
                checks.append(dict(window=name, step=step, width=width, clamped=clipped/(7*sites),
                                   NRMSE=err, original=q0, Q=q, diff=q-q0,
                                   passed=err <= .10 and abs(q-q0) <= .02))
            rows.extend(checks)
            summary.append(dict(step=step, width=width, max_NRMSE=max(r["NRMSE"] for r in checks),
                                max_abs_delta_Q=max(abs(r["diff"]) for r in checks),
                                passed=sum(r["passed"] for r in checks)))
    return rows, summary


def check(reg, direct, perm, limits):
    for i, row in enumerate(reg):
        require(row["passed"], "Failed alignment for " + row["window"])
        if i < 4:
            require(row["test"] == (27, 19, 31, 30)[i] and
                    round(row["median_r"], 3) == (.924, .898, .874, .886)[i],
                    "Registration differs from section 3.1")
    q90 = [z["p90_error"] for z in reg[:4]]
    require(min(q90) == 2 and round(max(q90), 2) == 2.24, "Displacement range differs")
    published = (
        (75033, .944, .274, .336, .771),
        (63173, .916, .317, .366, .693),
        (85308, .913, .351, .424, .721),
        (82093, .926, .334, .362, .726),
        (305607, .925, .319, .372, .728),
        (83415, .932, .320, .452, .822)
    )
    for row, expected in zip(direct, published):
        observed = (row["triples"], *(round(row["r"+tag], 3) for tag in DIRECT))
        require(observed == expected, "Table 2 differs for " + row["window"])
        for m in ("Q", "r"):
            require(row[m+"FF"] > row[m+"LF"] and row[m+"LL"] > row[m+"FL"],
                    "Crossed order differs for " + row["window"])
    require(sum(r["triples"] >= 3000 and r["cells"] >= 8 for r in direct[:4]) >= 3,
            "Too few eligible windings")
    require(tuple(round(direct[4]["Q"+tag], 3) for tag in DIRECT) == (.850, .065, -1.297, .499),
            "Roll Q differs")
    require([r["passed"] for r in perm] == [True, False, False, True, True] and
            all(r["coupled_Q"] < 0 and abs(r["independent"]) <= .05 for r in perm),
            "Permutation decisions differ")
    require([round(r["gap"], 3) for r in perm] == [.139, .094, .082, .208, .260], "Figure 2A differs")
    lim = {(r["step"], r["width"]):r for r in limits}
    require(lim[5, 40]["passed"] == 2 and lim[5, 45]["passed"] == 5 and
            round(lim[5, 45]["max_NRMSE"]*100, 2) == 6.57 and
            round(lim[5, 45]["max_abs_delta_Q"], 4) == .0059 and
            lim[5, 55]["max_NRMSE"] < 1e-6 and
            round(lim[10, 55]["max_NRMSE"]*100, 1) == 25.9,
            "Storage checks differ from section 3.2")


def same_rows(derived, reference, label, abs_tol):
    require(len(derived) == len(reference), "Different row count in " + label)
    for i, (new, old) in enumerate(zip(derived, reference), start=1):
        for k, expected in old.items():
            value = new[k]
            if isinstance(expected, float):
                match = math.isclose(value, expected, abs_tol=abs_tol, rel_tol=0.0)
            else:
                match = expected == value
            require(match, f"{label} mismatch in record {i}, column {k}")


def run(out, src=DATA):
    if out.resolve() in (src.resolve(), DATA, HERE):
        raise ValueError("Choose a separate output directory")
    verify_inputs()
    reg = alignment(src)
    values, support = groups(src)
    direct = crossings(values, support)
    draws, perm = shuffle(values)
    detail, limits = storage(values)
    check(reg, direct, perm, limits)
    if src.resolve() != DATA:
        original, counts = groups(DATA)
        require(support == counts, "Regenerated cell support differs")
        same_rows(reg, alignment(DATA), "registration", 1e-6)
        same_rows(direct, crossings(original, counts), "crossed references", 1e-5)
        same_rows(draws, shuffle(original)[0], "shuffle", 1e-6)
        same_rows(detail, storage(original)[0], "storage", 1e-6)
        print("Raw-block and archived results agree for all five windows.")
    out.mkdir(exist_ok=True, parents=True)
    for filename, rows in (("registration.csv", reg), ("table2.csv", direct),
                           ("draws.csv", draws), ("figure2a.csv", perm),
                           ("storage.csv", detail), ("figure2b.csv", limits)):
        write(out/filename, rows)
    print("Roll checks passed. Four windings, 305607 triples. One development fragment, 83415 triples.")
    print("Table 2 and Figures 1 and 2. Checks included 160 permutations and 135 storage settings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path, default=DATA,
                        help="read the three CSV files regenerated by rebuild.py")
    opts = parser.parse_args()
    run(opts.out, opts.inputs)

