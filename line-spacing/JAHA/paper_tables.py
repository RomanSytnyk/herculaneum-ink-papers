"""Recalculate the six tables in the article. No manuscript file is required."""
import argparse
import csv
from io import StringIO
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mm(value):
    return "" if not value or math.isnan(float(value)) else f"{float(value):.2f}"


def scans():
    groups = {}
    for row in read("data/maps"):
        key = row["key"]
        roll = int(key.split("/")[0].removeprefix("PHerc"))
        voxel = re.search(r"-(\d+\.\d+)um-", key)[1]
        energy = re.search(r"-(\d+)keV-", key)[1]
        groups.setdefault((voxel, energy), set()).add(roll)
    purpose = {"2.399": "Main measurements", "1.129": "Second scan", "7.91": "Additional tests"}
    yield ["papyrus", "voxel_um", "energy_keV", "use"]
    for (voxel, energy), rolls in sorted(groups.items(), key=lambda item: list(purpose).index(item[0][0])):
        yield ["PHerc. " + " and ".join(map(str, sorted(rolls))), voxel, energy, purpose[voxel]]


def manual():
    yield ["experiment", "areas", "program", "manual", "both", "within_3_pct", "within_5_pct",
           "median_difference_pct", "largest_difference_pct"]
    for experiment in ("1", "2"):
        cases = [r for r in read("audit/results") if r["test"] == experiment and r["turned"] == "0"]
        prog = [r for r in cases if r["program_mm"]]
        hand = [r for r in cases if r["second_panel_mm"]]
        diff = [100 * abs(float(r["program_mm"]) / float(r["second_panel_mm"]) - 1)
                for r in hand if r["program_mm"]]
        yield [experiment, len(cases), len(prog), len(hand), len(diff),
               sum(x <= 3 for x in diff), sum(x <= 5 for x in diff), mm(median(diff)), mm(max(diff))]


def fragments():
    yield ["fragment", "lines", "IR_marks_mm", "IR_spectrum_mm", "CT_window_mm",
           "CT_decision", "traced_letters_mm"]
    marks = {r["object"]: r for r in read("expected/row_marks") if r["kind"] == "photo"}
    periods = {r["fragment"]: r for r in read("experiments/expected/paired") if float(r["sigma"]) == 1.5}
    traced = {r["object"]: mm(r["spacing"]) for r in read("data/fragments_program")
              if r["rule"] == "search" and r["image"] == "letters drawn on the photograph"}
    for tag, name in (("Fr143", "Paris 2 Fr. 143"), ("500P2", "500 P2"), ("Fr47", "Paris 2 Fr. 47"),
                      ("51", "51 Cr4 Fr8"), ("1667", "1667 Cr1 Fr3")):
        name = "PHerc. " + name
        m, p = marks[name], periods[tag]
        lines, = set(m["rows"].split())
        period = mm(p["CT_window_mm"])
        decision = "accepted" if p["CT_window_accepted"] == "1" else "rejected"
        yield [name, lines, mm(m["spacing"]), mm(p["IR_mm"]), period,
               decision if period else "", traced.get(name, "Not tested")]


def masks():
    methods = ["image", "neighbours", "constant", "other"]
    yield ["hidden", "areas", "trials", *methods]
    trials = [r for r in read("additional/predictions") if r["test"] == "2" and float(r["tolerance_mm"]) == 1.5]
    grid = {r["area"] for r in read("reassessment/mark_summary") if r["grid"] == "1"}
    for group in ("1", "2", "3", "all", "grid"):
        cases = [r for r in trials if group == "all" or r["hidden"] == group
                 or (group == "grid" and r["area"] in grid)]
        # Cases with no estimate remain in the denominator.
        yield [group, len({r["area"] for r in cases}), len(cases),
               *(sum(r[key] == r["hidden"] for r in cases) for key in methods)]


def columns():
    yield ["column", "segment", "distance_mm", "spacing_mm", "image", "other_segments", "fixed"]
    for r in read("columns/examples"):
        if float(r["upper_offset_mm"]) == float(r["lower_offset_mm"]) == 0:
            yield [r["column"], f"w{int(r['winding']):03d}", mm(r["distance_mm"]), mm(r["pitch_mm"]),
                   r["predicted"], r["other_count"], r["fixed_count"]]


def lacuna():
    yield ["source", "spacing_mm", "intervals", "missing_lines"]
    estimates = {r["source"]: r for r in read("placement/counts")}
    for label in ("lines_6_to_8", "cross_all", "cross_paired_upper", "cross_paired_lower",
                  "common_strip_a", "common_strip_b"):
        r = estimates[label]
        ratio = float(r["distance_mm"]) / float(r["spacing_mm"])
        count = math.floor(ratio + .5) - 1
        if count != int(r["count"]):
            raise ValueError(f"Inconsistent count for {label}")
        yield [label, mm(r["spacing_mm"]), mm(ratio), count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write CSV files to a new directory instead of comparing them")
    dest = parser.parse_args().out
    if dest:
        dest.mkdir(parents=True, exist_ok=False)
    for i, calculate in enumerate((scans, manual, fragments, masks, columns, lacuna), 1):
        output = StringIO()
        csv.writer(output, lineterminator="\n").writerows(calculate())
        name = f"Table_{i}.csv"
        if dest:
            (dest / name).write_text(output.getvalue(), encoding="utf-8")
        elif (ROOT / "tables" / name).read_text(encoding="utf-8") != output.getvalue():
            raise ValueError(f"Different values in {name}")
        else:
            print("Verified", name)


if __name__ == "__main__":
    main()
