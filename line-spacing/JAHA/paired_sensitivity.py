"""Additional checks of the paired reference windows for column 6 of PHerc. 1667."""
import argparse
import csv
from io import StringIO
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def calculate():
    pairs = read("placement/pairs.csv")
    segments = sorted({r["segment"] for r in pairs})
    shifts = read("reassessment/boundary_offsets.csv")
    if len(segments) != 3 or len(pairs) != 6:
        raise ValueError("Check reference segments and window pairs")
    yield ["threshold", "omitted_segment", "max_shift_mm", "upper_mm", "lower_mm",
           "positions", "both_three", "three_then_four", "both_four", "other"]
    for omit in ["none", *segments]:
        selected = [s for s in segments if s != omit]
        spacing = [median(median(float(r[f"cross_{side}_mm"]) for r in pairs if r["segment"] == s)
                          for s in selected) for side in ("upper", "lower")]
        for threshold in (128, 96, 192):
            for limit in (0, .5, 1):
                group = [r for r in shifts if int(r["threshold"]) == threshold and
                         max(abs(float(r[k + "_shift_mm"])) for k in ("upper", "lower")) <= limit]
                if len(group) != (int(4 * limit) + 1) ** 2:
                    raise ValueError("Incomplete offset grid")
                predictions = [tuple(math.floor(float(r["distance_mm"]) / s + .5) - 1
                                     for s in spacing) for r in group]
                cells = [predictions.count(x) for x in [(3, 3), (3, 4), (4, 4)]]
                yield [threshold, omit, limit, *spacing, len(group), *cells, len(group) - sum(cells)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new CSV file")
    dest = parser.parse_args().out
    output = StringIO()
    csv.writer(output, lineterminator="\n").writerows(calculate())
    if dest:
        with dest.open("x", encoding="utf-8", newline="") as stream:
            stream.write(output.getvalue())
    elif (ROOT / "controls/paired_sensitivity.csv").read_text() != output.getvalue():
        raise ValueError("Counts differ from controls/paired_sensitivity.csv")
    else:
        print("Verified 36 combinations of threshold, segment exclusion and offset range")


if __name__ == "__main__":
    main()
