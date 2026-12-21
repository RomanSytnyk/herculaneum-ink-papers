"""Print Table 7B from the paired estimates and contrasts."""
import argparse
import csv
from pathlib import Path
import sys


def read(folder, name, key):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return {(r["scroll"], r[key]): [float(r[k]) for k in ("estimate", "lower", "upper")]
                for r in csv.DictReader(stream) if r.get("metric", "gain") == "gain"}


def cell(values):
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*values).replace("-", "−")


def panel(folder):
    gain = read(folder, "estimates", "mode")
    delta = read(folder, "contrasts", "contrast")
    print("B. Additional tests on the same points. Gain is surface AUC minus tangent AUC. "
          "The change is the gain with a shared scale minus the gain with separate scales. "
          "Brackets give paired 95% intervals.\n")
    print("| Intensity statistics | PHerc. 841 | PHerc. 1447 |")
    print("|---|---|---|")
    for title, key in [
        ("Including padding, separate", "S0"),
        ("Including padding, shared", "J0"),
        ("Change with padding", "J0-S0"),
        ("Valid samples only, separate", "S1"),
        ("Valid samples only, shared", "J1"),
        ("Change with valid samples only", "J1-S1"),
    ]:
        table = delta if "-" in key else gain
        print("| " + title + " | " + " | ".join(cell(table[sc, key]) for sc in ("0841", "1447")) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    panel(parser.parse_args().folder)
