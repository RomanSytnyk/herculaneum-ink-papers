"""Reproduce the additional analyses from derived inputs or local grids. Offline."""

import argparse
import csv
import hashlib
import math
import subprocess
import sys
import tempfile
from pathlib import Path

base = Path(__file__).resolve().parent


def match(x, y):
    if x == y:
        return True
    try:
        a, b = float(x), float(y)
        return (
            math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7)
            or math.isnan(a)
            and math.isnan(b)
        )
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grids",
        type=Path,
        help="Recompute all fragment inputs from a local grids.npz",
    )
    args = parser.parse_args()
    inputs = args.grids.resolve() if args.grids else base / "spectra_and_profiles.npz"
    for entry in (base / "checksums.txt").read_text().splitlines():
        digest, name = entry.split("  ", 1)
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        for script in ("areas.py", "robustness.py", "fragments.py"):
            subprocess.run(
                [sys.executable, "-B", str(base / script), str(base.parent)]
                + ([str(inputs)] if script == "fragments.py" else []),
                cwd=tmp,
                check=True,
            )
        expected = sorted((base / "expected").glob("*.csv"))
        if len(expected) != 11 or {p.name for p in expected} != {
            p.name for p in tmp.glob("*.csv")
        }:
            raise ValueError("Missing or extra results")
        for ref in expected:
            a, b = [list(csv.reader(f.open())) for f in (ref, tmp / ref.name)]
            if len(a) != len(b):
                raise ValueError(ref.name)
            for i, (saved, computed) in enumerate(zip(a, b)):
                if len(saved) != len(computed) or any(
                    not match(x, y) for x, y in zip(saved, computed)
                ):
                    raise ValueError((ref.name, i + 1, saved, computed))
            print("verified", ref.name, len(a) - 1, "rows")


if __name__ == "__main__":
    main()
