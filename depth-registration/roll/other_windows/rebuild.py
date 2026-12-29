"""Optional rerun of the five windows from CT blocks held locally by the reader."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ORDER = ("w035", "w039", "w040", "w041", "w044")
BASE = runpy.run_path(str(HERE.parent / "rebuild.py"))
read = runpy.run_path(str(HERE.parent / "run.py"))["read"]


def same(new, old, name):
    if len(new) != len(old):
        raise ValueError("Row count differs in " + name)
    largest = 0
    for a, b in zip(new, old):
        if a.keys() != b.keys():
            raise ValueError("Columns differ in " + name)
        for k in b:
            if a[k] == b[k]:
                continue
            x, y = float(a[k]), float(b[k])
            if "." not in b[k] or not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f"{name}, {b['window']} {k}. Found {a[k]}, expected {b[k]}")
            largest = max(largest, abs(x - y) / max(1, abs(y)))
    print(f"{name}: {len(new)} rows agree. Largest relative difference {largest:.1e}.", flush=True)


def rebuild(roots, out, names):
    for line in (HERE / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch for " + name)
    windows = json.loads((DATA / "windows.json").read_text(encoding="utf-8"))
    chunks = read(DATA / "chunks.csv")
    if len({r["key"] for r in chunks}) != len(chunks) or len(chunks) != 1703:
        raise ValueError("Invalid list of blocks")
    out.mkdir(parents=True, exist_ok=False)
    patches, origins = [], []

    def rows():
        for name in names:
            s, t, mask, reg, start = BASE["collect"](name, roots, chunks, windows)
            patches.extend(reg)
            origins.extend(start)
            print("Rebuilt", name, "from", sum(r["window"] == name for r in chunks), "blocks", flush=True)
            yield from BASE["moment_rows"](name, s, t, mask)

    BASE["write"](out / "cells.csv", rows())
    BASE["write"](out / "patches.csv", patches)
    BASE["write"](out / "origins.csv", origins)
    for name in ("cells.csv", "patches.csv", "origins.csv"):
        same(read(out / name), [r for r in read(DATA / name) if r["window"] in names], name)
    print("PASS. Rebuilt from CT blocks:", ", ".join(names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for the three tables")
    parser.add_argument("roots", nargs="+", type=Path, help="local directories with the CT blocks")
    parser.add_argument("--windows", nargs="+", choices=ORDER, default=ORDER)
    args = parser.parse_args()
    rebuild(args.roots, args.out, args.windows)
