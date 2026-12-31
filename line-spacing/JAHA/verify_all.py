"""Verify the archive and repeat the calculations in the order used in the paper."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def integrity():
    files = set()
    for entry in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        if name in files or ".." in Path(name).parts or Path(name).is_absolute():
            raise ValueError(f"Invalid manifest entry: {name}")
        files.add(name)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    print("Verified", len(files), "SHA-256 checksums", flush=True)


def run(*command):
    print("Running", *command, flush=True)
    subprocess.run([sys.executable, "-B", *command], cwd=ROOT, check=True)


def source_maps(folder):
    with (ROOT / "data/maps.csv").open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if len({r["key"] for r in rows}) != 162:
        raise ValueError("Incomplete map inventory")
    for row in rows:
        path = folder / row["key"].replace("/", "__")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Different source map: {path.name}")
    print("Verified 162 source maps", flush=True)


def images():
    from PIL import Image, ImageChops
    for i in range(1, 7):
        name = ROOT / "figures" / f"Fig_{i}"
        with Image.open(name.with_suffix(".tif")) as t, Image.open(name.with_suffix(".png")) as p:
            if t.mode != "RGB" or tuple(t.info["dpi"]) != (300, 300):
                raise ValueError(f"Check print format for figure {i}")
            picture = t if i <= 4 else t.resize((t.width // 2, t.height // 2), Image.Resampling.LANCZOS)
            if p.mode != "RGB" or picture.size != p.size or ImageChops.difference(picture, p).getbbox():
                raise ValueError(f"Check preview of figure {i}")
    print("Verified six TIFF files against the figures in the manuscript", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, help="Local folder with all 162 maps for extract.py")
    parser.add_argument("--integrity-only", action="store_true", help="Only verify SHA-256 checksums")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without optimization")
    integrity()
    if args.integrity_only:
        return
    for script in ("test_spacing", "reproduce", "audit/check_tables", "experiments/replicate",
                   "gaps/replicate", "checks", "columns", "reassess", "window_positions",
                   "control_columns", "paper_tables", "paired_sensitivity"):
        run(script + ".py")
    run("experiments/replicate.py", "--grids", "experiments/grids.npz")
    if (ROOT / "figures/Fig_1.tif").exists():
        images()
    maps = args.maps.resolve() if args.maps else ROOT / "figures/maps"
    if args.maps:
        source_maps(maps)
        with tempfile.TemporaryDirectory() as work:
            run("extract.py", "build", maps, Path(work) / "profiles")
    if args.maps or maps.is_dir():
        run("columns.py", "--maps", maps)
        run("reassess.py", "--maps", maps)
    print("All checks passed.", flush=True)


if __name__ == "__main__":
    main()
