"""Compare a fresh PHerc0841 prediction with the study arrays before overlap blending."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path, help="m7 file containing P and lo")
    parser.add_argument("prediction", type=Path, help="PVOL record containing p and t")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    ref = json.loads((root / "summary/mps_0841.json").read_text())
    shape = tuple(ref["shape"])
    with np.load(args.surface, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["lo"], ref["origin"])
        surface = data["P"]
    with np.load(args.prediction, allow_pickle=False) as data:
        score, bits = data["p"], data["t"]
    if bits.dtype != np.uint8 or bits.shape != ((score.size + 7) // 8,):
        parser.error("Unexpected packed write mask")
    if surface.dtype != np.uint8 or score.dtype != np.uint8:
        parser.error("Expected byte arrays for the surface and scores")
    mask = np.unpackbits(bits, count=score.size).reshape(score.shape).astype(bool)
    for name, array in (("m7", surface), ("score", score), ("written", mask)):
        digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
        if array.shape != shape or digest != ref[name]["sha256_archive"]:
            parser.error(f"{name} differs from the study crop. Shape {array.shape}, SHA-256 {digest}")
        print(f"{name}  {digest}  OK")
    print(f"PHerc0841  {mask.sum():,} of {score.size:,} voxels written")


if __name__ == "__main__":
    main()
