"""Check the package and run offline controls without study data or neural networks."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inventory():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    for entry in entries:
        digest, filename = entry.split("  ", 1)
        file = ROOT / filename
        if not file.resolve().is_relative_to(ROOT) or file.is_symlink():
            raise ValueError(f"Unexpected path {filename}")
        content = file.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {filename}")
        if file.suffix == ".py":
            ast.parse(content, filename=filename)
    coverage = json.loads((ROOT / "summary/coverage.json").read_text())
    if (coverage["scroll"] != "PHerc0841" or coverage["segment"] != "w00"
            or coverage["bounds_y0_x0_y1_x1"] != [478, 3372, 878, 3792]
            or coverage["display_limits"] != [89, 213]
            or coverage["pixels"] != 420 * 400 or coverage["written"] != 148213):
        raise ValueError("Figure 3 window or coverage mismatch")
    for field in ("score_sha256", "mask_sha256"):
        if len(bytes.fromhex(coverage[field])) != 32:
            raise ValueError(f"Invalid digest for {field}")
    print(f"Checked {len(entries)} files and the Figure 3 window")


def plot_control():
    import numpy as np
    from PIL import Image
    plot = module("figure3")
    shape = (400, 420)
    values = np.zeros(shape, np.uint8)
    values[0, :6] = [255, 213, 151, 89, 0, 0]
    written = np.zeros(shape, bool)
    written[0, :5] = True
    window = dict(pvol=values, written=written)
    gap = [189, 211, 228]
    expected = [[0]*3, [0]*3, [128]*3, [255]*3, [255]*3, gap]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        plot.draw(window, root)
        with Image.open(root / "figure3.png") as image:
            pixels = np.asarray(image)
        np.testing.assert_equal(pixels.shape, (490, 888, 3))
        np.testing.assert_array_equal(pixels[75, 16:22], expected)
        np.testing.assert_array_equal(pixels[75, 452:458], [[255]*3]*5 + [gap])
        for tag, x in [("score", 16), ("mask", 452)]:
            with Image.open(root / f"w00_{tag}.png") as image:
                np.testing.assert_array_equal(np.asarray(image), pixels[75:475, x:x+420])
    print("Figure 3 contrast limits, recorded zeros and gaps passed")


def controls(volume):
    import numpy as np
    stats = module("metrics")
    y = np.array([False, True, False, True])
    tied = np.array([0., 0., 0., 1.])
    np.testing.assert_equal(stats.auc(tied, y), .75)
    np.testing.assert_allclose(stats.retention(.7, .9), .5)
    draws = stats.resampled_aucs(np.column_stack([tied, tied]), y, np.array([0, 0, 1, 1]), 21)
    np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
    np.testing.assert_array_equal(np.unique(draws), [.5, .75, 1])
    ptan = module("80_ptan_surface_tangent")
    test = ptan.synthetic_anchor(module("p3s4_common"))
    np.testing.assert_equal(test["flat_columns"], 384**2)
    np.testing.assert_equal(test["curved_columns"], 384**2)
    print("AUC ties, paired resampling and PTAN geometry passed")
    sample = module("74_eval_volume").sample
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        shape = (7, 7, 7)
        for k, value in [(0, 80), (2, 120)]:
            p = np.zeros(shape, np.uint8)
            mask = np.zeros(shape, bool)
            mask[3, 3, 4-k] = mask[3, 2, 4-k] = True
            p[3, 3, 4-k] = value
            np.savez(root / f"crop_0_0_{k}.npz", p=p, t=np.packbits(mask))
        points = np.array([[3, 3, 4], [3, 2, 4], [3, 1, 4]])
        offsets, mask = sample(root, [[0, 0, 0], [0, 0, 2]], 7, points, np.tile([1, 0, 0], (3, 1)))
        np.testing.assert_array_equal(offsets.max(axis=1), [100, 0, 0])
        np.testing.assert_array_equal(mask.sum(axis=1), [1, 1, 0])
        np.testing.assert_array_equal(mask[:, 2], [True, True, False])
    ref = json.loads((ROOT / "summary/mps_0841.json").read_text())
    for name in ("score", "written", "m7"):
        np.testing.assert_equal(ref[name]["sha256_archive"], ref[name]["sha256_fresh"])
    print("Overlap, write flags and stored digest pairs passed")
    if volume:
        plot_control()
        with tempfile.TemporaryDirectory() as work:
            module("73_infer_volume").selftest(str(Path(work) / "volume"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hashes-only", action="store_true")
    mode.add_argument("--volume", action="store_true", help="Also test Figure 3 and eight simulated CT cubes")
    args = parser.parse_args()
    inventory()
    if not args.hashes_only:
        controls(args.volume)
