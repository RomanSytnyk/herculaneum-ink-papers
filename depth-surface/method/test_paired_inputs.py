"""Synthetic input checks. The default tests require only NumPy."""

import argparse
import hashlib
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np


method = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("paired_inputs.py"))))
VILLA_SHA256 = "61727be786424da9dc95117ab90a20b1044b37a7443daa7653e7e9d3efe895a2"


example = method.example


def scales():
    yield "mad", np.arange(100, dtype=np.float32)
    # One outlier changes the raw SD but is clipped at the 99th percentile.
    yield "sd", np.array([0] * 135 + [4] * 64 + [100], dtype=np.float32)
    yield "half_span", np.array([0] * 197 + [5e-6] * 3, dtype=np.float32)
    yield "unit", np.full(120, 10, dtype=np.float32)


class TestInputs(unittest.TestCase):
    def test_reference_values(self):
        # Mean absolute differences from the pinned Villa implementation.
        for width, expected in ((6, [0.526750, 0, 1.099905, 0]),
                                (12, [0.730698, 0, 1.017089, 0])):
            result = method.make_inputs(*example(width))
            np.testing.assert_allclose(result.centre_error, expected, rtol=0, atol=1e-6)

    def test_pair(self):
        pair, valid = example()
        before = pair.copy()
        tiles, fallback, error = method.make_inputs(pair, valid)
        np.testing.assert_array_equal(pair, before)
        self.assertEqual(method.MODES, ("S0", "J0", "S1", "J1"))
        self.assertEqual(tiles.shape, (4, 2, 17, 16, 16))
        self.assertEqual(tiles.dtype, np.float32)
        self.assertFalse(fallback.any())
        self.assertTrue((error[[0, 2]] > 0).all())
        np.testing.assert_array_equal(error[[1, 3]], 0)
        self.assertTrue((tiles[:2, :, :, ~valid] < 0).all())
        np.testing.assert_array_equal(tiles[2:, :, :, ~valid], 0)
        self.assertTrue((tiles[2:, :, :, 5, 6] < 0).all())
        pair[:, :, ~valid] = np.nan
        np.testing.assert_array_equal(tiles, method.make_inputs(pair, valid).tiles)

    def test_padding(self):
        result = method.make_inputs(*example(6))
        np.testing.assert_array_equal(result.fallback[:2], True)
        np.testing.assert_array_equal(result.fallback[2:], False)
        full = method.make_inputs(*example(16))
        np.testing.assert_array_equal(full.tiles[:2], full.tiles[2:])

    def test_flat(self):
        pair, valid = example()
        pair[1] = pair[0]
        result = method.make_inputs(pair, valid)
        np.testing.assert_array_equal(result.centre_error, 0)
        np.testing.assert_array_equal(result.tiles[::2], result.tiles[1::2])

    def test_scale_per_view(self):
        pair, valid = example(16)
        pair[0] = 0
        pair[1, :, 8, 8] = 0
        result = method.make_inputs(pair, valid)
        np.testing.assert_array_equal(result.fallback[0], [True, False])
        np.testing.assert_array_equal(result.fallback[1], [True, True])

    def test_scales(self):
        for expected, data in scales():
            before = data.copy()
            self.assertEqual(method._transform(data), expected)
            self.assertTrue(np.isfinite(data).all())
            if expected == "sd":
                self.assertAlmostEqual(float(data[-1]), 4 / float(before.std()))
            if expected == "half_span":
                self.assertEqual(data[-1], 2)
            if expected == "unit":
                np.testing.assert_array_equal(data, 0)

    def test_bad_input(self):
        pair, valid = example()
        for wrong in (valid.astype(int), valid[1:], ~valid, np.zeros_like(valid)):
            with self.assertRaises(ValueError):
                method.make_inputs(pair, wrong)
        with self.assertRaises(ValueError):
            method.make_inputs(pair[:, :-1], valid)
        pair[0, 1, 8, 8] += 1
        with self.assertRaises(ValueError):
            method.make_inputs(pair, valid)
        pair[0, 1, 8, 8] -= 1
        pair[1, 1, 5, 6] = np.inf
        with self.assertRaises(ValueError):
            method.make_inputs(pair, valid)


def compare_villa(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != VILLA_SHA256:
        raise ValueError("Expected Villa 47a9c37 normalization.py")
    normalise = runpy.run_path(str(path))["normalize_robust"]
    for _, values in scales():
        expected = normalise(values.copy())
        method._transform(values)
        np.testing.assert_array_equal(values, expected)
    for width in (6, 8, 12, 16):
        pair, valid = example(width)
        tiles = method.make_inputs(pair, valid).tiles
        pair[:, :, ~valid] = 0
        for i, block in ((0, pair), (2, pair[:, :, valid])):
            separate = np.stack([normalise(view.copy()) for view in block])
            shared = normalise(block.copy())
            actual = tiles[i:i + 2]
            if i == 2:
                actual = actual[:, :, :, valid]
            np.testing.assert_array_equal(actual, np.stack((separate, shared)))
    print("Villa 47a9c37 matched all four scale choices and 16 pairs of inputs.")


def check_renderer(root):
    scripts = root / "scripts"
    render = runpy.run_path(str(scripts / "80_ptan_surface_tangent.py"))["render_pair"]
    mesh_type = runpy.run_path(str(scripts / "p3s4_common.py"))["Tifxyz"]
    y, x = np.indices((24, 24), dtype=float) - 12
    cube = np.indices((64, 64, 64), dtype=np.float32)[0]
    canvas = np.array([239.5, 239.5])
    for curvature in (0, 0.04):
        mesh = mesh_type(np.stack((32 + 5*x, 32 + 5*y, 32 + curvature*(x*x + y*y))))
        result = method.render_inputs(render, cube, np.zeros(3), mesh, canvas)
        np.testing.assert_array_equal(result.tiles.shape, (4, 2, 17, 384, 384))
        np.testing.assert_array_equal(result.centre_error[[1, 3]], 0)
        same = np.array_equal(result.tiles[:, 0], result.tiles[:, 1])
        if same != (curvature == 0):
            raise AssertionError("Unexpected match between the sheet and plane")
    print("The pipeline renderer passed the flat and curved surface tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--villa", type=Path, help="Local Villa normalization.py")
    parser.add_argument("--pipeline", type=Path, help="Local surface-geometry/pipeline")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestInputs)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.villa:
        compare_villa(args.villa)
    if args.pipeline:
        check_renderer(args.pipeline)
