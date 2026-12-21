"""Prepare the four pairs of reader-v3 inputs used in Table 7B, on the CPU."""

from typing import NamedTuple

import numpy as np


MODES = ("S0", "J0", "S1", "J1")


class Inputs(NamedTuple):
    tiles: np.ndarray         # mode, view, depth, row, column
    fallback: np.ndarray      # mode, view
    centre_error: np.ndarray  # mean absolute difference over depth, by mode


def _transform(values):
    """Scale a contiguous float32 group in place. Return the source of the scale."""
    data = values.reshape(-1)
    original_sd = float(data.std())
    low, high = (float(np.percentile(data, q)) for q in (1.0, 99.0))
    data.clip(low, high, out=data)
    centre = float(np.median(data))
    mad = float(np.median(np.abs(data - centre)))
    choices = (("mad", 1.4826 * mad), ("sd", original_sd),
               ("half_span", (high - low) / 2), ("unit", 1.0))
    for source, scale in choices:
        if np.isfinite(scale) and scale >= 1e-6:
            data -= centre
            data /= scale
            return source


def make_inputs(pair, valid):
    """Take a raw (surface, tangent) pair and one geometric mask for all depths.

    The centre must be measured and have the same raw profile in each view.
    Raw intensities are finite CT codes. Smaller tiles are useful for tests.
    Arrays supplied by the caller are left unchanged.
    """
    raw = np.asarray(pair, dtype=np.float32)
    mask = np.asarray(valid)
    if raw.ndim != 4 or raw.shape[:2] != (2, 17):
        raise ValueError("Expected (2, 17, height, width)")
    if mask.dtype != np.bool_ or mask.shape != raw.shape[-2:] or not mask.any():
        raise ValueError("Expected a nonempty Boolean mask on the tile grid")
    y, x = (n // 2 for n in mask.shape)
    if not mask[y, x] or not np.array_equal(raw[0, :, y, x], raw[1, :, y, x]):
        raise ValueError("The pair needs a common measured centre profile")

    # Keep measured zeros. Only the geometric mask marks gaps.
    selected = np.ascontiguousarray(raw[:, :, mask])
    if not np.isfinite(selected).all():
        raise ValueError("Measured CT codes must be finite")
    tiles = np.zeros((len(MODES), *raw.shape), dtype=np.float32)
    fallback = np.empty((len(MODES), 2), dtype=bool)
    for k, mode in enumerate(MODES):
        output = tiles[k]
        if mode.endswith("0"):
            output[:, :, mask] = selected
            group = output
        else:
            group = selected.copy()
        if mode.startswith("S"):
            fallback[k] = [_transform(view) != "mad" for view in group]
        else:
            fallback[k] = _transform(group) != "mad"
        if mode.endswith("1"):
            output[:, :, mask] = group

    central = tiles[:, :, :, y, x].astype(np.float64)
    error = np.abs(central[:, 0] - central[:, 1]).mean(axis=1)
    return Inputs(tiles, fallback, error)


def render_inputs(render_pair, raw, origin, mesh, canvas):
    """Use render_pair from surface-geometry/pipeline/scripts/80_ptan_surface_tangent.py.

    The renderer returns a count. Rendering a constant cube on the same grid
    gives the exact mask, even where an entire measured profile is zero.
    """
    cube = np.asarray(raw, dtype=np.float32)
    pair, count = render_pair(cube, origin, mesh, canvas)
    if pair is None:
        raise ValueError("The renderer rejected this point")
    probe, check = render_pair(np.ones_like(cube), origin, mesh, canvas)
    if probe is None or count != check:
        raise ValueError("The renderer changed the number of valid columns")
    valid = probe[0, 0] == 1
    if valid.sum() != count or not np.all(probe == valid):
        raise ValueError("The constant cube gave inconsistent masks")
    return make_inputs(pair, valid)


def example(width=12):
    """Keep the same central CT profile and vary the surrounding tissue."""
    rng = np.random.default_rng(174)
    pair = rng.integers(30, 101, (2, 17, 16, 16)).astype(np.float32)
    pair[1] += 25
    pair[:, :, 8, 8] = np.arange(60, 77)
    pair[:, :, 5, 6] = 0  # one measured zero profile
    left = (16 - width) // 2
    mask = np.zeros((16, 16), dtype=bool)
    mask[:, left:left + width] = True
    return pair, mask


if __name__ == "__main__":
    print("Synthetic columns   Mode   Centre MAE   Fallback (surface, tangent)")
    for width in (6, 12):
        pair, valid = example(width)
        result = make_inputs(pair, valid)
        for mode, error, flags in zip(MODES, result.centre_error, result.fallback):
            print(f"{valid.sum():5}/{valid.size}            {mode}     {error:.6f}    {flags.tolist()}")
