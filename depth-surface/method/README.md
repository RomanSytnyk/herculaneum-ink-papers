# Paired inputs for Table 7B

I sampled the sheet and its tangent plane at the same point. The 17 raw
values at the centre matched. With separate normalisation, the surrounding
values can change how the reader sees that central profile.

Run the example and tests from this folder on a CPU. I used Python 3.11
and NumPy 2.4.6.

```sh
python -I -B paired_inputs.py
python -I -B test_paired_inputs.py
```

The example keeps 96 or 192 of 256 columns. It prints the mean absolute
difference over the 17 central values. This difference is zero whenever
the views share one transformation. With only 96 columns, including the
padding makes the median absolute deviation zero.

| Mode | Fit the transformation | Fill gaps with zero |
|---|---|---|
| S0 | Separately for each view | Before normalisation |
| J0 | Once per pair | Before normalisation |
| S1 | Separately for each view | After normalisation |
| J1 | Once per pair | After normalisation |

I clipped at the 1st and 99th percentiles and subtracted the median.
I divided by 1.4826 times the median absolute deviation. If the scale fell
below 0.000001, I tried the standard deviation before clipping, half the
percentile range and finally one, in that order.

`make_inputs(pair, valid)` takes a float32 array in surface, tangent order
with shape `(2, 17, height, width)`. Depth runs from +8 to −8 voxels.
The Boolean mask marks the columns measured in each view at every depth.
Measured zeros count. The result gives the tiles in table order, a fallback
flag per view and the central difference per mode.

## Optional checks with local files

I compared the inputs with [Villa 47a9c37](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/vesuvius/src/vesuvius/image_proc/intensity/normalization.py).
Set `VILLA` to the root of your local copy. The first test checks the
file hash before calling Villa. The second command
uses the [pipeline renderer](../../surface-geometry/pipeline/scripts/80_ptan_surface_tangent.py)
and SciPy 1.17.1 on flat and curved synthetic sheets.

```sh
python -I -B test_paired_inputs.py --villa "$VILLA/vesuvius/src/vesuvius/image_proc/intensity/normalization.py"
python -I -B test_paired_inputs.py --pipeline ../../surface-geometry/pipeline
```

With the pipeline, `render_inputs(render_pair, raw, origin, mesh, canvas)`
renders a second cube filled with ones to recover the mask. For mode
`k`, `result.tiles[k, :, None]` gives a batch of shape
`(2, 1, 17, 384, 384)`. Pass it directly to the model as a tensor.
The wrapper in `73_infer_volume.py` would normalise the tiles again.

These tests stop at the model input. Repeating the scroll measurements
requires the original CT, meshes, labelled points and reader-v3 weights. See the [CPU replay](SOURCE.md) for the next step.
