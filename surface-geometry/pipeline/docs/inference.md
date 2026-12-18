# Running the detector

The detector reads native CT as a uint8 array in Z, Y, X order. It estimates a surface field with m7, chooses the outward direction by a vote within the cube, traces patches and evaluates reader-v3 on 17 layers per patch. It writes scores up to two voxels on either side of the traced sheet. The detector needs no reference mesh or ink labels for a single cube. The study uses reference geometry to locate regions, evaluate predictions and draw Figure 3.

## External files

Use Python 3.11 with `requirements-inference.txt`. Review the [upstream terms](../NOTICE.md) before obtaining the files. Keep the two villa revisions in separate directories. Use this layout under the root of this folder for the study scripts. For `cube.py`, `73_infer_volume.py` and PTAN you may also point `INK_ASSETS` to another directory with the same layout.

| Local path | Source |
|---|---|
| `thirdparty_p1v2/src/villa_47a9c37/` | [ScrollPrize/villa at 47a9c37](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0), including `ink-detection/` and `vesuvius/src/` |
| `thirdparty_p1v2/reader_v3_hf/reader-v3.pth` | [Domenico Russo, reader-v3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) |
| `thirdparty_m7/src/dna_v0.4.4/` | [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures/tree/d35f85c7b92cbf3e9443b412fdc7c81f8e2e7b12), with `dynamic_network_architectures/` directly below it |
| `thirdparty_m7/files/plans.json` | [m7](https://huggingface.co/scrollprize/surface_m7_nnunet/tree/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20) |
| `thirdparty_m7/files/fold_0__checkpoint_best.pth` | The same release, `fold_0/checkpoint_best.pth`, saved with a double underscore in place of the slash |

The volume driver checks both checkpoint digests and the m7 configuration before loading them. [Model hashes](models.sha256) also cover the external stos checkpoint. The scripts do not install dependencies or download weights. The requirements record the versions in the study environment. Some platforms may need different builds.

## One cube

If you already have a cube, supply a three-dimensional NumPy file with equal side lengths, at least 128 samples per axis and no more than 2,500 µm per side. The two study sizes are 266³ and 289³. A single-cube invocation uses the CPU.

```sh
python -I scripts/cube.py crop.npy prediction.npz --voxel-um 9.366
```

The output contains `score` (uint8), `written` (boolean) and `voxel_um`. Divide scores by 255 for the reader scale. Check the flag before interpreting a zero. The detector can abstain on a whole crop. Use a fresh output name.

For a concrete input, the first study cube of PHerc0841 starts at (12768, 4123, 3990). The first command lists its 27 source chunks, totalling 56,623,104 bytes. The second reads local files. The list contains URL, destination relative to `data/`, byte count and SHA-256, separated by tabs. Obtain the files separately under the applicable data terms.

```sh
python -I scripts/inputs.py list 0841 --crop 0
python -I scripts/inputs.py extract 0841 --crop 0 --output crop.npy
```

## A region of a volume

Use a Zarr v2 array or a group with its full-resolution array at `0`. Coordinates are half-open in Z,Y,X order. This example specifies a region of the PHerc0841 native scan.

```sh
python -I scripts/73_infer_volume.py run --zarr native.zarr --voxel-um 9.366 \
  --roi 12768 13034 4123 4389 3990 4256 --device cpu --threads 4 \
  --skip-redundant 0.05 --work work/region --out work/region.zarr
```

The ROI specifies where to write. The lattice can extend beyond it. For the study crops, generate the origins with [the preparation script](study.md). The Zarr array stores the score volume. Keep the per-crop NPZ records so you can distinguish missing scores from recorded zeros. In those records `p` contains score bytes and `t` contains packed write flags. Overlap weights taper to the crop boundaries. New runs require empty working and output paths.

The study quantised m7 probabilities to bytes before tracing. Fresh and cached predictions now use the same rounding step. Different numerical backends can still move a probability across a tracing threshold. Keep caches separate by scan, model and crop size. To exercise tracing, layer order and overlap without either network, run `python -I scripts/73_infer_volume.py selftest work/synthetic` in a fresh directory.

## Checking the first input

With the listed NumPy version, the PHerc0841 example produces a `266 × 266 × 266` uint8 array. The SHA-256 of `crop.npy` is `670660dea51951b60609b3667fc340060b1890ef61452934dfd7c1c948c32e27`. This digest covers the NumPy file header as well as the voxel bytes. The [array checker](mps.md) compares a fresh surface file and the unblended crop output with the recorded digests.

For this crop the archived run traced 232 reader patches and wrote scores at 28.90% of voxels. Treat these as diagnostic values. Small changes in m7 can affect which patches the tracer accepts. The repository retains only digests and summary statistics for this check.

The [MPS run](mps.md) completed in 276.5 seconds and reproduced all three archived arrays exactly. The four-thread CPU run loaded both models but reached the 1,190-second limit before saving a prediction. I have no fresh CPU prediction for comparison.
