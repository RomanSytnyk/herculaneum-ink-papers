# A complete prediction from one PHerc0841 crop

I sorted the PHerc0841 crop origins by Z, Y and X. The first crop starts at (12768, 4123, 3990). The input was a 266³ cube of native 9.366 µm CT. The two networks ran on Apple MPS with PyTorch 2.15.0. I started with an empty m7 cache. The detector received neither a reference mesh nor ink annotations.

The run took 276.5 seconds and processed 232 reader patches. Of 18,821,096 voxels, 5,439,883 received a score. The quantised m7 field, ink score bytes and write flags matched the archived crop exactly. I compared the saved arrays before overlap blending. I did not compare intermediate floating-point activations.

In a separate evaluation I replaced this single crop in the original set of 156 PHerc0841 records. At least one of the five sample positions fell inside the cube for 32 points. The cube contributed a recorded value at 24 of those points. All 15,000 sample bytes, 15,000 write flags and 3,000 point maxima remained unchanged. The other 155 records came from the archive. I did not repeat inference on a second scroll.

## Repeat the crop run

Run the commands from the root of this folder. Set up the models listed in [the inference guide](inference.md). Install the dependencies in `requirements-inference.txt`. Run the first command, then obtain the 27 objects from the listed sources and save them under `data/` using the paths in column two. The second command checks the files. Use new paths for both work and cache. The example reads the first origin from the saved comparison, so you can run it before selecting any points.

```sh
python -I scripts/inputs.py list 0841 --crop 0
python -I scripts/inputs.py verify 0841 --crop 0
OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 python -I -B scripts/73_infer_volume.py run \
  --device mps --voxel-um 9.366 --batch 4 --skip-redundant 0.05 --slab 2 \
  --manifest PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0 \
  data/p9_eval_ct:data/p3s4_eval_ct_manifest.json,data/p9_evalx_manifest.json \
  data/p1v2_ct:data/p1v2_ct_manifest.json --shape 19400 7703 7703 \
  --example 0841 --work work/one --m7-cache work/one_m7 \
  --limit 1 --no-assemble
```

## Check the three arrays

```sh
python -I scripts/check_crop.py work/one_m7/P_12768_4123_3990.npz work/one/crop_12768_4123_3990.npz
```

The checker compares the origin, array shapes and SHA-256 digests with the [recorded comparison](../summary/mps_0841.json). It hashes each array in C order after unpacking the write mask. This avoids dependence on ZIP compression or file timestamps. The expected count is 5,439,883 written voxels. If a digest differs, first check the input objects, checkpoint versions and inference settings. Numerical differences near a tracing threshold can change which patches the reader sees.

The timings cover different steps. The original prediction reused an m7 field. The 276.5-second run computed that field from CT. To repeat the point substitution, regenerate the other 155 crop records locally.
