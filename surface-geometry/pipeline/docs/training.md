# Training the three stos variants

UF uses PHerc0139 seed scribbles and a native scan interpolated onto the finer training grid. S9 uses seven PHerc0814 tiles with pseudo-labels from reader-v3. Of the positive centre-layer labels, 59.2% lay above the local CT threshold for papyrus. I kept all seven tiles despite falling short of the planned 60%. S9b uses five PHerc0139 tiles with released [native ink masks](https://huggingface.co/scrollprize/ink_9um). Both native runs set the tube radius to zero.

## Dependencies and files

Use a working copy with `requirements-training.txt` and the [training and evaluation inputs](study.md#obtain-inputs). Run the calibration step with a metadata index that includes PHerc0139. Keep this version of villa separate from the reader installation.

1. Copy the seven Python files listed in [stos.sha256](stos.sha256) from [villa at f761247](https://github.com/ScrollPrize/villa/tree/f76124709b200dd6ba411bf048378f5761795f89/vesuvius/src/vesuvius/ink_detection/stos) to `external/villa_stos/pkg/vesuvius/ink_detection/stos/`. Check the digests relative to `ink_detection/`.
2. Place an empty `__init__.py` in each of `vesuvius/` and `vesuvius/ink_detection/`. Copy [volume_io.py](../scripts/volume_io.py) into `vesuvius/ink_detection/` for inference on in-memory blocks.
3. Put the [parent checkpoint](https://huggingface.co/scrollprize/stos) in the path given in [models.sha256](models.sha256). For UF place [stos_ink_labels.parquet](https://huggingface.co/buckets/scrollprize/datasets/tree/stos) in `external/`. Its SHA-256 is `cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8`.

## Build the training sets

The Parquet file covers six scrolls. For UF the script reads only PHerc0139 rows and keeps the seed scribbles. The original run read the full table before applying the same selection. The S9 inventory lists segment names and object keys only.

Run from the root of the working copy. `P` is an optional additional import directory. With PyArrow installed in the environment it can point to an empty directory.

```sh
P=external/pyarrow
python -I scripts/10_p3s4_plan.py "$P" external/stos_ink_labels.parquet data/uf_transform.json data/uf_shift.json data/p3s4_plan.json data/p3s4_train_labels.parquet data/uf_fetch.json data/p3_ct_manifest.json
python -I scripts/11_p3s4_resample_mirror.py build data/p3s4_plan.json PHerc0139 data/p3s4_mirror.zarr data/p3_ct:data/p3_ct_manifest.json data/p3s4_ct:data/p3s4_ct_manifest.json

S=data/p9_s1:data/p9_s1_manifest.json
python -I scripts/36_p9_labels.py tiles "$P" "$S" data/p9_plan.json data/p9_labels.parquet data/p9_ct_keys.json
python -I scripts/36_p9_labels.py zarr data/p9_plan.json "$S" data/p9_ct:data/p9_ct_manifest.json data/p9_ct.zarr

N=data/p9b_s1:data/p9b_s1_manifest.json,data/p9b_s1:data/p9b_s1b_manifest.json
H=data/p3_ct:data/p3_ct_manifest.json,data/p3s4_ct:data/p3s4_ct_manifest.json
python -I scripts/44_p9b_labels.py tiles "$P" "$N" data/p9b_plan.json data/p9b_labels.parquet data/p9b_ct_keys.json "$H"
python -I scripts/44_p9b_labels.py zarr data/p9b_plan.json data/p9b_s1:data/p9b_s1_manifest.json "data/p9b_ct:data/p9b_ct_manifest.json,$H" data/p9b_ct.zarr "$P"
```

Check the lists of missing and skipped chunks before training. I verified all evaluation inputs. My local copy lacked 383 training objects in `p3_ct` and 305 in `p3s4_ct`. The manifests list their original keys and digests. I did not rebuild the training sets or repeat optimisation for this release.

## Fit and evaluate

Each command previews a training run. Append `--run` to execute it. The default is CPU. The study used `--device mps` with float32, batch size four and 2,500 updates. The hashes identify the original files. A fresh run may produce different bytes even with the same seed.

```sh
python -I scripts/train.py UF
python -I scripts/train.py S9
python -I scripts/train.py S9b
```

The checkpoints are on Zenodo (https://doi.org/10.5281/zenodo.25393124) because of their size. Save them as `runs_p3s4/UF/checkpoint-2500.pt`, `runs_p9/S9/checkpoint-2500.pt` and `runs_p9/S9b/checkpoint-2500.pt` to run the commands below unchanged. The table gives the SHA-256 digests of the label files and of the checkpoints used in the paper.

| Run | Label file SHA-256 | Checkpoint at update 2,500 |
|---|---|---|
| UF | `20f1e86c77dd1e558081ad4d4f8929e8dd04493cad043bb6901a03e1218940cd` | `9bb5c7cb3a7fd5acbe91f9e492b4a012b01f167a33000317c527e000ee96caf0` |
| S9 | `15318ee97da28ea0fc970a1d30218816f7b8654feecfc10dff65458739df6768` | `2a9cdcc551a2436b97bd2d48315c062430e4b0a601197445e04d27a2213a270f` |
| S9b | `0246f16080b9b9085da65120dfc28a79364c56f0e0d35c26cc8462b03d2929e6` | `e6a8b9b439879de623496c95d54dd2f681446a7775e5d79ba43eecdb496f7c39` |

On PHerc0841, U0 and UF use the interpolated grid. U0nat, S9 and S9b use the native grid on both scrolls. Each evaluation uses 3,000 points.

```sh
pkg=external/villa_stos/pkg
parent=external/villa_stos/weights/stos-25.57m-linear-fs4.pt
ct=data/p9_eval_ct:data/p3s4_eval_ct_manifest.json,data/p9_evalx_manifest.json
plan=data/p3s4_eval_plan.json
points=data/p3s4_eval_points.npz
anchor=results/p3s4_anchor_a3.json
python -I scripts/15_p3s4_eval_points.py run "$plan" "$points" "$anchor" "$pkg" "$ct" results/interpolated.npz U0="$parent" UF=runs_p3s4/UF/checkpoint-2500.pt --device cpu
python -I scripts/37_p9_eval_native.py scripts/15_p3s4_eval_points.py "$plan" "$points" "$anchor" "$pkg" "$ct" results/native.npz U0nat="$parent" S9=runs_p9/S9/checkpoint-2500.pt S9b=runs_p9/S9b/checkpoint-2500.pt --device cpu
python -I scripts/15_p3s4_eval_points.py metrics "$points" results/interpolated.json fine=results/interpolated.npz
python -I scripts/15_p3s4_eval_points.py metrics "$points" results/native.json native=results/native.npz
python -I scripts/68_p1447_eval3d.py results/p1447_partB --device cpu
```
