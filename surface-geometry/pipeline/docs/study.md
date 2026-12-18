# Rebuilding the study

Start with a fresh working copy. Several scripts write local files under `data/` or resume work from `results/`. Keep separate directories for different runs. Commands assume Python 3.11 and the root of this folder.

## Obtain inputs

Run `python -I scripts/inputs.py list 0841` and repeat for `1447` and, if training, `training`. The listings describe several gigabytes of local files. The scripts expect object keys flattened by replacing slashes with double underscores. Respect the original data terms and use the exact names in the second column, relative to `data/`. The inventory excludes historical HTTP 404 responses. The manifests preserve them because some surface renders have empty chunks. Check local files with `python -I scripts/inputs.py verify 0841` and the corresponding commands for the other groups.

## Selection and geometry

Install `requirements-figures.txt`. Obtain the [volume metadata](https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.min.json) from the data provider. Save the decoded JSON as `external/index.json`. The selection uses the revision 2 transform from 20260319124803 to 20250821151531 on PHerc0841. UF also needs revision 2 from 20260102150214 to 20250728140407 on PHerc0139. Check these revisions before running the scripts. A later metadata snapshot may differ.

The calibration step uses the study's median corrections. Scripts 07, 08 and 13 document how I estimated them. The next steps rebuild the point sets and sampling positions. The large label masks must fit in memory.

```sh
python -I -B scripts/prepare.py calibration --index external/index.json
python -I -B scripts/12_p3s4_eval_select.py data/p3s4_meta:data/p3s4_meta_manifest.json,data/p3s4_meta2_manifest.json external/index.json data/p3s4_eval
python -I -B scripts/56_p1v2_stage0.py data/p3s4_eval_points.npz data/p3s4_eval_plan.json results/p3s4_anchor_a3.json data/p1_mesh:data/p1_mesh_manifest.json data/p1v2_meta data/p9_eval_ct:data/p3s4_eval_ct_manifest.json,data/p9_evalx_manifest.json results/stage0.json data/p1v2_crops.json data/needed_sv.json data/needed_ct.json
python -I -B scripts/58_p1v2_canvas_fix.py data/p3s4_eval_points.npz data/p3s4_eval_plan.json results/p3s4_anchor_a3.json data/p1_mesh:data/p1_mesh_manifest.json data/p1v2_meta data/p1v2_canvas_fix.npz results/canvas.json
python -I -B scripts/66_p1447_stage0.py
python -I -B scripts/prepare.py 0841
python -I -B scripts/prepare.py 1447
```

Expect 3,000 local points in 156 crops on PHerc0841 and 861 in 120 crops on PHerc1447. I verified the regenerated order, class labels, block assignments, crop origins, coordinates and normals against the study records.

Run `python -I -B tests/ct_profiles.py` to check the reference profiles and central samples against local CT before loading either network. Once PTAN finishes, the same test also checks the common pixel counts against your saved pairs.

## Surface reader, local tracing and PTAN

Set up the [model files](inference.md) under the root of this folder. The script numbers follow the original study log. Run each step in a separate process. These commands can take many hours on CPU.

```sh
python -I scripts/60_p1v2_reader.py results/p1v2_stage1 --device cpu
python -I scripts/67_p1447_reader.py results/p1447_partA --device cpu
python -I scripts/63_p1v2_m7.py results/p1v2_stage2a --patch 128 --device cpu
python -I scripts/69_p1447_m7.py results/p1447_partC1 --patch 128 --device cpu
python -I scripts/64_p1v2_icu.py results/p1v2_stage2b3 --device cpu
python -I scripts/65_p1v2_icu_variants.py results/p1v2_stage2b3v --device cpu
python -I scripts/70_p1447_icu.py results/p1447_partC2 --device cpu
python -I scripts/80_ptan_surface_tangent.py preflight . results/ptan
python -I scripts/80_ptan_surface_tangent.py run . results/ptan --device cpu --budget-minutes 20
```

PTAN saves partial results. Repeat the last command on the same device to resume. It reads the local point order from the probes and the masked scores from the single-tile runs. Script 65 retains the historical development bootstrap. The [analysis notes](../protocols/README.md) explain the registered seed used in the paper.

## Surface and orientation checks

After the tracing runs, retain the per-crop m7 fields. Run the three orientation rules and recompute the localisation and sign intervals.

```sh
python -I -B scripts/72_orientation_rule.py run 0841 results/por/0841
python -I -B scripts/72_orientation_rule.py run 1447 results/por/1447
python -I -B scripts/geometry.py
```

## Assembled volume

Use the origins generated above. The following commands use the original CT object manifests. They compute m7 anew. To reuse an existing cache, supply `--m7-cache DIR` with files named `P_Z_Y_X.npz` by origin, each containing the byte field `P`. The volume output directory must be new.

```sh
base=results/infer_full/0841
python -I scripts/73_infer_volume.py run --voxel-um 9.366 --device cpu --skip-redundant 0.05 \
  --manifest PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0 \
  data/p9_eval_ct:data/p3s4_eval_ct_manifest.json,data/p9_evalx_manifest.json data/p1v2_ct:data/p1v2_ct_manifest.json \
  --shape 19400 7703 7703 --origins-json "$base/origins.json" --work "$base/work" --out "$base/out.zarr"
python -I scripts/74_eval_volume.py 0841 "$base/work" --output "$base/eval_points.npz"

base=results/infer_full/1447
python -I scripts/73_infer_volume.py run --voxel-um 8.64 --device cpu --skip-redundant 0.05 \
  --manifest PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0 \
  data/p1447_ct:data/p1447_ct_manifest.json --shape 24297 8343 8343 \
  --origins-json "$base/origins.json" --work "$base/work" --out "$base/out.zarr"
python -I scripts/74_eval_volume.py 1447 "$base/work" --output "$base/eval_points.npz"
```

Script 74 samples five positions along each reference normal from the unblended records. Use `--check PATH` to compare against your own previous output.

## Project the scores for Figure 3

To draw the two panels, assemble PHerc0841 and keep the native w00 mesh in `data/p1_mesh/`. Under `results/infer_full/0841/` the script reads `out.zarr`, `origins.json` and the per-crop files in `work/`, including the skip records. The projection uses no published score maps or ink annotations.

```sh
python -I -B scripts/figure3.py work/figure3
cmp work/figure3/coverage.json summary/coverage.json
```

Use a new output directory. If the data live elsewhere, add `--root PATH` pointing to the directory containing `data/` and `results/`. The script writes `figure3.png`, separate score and mask panels, and `coverage.json`. Add `--keep-window` to save the numerical arrays locally. The JSON comparison checks the bounds, count, display limits and SHA-256 digests of the two arrays before rendering. Each digest covers one byte per pixel in row order, with flags stored as 0 or 1.

The 420 × 400 window starts at (x, y) = (3372, 478) on the zero-based mesh canvas for segment `20260220213127-w00`. For each pixel the script takes the maximum of five sampled scores along the reference normal, from −2 to +2 voxels. It reads the packed flags separately. One recorded value at any offset makes a pixel white in the coverage mask, even when the score is zero. Blue marks missing values in both panels.

The score panel runs from white at 89 to black at 213. Values outside that range saturate. To recalculate these limits, assemble both scrolls, supply the w058 and w060 meshes in `data/p1447_bucket/` and run the following command.

```sh
python -I -B scripts/figure3.py work/contrast-check --check-contrast
```

The calculation pools recorded scores from three 2,560 × 1,280 windows. Their top left corners (x, y) are (1616, 1656) on w00, (1440, 2928) on w058 and (1512, 2960) on w060. The 65th and 99.5th percentiles use NumPy's `nearest` method. I fixed the scale before examining the additional w00 detail in Figure 3. The AUC calculations use the original scores.

## Paired intervals

```sh
python -I -B scripts/metrics.py 0841
python -I -B scripts/metrics.py 1447
```

These commands need the local reader outputs, Vb scores, completed PTAN pairs and sampled PVOL predictions. The Vb interval in Section 3.5 uses the tracing seed. The paired volume comparisons use the PVOL seed. The written-only analysis samples blocks after filtering. Compare your results with the [reported values](../summary/results.md). A partial run cannot reproduce the sample.

## Other analyses

[Training and baseline evaluation](training.md) covers UF, S9 and S9b. The remaining scripts document the auxiliary analyses. Scripts 03, 24, 26, 28, 28b, 48 and 49 concern sheet faces and normal conventions. Scripts 29, 61 and 62 implement the intensity, frozen-feature and texture controls. Script 40 compares meshes. Their extra data, including scroll centres, alternative meshes and the DINOVOL model, must be obtained separately. For the segment inventory, run script 40 in `keys` mode. I have not verified a full rebuild of these auxiliary analyses. For script 61, set `DINOVOL_WEIGHTS` to the local path of the DINOVOL v2 teacher checkpoint (patch size 8, step 352500, revision `6a8cccba`). The study log records the SHA-256 prefix `e041ca87`. I could not verify the full digest during packaging.
