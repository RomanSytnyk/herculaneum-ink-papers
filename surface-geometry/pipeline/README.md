# Ink detection in small CT crops of two Herculaneum scrolls

This folder holds the full code behind the paper "Surface geometry and ink detection in small CT volumes of two Herculaneum scrolls": point selection, geometry, inference, fine-tuning of the three stos variants, evaluation and figures. The code keeps the short names from the analysis. The paper calls PTAN the tangent comparison, PVOL volume scoring and Vb seeded tracing, and its Appendix A holds the tables numbered S1 to S11 here.

I tested how the shape of the papyrus affects ink detection. At each labelled point I compared CT samples taken along the sheet with samples taken along its tangent plane (PTAN). I then traced sheets inside individual CT cubes and wrote the scores back into the volume (PVOL).

| Local comparison | PHerc0841 | PHerc1447 |
|---|---:|---:|
| Voxel pitch | 9.366 µm | 8.64 µm |
| Points | 3,000 | 861 |
| AUC gain from following the sheet | +0.025 | +0.050 |
| AUC with a known seed and normal sign | 0.801 | 0.730 |
| AUC after volume assembly | 0.717 | 0.692 |
| Points with a recorded volume score | 2,464 | 769 |

Both PTAN renders share a mask derived from the reference mesh. Only PHerc1447 met the minimum gain of 0.03. The joint criterion failed. The primary PVOL analysis assigns zero to points without a recorded score. Neither comparison measures reading accuracy.

## Check the code offline

Use Python 3.11 in a separate environment. Run the commands from this folder. The first command checks the package with the standard library alone.

```sh
python -I -B verify.py --hashes-only
python -I -m pip install -r requirements.txt
python -I -B verify.py
python -I -B scripts/figures.py work/figures
```

The tests cover ties in AUC, paired spatial resampling, synthetic surface geometry, overlap and the distinction between a missing score and a recorded zero. The last command draws Figures 1 and 2 from a schematic and the [rounded results](summary/local.csv).

For a longer check, install `requirements-figures.txt` and run `python -I -B verify.py --volume`. It checks the contrast scale and coverage mask in Figure 3 and runs tracing and assembly on eight simulated cubes. These checks need no trained models.

## Reproduce the experiments

- [One crop](docs/mps.md) uses 27 external CT chunks and two models. A previous Apple MPS run reproduced the surface field, ink scores and write mask at all 18,821,096 voxels. The checker compares a new run with the three saved digests.
- [Inference](docs/inference.md) accepts your own cube or a region of a Zarr volume.
- [Study workflow](docs/study.md) covers point selection, geometry, paired renders, volume assembly and the bootstrap. [Training](docs/training.md) covers the three stos adaptations.
- [Figure 3](docs/study.md#project-the-scores-for-figure-3) shows a selected area of PHerc0841 w00. To redraw it, supply the assembled volume, crop records and reference mesh. Compare the raw scores and write flags with the [saved digests](summary/coverage.json).
- [Analysis decisions](protocols/README.md) give the sampling rules, thresholds and departures from the plans. [Numerical results](summary/results.md) distinguish the full cohorts from the local comparisons.

You need external data and model weights to reproduce the study AUCs. This folder contains object names and checksums, aggregate results and code. It omits CT arrays, meshes, individual labels, sample coordinates, maps, point predictions and checkpoints. The offline checks cannot recover confidence intervals from rounded values.

[Apache-2.0](LICENSE) covers my original code. Read the [source credits and conditions](NOTICE.md) before obtaining data or sharing results.
