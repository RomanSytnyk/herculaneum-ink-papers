# Repeating the score calculation on CPU

I used reader-v3 on Apple MPS for the paper. This optional script runs on
CPU and reads local files. It starts after the paired surface and tangent
experiment (PTAN) in the [earlier study](../../surface-geometry/pipeline/docs/study.md).

Use Python 3.11 and the pipeline's [inference environment](../../surface-geometry/pipeline/docs/inference.md).
Keep these files in the prepared pipeline tree.

* Under `data/`, keep the native CT blocks, manifests, meshes, point
  tables, crop lists, canvas correction and probe files used by script 80.
* Keep `results/infer_full/{scroll}/origins.json` and the completed
  `results/ptan/pairs_{scroll}.npz` for 0841 and 1447. Each archive
  supplies the earlier scores, point order and mask counts.
* Use the local Villa 47a9c37 source and reader-v3 checkpoint under
  `thirdparty_p1v2/` as in the pipeline. The same layout under
  `INK_ASSETS` also works.

Run these commands from `depth-surface/method/`. The first checks the
cohorts, reference scores and CT inventory without loading the model.
The second can take many hours. Use a new output directory.

```sh
python -I -B replay.py ../../surface-geometry/pipeline scores
python -I -B replay.py ../../surface-geometry/pipeline scores --run
```

For each crop the script groups up to two points at a time. It passes
the four [input pairs](README.md) directly to the model, with one call
per mode. It saves each completed scroll as `scores/results_{scroll}.npz`.
Keep these point records private. The script also writes `local_estimates.csv` and
`local_contrasts.csv` for your run. These use the same paired draws and require
the original setting to match your local reference to within 0.0005 in each
AUC and the difference. They leave the published counts unchanged.

CPU scores can differ from the MPS scores, even when the inputs match.
The earlier point scores are private. If your PTAN reference differs,
you can compare the four modes locally. The paper's encoder requires
the exact original reference and cohort. It also checks the two S0 AUCs
and their difference against the reference within 0.0005.

For an exact match to the archived input and scores, the author can run
`python -I -B ../normalisation/encode.py scores counts`.

I checked the renderer and all four settings with reader-v3 on CPU at one point per scroll. The largest absolute difference from the MPS scores was below 0.0000002. I also checked batch ordering with a test model. The full CPU replay has yet to be tested.
