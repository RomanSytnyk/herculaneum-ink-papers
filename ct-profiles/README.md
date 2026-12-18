# Replication files for CT Profiles: tracking missing samples and planning block retrieval for ink detection in incomplete CT scans of Herculaneum papyri

Roman Sytnyk

The software itself is in its own repository, [RomanSytnyk/ct-profiles](https://github.com/RomanSytnyk/ct-profiles). This folder keeps copies of the data files behind the paper's numbers, taken from that repository at version 2.2.0, revision `b858aad`, and a script that recalculates every table and printed value from them.

## Run the check

From this folder run

~~~sh
python3 -I -B run.py
~~~

The script uses the Python standard library. It checks the digests in `inputs.sha256`, recalculates five tables and the printed values and compares them with `expected/`. To compare them with the paper as well, add `--paper path/to/CT_Profiles.md`. A successful run ends with `PASS` and, with the paper, reports that all five tables and the printed values agree.

## Files

| File | Source in CT Profiles | Used for |
|---|---|---|
| `input/sampling.csv` | `docs/sampling.csv` | Sample counts and agreement with vc_reader |
| `input/timing.csv` | `docs/timing.csv` | Table 2 and the native speed-up |
| `input/holdout.csv` | `docs/holdout.csv` | Table 2 and the samples with nonzero fill |
| `input/export.csv` | `docs/export.csv` | Restored gains and the refresh |
| `input/pairs.csv` | `docs/pairs.csv` | Table 3 |
| `input/partial.json` | `integration/flat/partial.json` | Table 4 and Fig. 2 |
| `input/magnitude.json` | `integration/flat/magnitude.json` | Sizes of the score changes |
| `input/label_points.csv` | `integration/flat/labels/label_points.csv` | Table 5, recalculated from the 354 label points |
| `input/results.json` | `integration/flat/results.json` | The stress test, the flat restorations and a cross-check of Table 5 |
| `input/demo.json` | `demo/README.md` and `demo/test_demo.py` | Table 1 |

`sources.sha256` gives the digests of the original files in CT Profiles, so the copies can be compared with that repository. `results.json` holds the stress test with unsupported depths set to 255; the main comparison with zero fill comes from `partial.json`.
