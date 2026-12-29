# Depth registration and surface sampling in ink measurements from X-ray CT of Herculaneum papyri

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128)

The [supplement](Supplement.md) follows the two comparisons in the paper. You can check which responses changed sign at a common depth and how sharing an intensity scale affected the AUC. The measurements use the same fields and scrolls as the paper.

## Run the numerical check

From the repository root, use Python 3.11 or later with NumPy. My versions were Python 3.11.18 and NumPy 2.4.6. No network connection, GPU or model weights are needed.

```sh
python3 -I -B verify.py --integrity --study depth-surface --out results
```

Choose a new directory for the output. Omit `--out results` to run with temporary files. To compare the printed tables in a copy of the current manuscript, use

```sh
python3 -I -B verify.py --integrity --paper path/to/Depth_Surface.md
```

The check compares the acquisition columns in Table 1 with the source inventories, the data rows in Tables 2 to 4, the numerical cells in Tables 5 to 8, all 11 rows of Table 9 and the rows in Supplementary Tables S1 to S7. Table 7A and Table 7B use the same 230 blocks. The verifier compares the class counts and every entry of the original matrices for the sheet and the tangent plane. A file hash checks the copy used for the calculation. It supplies no independent evidence about the scanner settings or the accuracy of the optical registration.

## Find a result

The 43 CSV files include 20 depth tables, ten surface tables, six tables for the paired comparisons and coverage, six for the other windows and one for Table 9. Paths in the last column are relative to the output directory. The CSV files retain more digits than the printed tables.

| Paper | Original analysis | What to open |
|---|---|---|
| Table 1 | Volume and mesh names in the scan inventories | `depth-surface/acquisitions.csv` |
| Table 2 and Figs. 1–2 | [Roll and development fragment](../depth-registration/roll/README.md) | `depth-registration/roll/table2.csv`, `figure2a.csv`, `figure2b.csv` |
| Section 3.2 | [Five other windows](../depth-registration/roll/other_windows/README.md) | `depth-registration/roll/other_windows/shuffle.csv`, `storage_limits.csv` |
| Tables 3–4 and Figs. 3–4 | [Controlled additions](../depth-registration/README.md) | `depth-registration/fragment/table3.csv`, `table4.csv`, `figure3.csv`, `figure4.csv` |
| S1–S3 | Held-out fields, paired signs and cell weights | `depth-registration/fragment/table_A1.csv`, `depth-surface/signs.csv` and `cells.csv` |
| Tables 5, 6, 7A and 8 | [Surface tables](../surface-geometry/README.md) 2, 3, 4 and 5, in order | `surface-geometry/estimates.csv` |
| Table 7B and S4–S6 | [Normalisation](normalisation/README.md) | `depth-surface/normalisation/estimates.csv`, `contrasts.csv` and `depth-surface/table7b.md`. The padding groups are in [descriptive.csv](normalisation/statistics/descriptive.csv). |
| Table 9 and Fig. 7 | [Grouping and paired changes](additional/README.md) | `depth-surface/table9.csv`, `depth-surface/normalisation/contrasts.csv` |
| Section 4.6 and S7 | Coverage by class and by pair | `depth-surface/coverage.csv` |

The [earlier input check](../surface-geometry/data/central.csv) used one pair per block. The new comparison uses all 3,861 points. The integer counts in [normalisation/counts](normalisation/counts) reproduce the paired AUCs and intervals. Small blocks can reveal the order of individual pairs. The counts omit coordinates, individual scores and raw tiles.

### From the inputs to the scores

The [worked example](method/README.md) starts with two small tiles. It checks where padding enters the calculation and how a measured zero differs from a gap. The routine also works with the original mesh renderer. The [optional CPU replay](method/SOURCE.md) requires the local data tree and weights described in the [source pipeline](../surface-geometry/pipeline/README.md). I used Apple MPS for the original score calculation. A new model run can differ slightly across devices.

For the additional analysis, I wrote a local plan after seeing the original results and before computing the new scores. It specified the main contrast, all four settings, the samples, the seed and the tolerance of 0.0005 for each original AUC and their difference. The [analysis record](analysis.md) distinguishes these checks from the earlier decision rule.

## Figures

Use separate output folders. For Figures 1 to 4 I used Matplotlib 3.11.2 with NumPy 2.4.6. The command below uses the checked reference tables. Add `--tables results/depth-registration` to use your own run.

```sh
python3 -I -B figures/depth_surface.py figures-out/depth
```

For Figures 5 and 6 I used Pillow 13.0.0 with Arial and Arial Bold. Supply paths to your fonts. The original script names these two files `figure1.png` and `figure2.png` in the output folder. Without `--fonts` it writes SVG files.

```sh
python3 -I -B figures/surface_geometry.py figures-out/surface --fonts Arial.ttf "Arial Bold.ttf"
```

The [Figure 7 script](additional/README.md) checks each entry of Table S5 against the paired estimates and intervals. It uses Matplotlib to draw the three comparisons for each scroll and writes a PNG and an SVG to a new directory.

~~~sh
python3 -I -B depth-surface/additional/draw.py --out figures-out/paired
~~~

An earlier draft illustrated missing scores on PHerc. 841. The [recorded projection](../surface-geometry/pipeline/summary/coverage.json) belongs to that example. The current Figure 7 uses only the paired estimates.

## Credit and data

I used [Vesuvius Challenge CT scans and surface meshes](https://scrollprize.org/data#how-to-cite), the [optical profilometry release](https://huggingface.co/datasets/scrollprize/profilometer) and [Youssef Nader's annotations for PHerc. 1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces). I aligned the scans, sampled and resampled profiles, added intensity, ran the detector and aggregated comparisons by block. The [source credits](../surface-geometry/pipeline/NOTICE.md) identify the scan authors, model releases and changes to the projection. The optical release cites Angelotti and colleagues, [Ink detection from surface topography of the Herculaneum papyri](https://doi.org/10.1038/s41598-026-58467-1).

The new scripts and documentation use the [MIT licence](../LICENSE). The new derived CSV, JSON and NPZ files follow the [data notice](../LICENSE-DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [optical notice](../depth-registration/source/Profilometry_license.txt) and the [pipeline licence](../surface-geometry/pipeline/LICENSE) apply to their respective files.
