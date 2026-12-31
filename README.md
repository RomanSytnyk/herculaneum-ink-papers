# Herculaneum ink measurements

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128)

I use this repository to check measurements of ink in X-ray CT scans of Herculaneum papyri. The files include the measurements, counts and code needed to recalculate the tables on a CPU.

| Study | Where to start |
|---|---|
| Depth registration and surface sampling in ink measurements from X-ray CT of Herculaneum papyri | [Supplementary methods and results](depth-surface/Supplement.md) · [Calculation guide](depth-surface/README.md) |
| Spatial context and missing CT profiles in ink detection on Herculaneum papyri | [Spatial context](spatial-context/README.md) |
| CT Profiles: tracking missing samples and planning block retrieval for ink detection in incomplete CT scans of Herculaneum papyri | [CT Profiles study](ct-profiles/README.md) · [Software](https://github.com/RomanSytnyk/ct-profiles) |
| Measuring Line Spacing in Herculaneum Papyri Using X-ray Computed Tomography | [Line spacing study](line-spacing/README.md) · [Manual marks](line-spacing/audit/README.md) · [23 areas and opened fragments](line-spacing/experiments/README.md) · [Hidden lines and Figure 6](line-spacing/gaps/README.md) |

## Check the depth and surface study

I combined the depth and surface experiments in one manuscript. The [depth measurements](depth-registration/README.md) and [surface comparisons](surface-geometry/README.md) keep their original paths and table numbers. The [guide](depth-surface/README.md) maps them to the new numbering. The comparison of four ways to normalise the reader inputs is in [Table 7B](depth-surface/normalisation/README.md).

Run the following command from the repository root with Python 3.11 or later and NumPy. I used Python 3.11.18 and NumPy 2.4.6. The check runs offline without scans or model weights.

```sh
python3 -I -B verify.py --integrity --study depth-surface
```

This checks the file inventory, recalculates 43 CSV files and checks Tables S1 to S7. The calculation now includes the [five other windows](depth-registration/roll/other_windows/README.md) from Section 3.2 and [Table 9](depth-surface/additional/README.md). Add `--out results` to keep the files in a new directory. If you have the accompanying manuscript, add `--paper path/to/Depth_Surface.md` to compare its printed tables.

## Check the complete repository

```sh
python3 -I -B verify.py --integrity
```

This produces 67 CSV files, including the 43 above. The [line spacing study](line-spacing/README.md) has its own check. Each study also has its own instructions. For earlier manuscripts, `--papers DIR` looks for `Depth/Depth_Focused.md`, `Ink_CT/Ink_CT.md`, `Spatial/Spatial.md`, `CT_Profiles/CT_Profiles.md` and `Merged/Depth_Surface.md` under DIR. A missing paper skips only its text comparison. The older combined draft predates panel B. Use `--paper` for the current study.

## Figures and source data

The [figure instructions](depth-surface/README.md#figures) cover Figures 1 to 7 of the combined paper. The first six use the numerical tables and a diagram of the sampling geometry. Figure 7 uses the paired changes in Table S5. All seven figures can be drawn without the scans or model weights. The [source pipeline](surface-geometry/pipeline/README.md) describes the external data, training and inference. The three fine-tuned stos checkpoints are on [Zenodo](https://doi.org/10.5281/zenodo.25393124).

The scripts for the earlier papers also work from the root. The spatial context script accepts regular and bold Arial fonts after the output directory. On macOS it can find them in the system folder.

```sh
python3 -I -B figures/spatial_context.py figures-out/spatial
python3 -I -B figures/surface_geometry.py figures-out/surface --fonts Arial.ttf "Arial Bold.ttf"
```

## Citation and terms

Cite the study and the version of the repository you used. The [citation file](CITATION.cff) describes the software.

I share the derived measurements and results in CSV, JSON and NPZ files under [CC BY-NC 4.0](LICENSE-DATA.md). See the [optical data notice](depth-registration/source/Profilometry_license.txt) and [pipeline credits](surface-geometry/pipeline/NOTICE.md) for the original sources and their terms. I have left the raw CT scans and trained weights out of the repository.

My original code and documentation use the [MIT licence](LICENSE) unless a separate licence applies. The original scripts and tests in `surface-geometry/pipeline/` use [Apache 2.0](surface-geometry/pipeline/LICENSE).

I keep the earlier pilot work in `herculaneum-ink-studies`.
