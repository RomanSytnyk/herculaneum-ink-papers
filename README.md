# Herculaneum ink detection: replication files for three papers

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128)

This repository holds the counts, derived measurements and scripts behind four papers on ink detection in X-ray CT scans of Herculaneum papyri. Each folder recalculates the numerical results of one paper from aggregate data. It contains no CT volumes, labels or model weights.

| Folder | Paper |
|---|---|
| `surface-geometry/` | Surface geometry and ink detection in small CT volumes of two Herculaneum scrolls |
| `depth-registration/` | How depth registration changes contrast in X-ray CT of Herculaneum papyri |
| `spatial-context/` | Spatial context and missing CT profiles in ink detection on Herculaneum papyri |
| `ct-profiles/` | CT Profiles: tracking missing samples and planning block retrieval for ink detection in incomplete CT scans of Herculaneum papyri |

The README in each folder explains its input files and output tables and how they relate to the tables and figures of the paper. `surface-geometry/pipeline/` also holds the full code of that study: point selection, geometry, inference, fine-tuning of the three stos variants, evaluation and figures. Its documents say which external data and model files each step needs. The CT Profiles software has its own repository, [RomanSytnyk/ct-profiles](https://github.com/RomanSytnyk/ct-profiles), and `ct-profiles/` here keeps pinned copies of the data behind that paper. The fine-tuned checkpoints are on Zenodo (https://doi.org/10.5281/zenodo.25393124), and `surface-geometry/pipeline/docs/training.md` gives their SHA-256 digests.

## Running the checks

The checks run offline on a CPU. They need Python 3.11 or later, and the surface-geometry and depth-registration checks also need NumPy. I tested them with Python 3.11.18 and NumPy 2.4.6. From the repository root run

```sh
python3 -I -B verify.py --integrity
```

The command checks every file against `SHA256SUMS`, runs the four `run.py` scripts and compares 54 recalculated tables with the stored results. A successful run ends with `PASS. Four numerical checks and 54 output tables.` Add `--out DIR` to keep the tables. If you have the Markdown versions of the papers, `--papers DIR` also compares the printed tables, with the files at `DIR/Ink_CT/Ink_CT.md`, `DIR/Depth/Depth_Focused.md`, `DIR/Spatial/Spatial.md` and `DIR/CT_Profiles/CT_Profiles.md`. Each `run.py` also runs on its own from its folder.

## Figures

The scripts in `figures/` redraw Figures 1 and 2 of the surface-geometry, spatial-context and CT Profiles papers from the tables in this repository. They need Pillow and the Arial TrueType fonts, and I tested them with Pillow 12.2.0.

```sh
python3 -I -B figures/spatial_context.py figures-out
python3 -I -B figures/surface_geometry.py figures-out --fonts Arial.ttf "Arial Bold.ttf"
```

On macOS the first script finds Arial in the system folder. Elsewhere, give the regular and bold font files after the output folder. The other figures in the papers use CT projections or archived site-level data that are not in this repository.

## Data and licences

The code is under the MIT licence (`LICENSE`), except `surface-geometry/pipeline/`, which keeps its own Apache-2.0 licence. The tables are derived from Vesuvius Challenge CT scans, surface meshes and annotations released under CC BY-NC 4.0, and I share them under the same terms (`LICENSE-DATA.md`). The optical profilometry data used in `depth-registration/` keep their own notice in `depth-registration/source/Profilometry_license.txt`. The papers give the sources and terms of the model weights.

Earlier pilot studies on the same data are in the separate `herculaneum-ink-studies` repository.
