# Replication files for "How depth registration changes contrast in X-ray CT of Herculaneum papyri"

Roman Sytnyk • 18 December 2026

For Section 3 of the combined paper, see the [calculation guide](../depth-surface/README.md). Tables 2 to 4 keep their numbers. The appendix references below follow the earlier depth manuscript. The [supplement](../depth-surface/Supplement.md) gives the registration, sign and omission checks for the combined paper.

## Start with the numerical checks

Open a terminal in this folder. Use Python 3.11 with NumPy. I tested Python 3.11.18 and NumPy 2.4.6 on a CPU. No data downloads or model weights are needed.

~~~sh
python3 -I -B run.py --out results
~~~

To compare the recalculated rows with Tables 2 to 4, A1, B1 and B2 of the earlier paper, run

~~~sh
python3 -I -B run.py --paper path/to/Depth_Focused.md
~~~

This option checks the printed rows, including rounding and the asterisks for patch decisions. It expects the supplied Markdown layout.

Choose a new results directory when using `--out`. To run the same checks without keeping a copy, omit `--out results`. An error stops the run. The last line of a successful run reads `PASS. Both calibration fits and 20 CSV files agree.`

The program checks the files against `inputs.sha256`, fits the two regressions and invokes the scripts in `roll` and `fragment`. Each script reads observations and computes the quantities in the article. The wrapper compares each output with the matching file in `expected`. It checks row order, headers, counts and labels exactly. Floating-point comparisons use an absolute tolerance of 10⁻⁷ or a relative tolerance of 10⁻¹⁰. The scripts also check specific numerical results against the original analysis. Keep Python assertions enabled. Inputs are never overwritten by the command above.

### What the outputs show

| Location in results | Question |
|---|---|
| roll/registration.csv and table2.csv | Which windows passed alignment? How do r and Q change when each scan uses a fixed or a local depth origin? |
| roll/draws.csv and figure2a.csv | How much does sharing a shuffled offset change the correlation? |
| roll/storage.csv and figure2b.csv | How much of the fixed band can be reconstructed after rounding or clipping the depth range? |
| fragment/figure3.csv and figure4.csv | How does fitting the edge directly change the response to a numerical addition? |
| fragment/common_strips.csv and paired_signs.csv | Which of the same 29 strips change sign on each stack? |
| fragment/table3.csv and conditions.csv | How do the medians change with amplitude, width, position and exposure of the flanks? |
| fragment/table4.csv, cells.csv and decisions.csv | How much of the response comes from moving the baseline? Which decisions passed? |
| fragment/grouped.csv | Do the intervals change if I draw groups of two by two cells? |
| fragment/optical_steps.csv and table_A1.csv | What step is recorded in the optical tables? How well does the transferred map fit the held-out rows? |
| fragment/all_checks.csv and transfer.csv | How do the fit checks and candidate positions change with the optical scale? |

The CT acquisition identifiers in Table 1 are metadata. The commands regenerate numbers, including those behind the plots. They do not typeset the article or trace curves from images. Column definitions for the roll comparison are in [roll/README.md](roll/README.md).

### Fragment inputs

- `fragment/training.npz` contains flank features and signed height errors at the two axes of each unmarked training site. `source/grid.csv` records the sampling positions. `source/calibrate.py` reproduces the coefficients and median cutoffs in `source/ridge.npz` with an absolute tolerance of 10⁻⁹. I use the frozen coefficients to select axes during the source replay.
- `fragment/sites.csv` and `flanks.npz` share row order for 1,303 supported sites. The five curves are the original at d₀, the inside-only addition at d₀, the full addition at d₀, the full addition at d₁ and the original at d₁. Each curve covers −35 to 35 µm in 5 µm steps. Rows with `margin0` at or below zero give the 985 sites in `variants.npz`. Each of its nine settings contains the original at d₀ and the modified profile at both depths.
- `injection_meta.csv` indexes `injection.npz`. `width.npz` contains the paired strips. Strip identifiers and side link observations across the three scans. Strip comparisons measure direct edge estimation. They have a different denominator from the flank experiment.
- `axes.csv`, `maps.json`, `patches.csv`, `matches.csv`, `coarse_landmarks.csv` and `landmark_counts.csv` describe optical matching. `transfer.csv` retains the candidate counts, overlap and displacements for each field. Cases A, B and C use 0.68793625 µm with 14 pixels, 0.34 µm with 14 pixels and 0.34 µm with 28 pixels respectively. The table in Appendix A uses the plane transfer and the physical distance rule. The other checks reuse these same fits.
- `nu` and `nu2` mean ν and ν₂. `coarse`, `mid` and `fine` refer to the depth step. In the same order the steps are 9.362, 4.317 and 2.215 µm. Fractions in `decisions.csv` and `grouped.csv` range from zero to one. Columns for a drop in percentage points already include the factor of 100.

## Optional checks from the original source objects

These checks require local files outside this package. The scripts read them from disk. They make no network requests. I used the versions above with SciPy 1.17.1 and Pillow 13.0.0. I used one CPU thread. Small changes in optimisation or a different numerical library can change a match. If a check fails, inspect the first disagreement before interpreting any later result.

For the roll comparison use the instructions in [roll/README.md](roll/README.md). The 1,801 block entries in `roll/data/chunks.csv` cover the four windows on PHerc. 139 and one development window on PHerc. 343P. This route retains the 73 geometric ties on the development fragment.

For PHerc. 500P2, `source/sources.csv` lists 1,415 CT blocks and eight optical files. Each row gives the source URL, relative path, byte count and SHA-256 digest. Under a local directory called OBJECTS place each unchanged file at the path in the `file` column. For example, the first block is `OBJECTS/coarse/10/10`. Replace OBJECTS below with that directory. Use fresh output folders.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -I -B source/calibrate.py OBJECTS
python3 -I -B source/replay.py OBJECTS fitted
python3 -I -B fragment/run.py from_profiles --profiles fitted
python3 -I -B source/strips.py OBJECTS check_strips
~~~

The first command reconstructs the calibration features from coarse CT at the specified sites. The next one reads the optical tables and masks, rebuilds three CT stacks, repeats the alignment searches and checks the fits. It tests candidate overlap, selection and the 72 µm profiles against the saved measurements. For the flank and calibration experiments alone, add `--scan coarse` to the replay command. The alignment code lives in `source/registration.py` and the depth estimators in `source/measure.py`.

The third command substitutes the newly measured flank profiles. It still uses the archived site order, registration summaries and direct-edge controls. The final command separately reconstructs and checks the direct-edge and paired-strip profiles at the coordinates in `source/strips.npz`. Fixed inputs include the chosen fields, strip positions, search settings and landmarks. A source replay does not repeat the choice of specimens or establish the true optical calibration.

## Sources and scope

The [Vesuvius Challenge CT data and citation guide](https://scrollprize.org/data#how-to-cite) and the [optical profilometry release](https://huggingface.co/datasets/scrollprize/profilometer) supply the original material. See references 4–6 in the article and [the optical release notice](source/Profilometry_license.txt). The included measurements are derived from those data. I aligned the renders, filtered and sampled them, varied the reference depth, added intensity and calculated paired changes. The providers' terms and any separate notices still apply. The original source objects are absent from this package.

The two fields and four windings were selected for this analysis. The addition experiment tests what the measurement procedure does to a known input. The counts do not estimate how often real letters reverse contrast.
