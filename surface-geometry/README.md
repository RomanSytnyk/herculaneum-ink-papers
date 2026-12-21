# Replication files for Surface geometry and ink detection in small CT volumes of two Herculaneum scrolls

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128) · Author copy, 18 December 2026

For Section 4 of the combined paper, see the [calculation guide](../depth-surface/README.md). Tables 2 to 5 below correspond to Tables 5, 6, 7A and 8. The [four normalisation settings](../depth-surface/normalisation/README.md) extend the comparison in Table 7B. The appendix numbers in this folder refer to the earlier surface manuscript.

This folder contains the counts and scripts I used to check the statistical results. Keep it together. The calculation runs offline on a CPU. I tested it with Python 3.11.18 and NumPy 2.4.6. NumPy is the only dependency outside the standard library. The tested version is listed in `requirements.txt`.

## Run the checks

From the directory containing this file, in an environment with NumPy installed, run

~~~sh
python -I -B run.py
~~~

To keep the recalculated tables, supply a new directory name.

~~~sh
python -I -B run.py --out my-results
~~~

Each command verifies file hashes and compares ten recalculated CSV files with `expected/`. The first uses a temporary folder. A successful run exits with status 0 and prints `PASS  Statistical replay complete.` Keep Python assertions enabled. Use the tested NumPy version to reproduce the random draws. Counts must agree exactly. I round the CSV output to ten decimal places. The comparison allows an absolute difference up to 2 × 10⁻⁹ for non-integer values.

## Which results can I check?

| Article | Output | Starting point |
|---|---|---|
| Tables 2 and 3 | `estimates.csv` | Full cohort block counts for each model and tile condition |
| Tables 4 and 5 | `estimates.csv` | Matched local counts and a separate subset with recorded volume scores |
| Table A1 | `S1_arithmetic.csv` | The reported counts of changed voxels, union and net change. The script checks the arithmetic only. |
| Table A2 | `estimates.csv` | Block membership by scale and segment |
| Appendix A.3 | `estimates.csv` | Counts by class and comparisons on written points |
| Table A4 | Console decisions and `estimates.csv` | Ratios above chance and the original thresholds |
| Tables A5–A7 | `estimates.csv` | Ridge counts, vote counts, histogram of shared mask sizes and block pairs |
| Table A8 | `S8.csv` and `conditional_intervals.csv` | Original block matrices, a flag for the 18 blocks and separate matrices after removing the 62 centres |
| Table A9 | `segments.csv` and `deleted_pairs.csv` | Counts by segment and block |
| Table A10 | `omissions.csv`, `by_overlap.csv` and `support.csv` | Block adjacency, class counts and the same archived rankings |
| Table A11 | `S11.csv` | Differences between the two profiles at one sampled centre per block, before inference |

In `estimates.csv`, the `table` column gives the table number in the paper, with S1–S11 standing for Tables A1–A11 of its appendix. Read `scroll` as text to preserve the leading zero in 0841. Each AUC estimate uses the original counts. For bootstrap intervals I report the 2.5th and 97.5th percentiles using linear interpolation. Blank limits mean I give only a point estimate. Limits for `random_n` describe the size of the sample left by random removal.

## Short names in the data files

The data files keep the short codes I used during the analysis, while the paper describes each method in words. PTAN is the tangent comparison, PVOL is volume scoring and Vb is seeded tracing. F and M are the full and masked tiles. U0 and U0nat are the released stos weights on the fine and native grids, UF is the fine-grid variant trained on PHerc. 139 scribbles, S9 uses reader-v3 pseudo-labels and S9b uses native-resolution masks. File names that start with S, such as `S8.csv`, follow the same numbering as the appendix tables.

## Counts and resampling

In `data/0841_full.npz` and `data/1447_full.npz`, p and q count ink and background points by block. For each scoring method, entry C[i, j] gives two for each strict win by an ink point in block i over a background point in block j, one for each tie and zero for each loss. For a vector w of block multiplicities,

~~~text
AUC = (wᵀ C w) / (2 × (wᵀ p) × (wᵀ q)).
~~~

This keeps pairs across different blocks in the calculation. The original estimate uses a vector of ones. For each replicate I resample the occupied blocks with replacement and use the same w for the methods compared in that draw. The retention ratios use AUC minus 0.5 in both numerator and denominator.

In `0841.npz` and `1447.npz` the class counts have suffixes `pos` and `neg`. Prefix `all_` covers the local sample and `written_` the points with a recorded volume score. The latter subset has its own block order. The two `_groups.npz` files assign local blocks to larger groups. The PHerc. 1447 file also identifies the two segments, coded 0 for w058 and 1 for w060. The calculated all-point AUC for volume scoring must agree with the identity in Appendix A.3. This check depends on all written maxima being positive in these data.

The `_counts.json` files hold the number of successful seed searches, ridge matches by block, a histogram of mask sizes and numbers of agreements, disagreements and abstentions per crop. I resample whole crops for the vote. Each abstention contributes half an agreement. The stored PCG64 state starts at the draw for the reported vote after two earlier rules consumed draws from seed 20261241.

In `blocks.json` the rows and columns describe the relative positions of PHerc. 1447 blocks. I shifted each segment grid by multiples of four blocks to preserve adjacency and the larger groupings. The field `shared` marks blocks with any centres in the other study's windows. The separate `without_centres.npz` omits only the centres, keeping other points in the same blocks. These data allow the rankings to be recalculated after exclusion. They do not reconstruct the mapping of centres to windows.

The rows in `central.csv` contain one paired input summary per block. I removed the point and block identifiers. `n_common` is the number of common spatial locations. `raw_max` is the maximum absolute difference in the two raw central profiles. `forced` indicates that more than half of the tile is padding. The prefixes `original`, `valid` and `joint` denote separate statistics including padding, separate statistics within the mask and shared statistics within the mask. Suffixes `avg` and `max` denote the mean and maximum absolute difference over 17 depths. The two fallback flags identify the use of an alternative scale in each view. Table A11 summarises these measurements. The tiles and profiles themselves are absent.

| Calculation | Seed and draws |
|---|---|
| Table 2, detectors on PHerc. 841 and PHerc. 1447 | 20261213 and 20261231, 2,000 each |
| Reader and Table 3 | 20261218 and 20261230, 2,000 each |
| Sheet and tangent | 20261244, 2,000 |
| Volume comparison | 20261243, 2,000. Restart after selecting written points. |
| Seeded tracing and R_geom | 20261227 and 20261232, 2,000 each. Also 20261226 for the earlier PHerc. 841 check. |
| Ridge matches | 20261225, 2,000 |
| Vote | Saved state described above, 2,000 |
| Equal weighting of mixed blocks | 41173, 10,000 |
| Random exclusions by segment | 181226, 10,000 |
| Matched exclusions | Exhaustive for the exact rule. Seed 18122026 restarted for each relaxed rule, 100,000 without replacement. |

`omissions.py` enumerates sets separately for w058 and w060 and checks each enumeration by a second search. Overlapping sets are dependent. The random and matched exclusions are exploratory diagnostics.

## Scope and credit

This is a statistical reproduction from derived data. To repeat acquisition, registration, label selection, training, rendering, inference, Figure 3 or the mask generation in Appendix A.1, a researcher would need additional data and software. Table 1 and Table A3 document provenance. The paper describes the remaining exploratory analyses outside this package. The archived training inventory is incomplete. No new model predictions are made here.

I used CT scans and meshes released by Giorgio Angelotti and colleagues through the [Vesuvius Challenge](https://scrollprize.org/data), along with [Youssef Nader's PHerc1447 labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces). I resampled the surfaces, compared scores by class and aggregated the resulting measurements. See the [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/) and references 7, 13 and 15–24 for sources and release terms. The main article describes the training history of upstream models.
