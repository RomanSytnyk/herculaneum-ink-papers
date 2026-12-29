# Crossed depth references on PHerc. 139 and PHerc. 343P

I used four windows of PHerc. 139 to test whether agreement between two scans depends on where I set the origin for depth. The fifth window, labelled `343`, comes from PHerc. 343P. I used it during development and excluded it from the roll mean. No ink labels or trained models enter either calculation.

The [other five windows](other_windows/README.md) complete the shuffle and storage checks in Section 3.2. I selected those windings for the availability of label masks and kept them out of the roll mean.

## Recalculate Table 2 and the numbers behind Figures 1 and 2

Run this command in the folder containing `run.py`. From another working directory, give the path to the script. Choose a separate folder for the results.

~~~sh
python3 -I -B run.py results
~~~

This route uses the Python standard library. It reads the saved measurements in `data`, checks their SHA-256 digests and recalculates the results. The script ends with a nonzero exit status if a check fails. It does not need the scans or a network connection. I tested it with Python 3.11.18.

| File written | What I check |
|---|---|
| `registration.csv` | Estimated translations, median correlations and displacement limits on patches held out of the fit. |
| `table2.csv` | Pearson correlations for Fig. 1, Q values and the mean across four windings. In `LF`, for example, the finer scan uses a local origin and the coarser one a fixed origin. |
| `draws.csv` | All 32 permutations per window, with six controls for each draw. |
| `figure2a.csv` | Mean gain in correlation from sharing offsets and the range across draws. |
| `storage.csv` | Reconstruction error and change in Q for each window and each choice of rounding and half-width. |
| `figure2b.csv` | Largest error and largest absolute change in Q over the five windows. The figure plots `100 × max_NRMSE`. |

## How to read the measures

I grouped overlapping triples of sites into cells of 64 by 64 sites. The sums for each cell are in `data/cells.csv`. I assign a triple to the cell containing its central site. The three sites lie along one of the two axes. The central value minus the mean of the other two gives one contrast for each scan. I call the fine and coarse contrasts x and y.

The columns `sx`, `sy`, `sxx`, `syy` and `sxy` give the sums of x, y, x², y² and xy over `n` triples. I divide each sum by `n`, then average the resulting values equally over occupied cells. With these means, denoted by E, I calculate

- r = (E[xy] − E[x]E[y]) / √((E[x²] − E[x]²)(E[y²] − E[y]²)).
- Q = 1 − (E[x²] − 2E[xy] + E[y²]) / E[y²].

I use the same positions and cell weights for every comparison in a window. The four roll windows contain 305,607 triples in total. The mean is over the four window estimates. The triples overlap, and the windows come from the same roll.

For the shuffle control, I permute the coarser profiles across the unique sites. I apply either one shared permutation of the fine offsets to both scans (`coupled`), or an independent permutation of those same offsets to each scan (`independent`). The difference in r is `gap`. Two other controls use the fixed origins (`zero`) or the profile's own local origin (`own`) after shuffling. The two `intact` controls retain spatial correspondence and permute the offsets. I sort unique sites by row and column, then draw the profile order followed by the two offset permutations from NumPy PCG64. The seed is 2602 plus the winding number, or 2602 plus 343 for the fragment. The `matched` column in `draws.csv` is the fraction of accidentally unshuffled sites.

In the storage check, I shorten the finer scan's local profile. I round the offset to a multiple of 5, 10 or 20 µm, taking the even multiple in a tie. I reconstruct the fixed band from seven samples and use the nearest endpoint for any sample outside the retained range. In each cell, `reconstruction_sse` sums squared differences between the recovered and original fine contrasts. The normalised error is the square root of the cell-weighted mean squared difference divided by the root mean square of the original fine contrast. The comparison for Q uses the original fixed target in the coarse scan. I count clipped requests over the seven levels at each unique site.

In `cells.csv`, `sites`, `matched` and `clipped` are counts for the whole window and condition, repeated on each cell row. For the shuffles I divide `matched` by `sites`. For storage I divide `clipped` by `7 × sites`. A draw of −1 denotes a calculation without shuffling. Steps and half-widths are in µm and are zero outside the storage check.

### Decisions and limits

For the primary comparison I required at least three eligible windings. Each needed at least 3,000 triples in eight or more occupied cells, in addition to the alignment checks. Both r and Q had to favour the fixed source with a fixed target, and the local source with a local target. All four passed.

The original shuffle and storage plans covered ten windows. Here I report the five that belong to this paper. For the shuffle check I required a mean gain of at least 0.10 and an absolute mean independent-control correlation of at most 0.05 in every window. The gains were too small in w033 and w047. For storage I required an error of at most 0.10 and an absolute change in Q of at most 0.02. All five met both limits at a half-width of 45 µm and the original 5 µm step. Only two met them at 40 µm. These results apply to the fixed band used here.

## Optional replay from CT blocks

The following commands require local copies of the surface-volume blocks listed in `data/chunks.csv`. The files are not included. I tested this route on one CPU thread with Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1. The default calculation above has no dependency on either library.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -I -B rebuild.py regenerated CT_BLOCKS
python3 -I -B run.py results_from_blocks --inputs regenerated
~~~

Replace `CT_BLOCKS` with the directory holding the data. More than one directory may be supplied. The file names may either follow the hierarchy in the `key` column or replace every slash with a double underscore. For example, the first folder of a hierarchical copy is `PHerc0139` or `PHerc0343P`. Each key is relative to the Vesuvius Challenge open-data bucket at <https://vesuvius-challenge-open-data.s3.amazonaws.com/>. See the CT dataset citation in the article. The manifest lists 1,801 uncompressed blocks totalling 1,451,229,184 bytes. Each carries all layers for one 128 by 128 tile. The code checks the digest of every block and has no download step.

I start with the window choices in `data/windows.json`. The coarse and fine indices there are tile indices. The volumes and steps are given in Table 1. For PHerc. 139 I use level 3 of the fine scan and level 0 of the coarse scan. A pixel with a zero at any native depth fails the original support check in this experiment. I match 96 by 96 patches using a search radius of 30 grid steps. The starting points are 112 steps apart. Alternate patches estimate the translation. For each held-out patch I compare its correlation at the fitted shift with its best correlation at a further displacement of 24 steps along either axis in either direction. The lead is the median of these paired differences. In `data/patches.csv`, group 0 supplied the fit and group 1 the check. Translations are in grid steps, from coarse to fine on the roll and fine to coarse on the development fragment.

I use the 73 saved geometric ties in `data/points343.csv` to map the fragment's archive coordinates to the fine scan. A thin-plate spline with smoothing 0.03 uses row and column divided by 88 and predicts the two displacements. I reverse the depth order of the fragment's coarse volume before sampling. The stored origins in `data/origins.csv` give zero-based positions in native layers. The column `rise` measures the intensity difference across the central 40 µm on the roll. On the fragment it gives the absolute difference between the two outer 15% bands.

The optional script constructs the disk profiles, masks and triples, reruns the shuffles and rounding choices, and writes new copies of `origins.csv`, `patches.csv` and `cells.csv`. It keeps the scans and profiles in memory. It does not search for other windows or redetect the fragment's geometric ties. The final command checks the regenerated results against the supplied summaries. Counts and decisions must agree exactly. I allow absolute differences of 10⁻⁵ for the direct comparison and 10⁻⁶ for alignment, shuffles and storage.

For the final check I compared the reconstructed disk profiles and masks with the archived arrays for each window. They matched exactly. The cell sums reproduced each of the 20 direct combinations, all 160 draws and all 135 storage settings to better than 10⁻⁶. Both calculations use the same scans.
