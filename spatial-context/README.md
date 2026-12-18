# Replication files for Spatial context and missing CT profiles in ink detection on Herculaneum papyri

Roman Sytnyk

## Recalculate the results

From the Replication directory run the following command. The ten input tables travel with this folder. The script uses the Python standard library. I tested it with CPython 3.11.18 in isolated mode.

~~~sh
python3 -I -B run.py
~~~

The script checks the SHA-256 digest of each input, calculates 18 CSV tables in memory and compares them with the files in [expected](expected). It stops with a nonzero exit code if any result differs. To write the tables and check the printed numbers in the paper, run

~~~sh
python3 -I -B run.py --out results --paper path/to/Spatial.md
~~~

Choose a new or empty output directory. You can omit either option. The default run needs no network, detector, paper or private files. A successful run ends with `PASS. 18 recalculated CSV files match the reference tables.`

## Results to check first

| Question | File | Result |
|---|---|---|
| Did the larger window improve ranking? | [decisions.csv](expected/decisions.csv) | Mean gain 0.169669 over corrected tiles. Four of five regions improved. The loss against complete input was 0.003734. |
| Did the correction improve on neutral masking? | [decisions.csv](expected/decisions.csv) | All five regions improved, but the mean gain was 0.008905. The rule required 0.020. |
| Did the gain persist inside tiles? | [table3.csv](expected/table3.csv) | Mean gain 0.167545 at 8–15 pixels from a tile edge on w058. |
| How often were the two sites in different tiles? | [composition.csv](expected/composition.csv) | On w058, 99.25% of pairs on average lay in different tiles in both layouts. |
| Did the correction favour one arrangement of gaps? | [table4.csv](expected/table4.csv) | The contrast was negative on all five draws on w058. Its sign changed across draws on w060 and PHerc. 841. |

w058 and w060 are windings of PHerc. 1447, and the third field is the ag896 surface of PHerc. 841. The input and output files keep the codes from the analysis: K, W and A for these fields, and K0–K4, W0–W7 and A0–A1 for the regions that the paper calls w058-0 to w058-4, w060-0 to w060-7, 841-0 and 841-1. Field means weight each region equally. Omitting one region gives a sensitivity range. It does not estimate a confidence interval. The 15 regions were selected using labels, and 13 come from a single scroll.

## From counts to the paper

The suffix `2` on a win count means that each win scores two and each tie one. Divide this count by twice the product of the ink and background counts to get AUC. A site may enter many pairs.

- [regions.csv](input/regions.csv) gives counts for the four methods and threshold hits for corrected windows. D denotes sparse loss and P square gaps. P* and E* denote the first square and scattered masks on w060 restricted to sites surviving both. The script reconstructs Table 2, the regional values for Figure 1 and the differences underlying both decisions. See [table2.csv](expected/table2.csv), [regions.csv](expected/regions.csv), [support.csv](expected/support.csv) and [first_draw.csv](expected/first_draw.csv).
- [statistics.csv](input/statistics.csv) uses the D denominators and varies which tiles share intensity statistics. [draws.csv](input/draws.csv) has five further placements per region, each with a common denominator for both masks. The script checks the seed order, calculates Figure 2 and Table 4 and counts changes in sign. See [statistics.csv](expected/statistics.csv) and [repeats.csv](expected/repeats.csv).
- [seams.csv](input/seams.csv) gives sums of absolute differences for ten-site crossings. Each crossing contributes one central difference and eight flanking differences. The script pools counts and sums across lines with boundaries in both layouts or one layout. Within each map it subtracts the mean flank difference from the central mean, then subtracts the result for the large window from the tiled result. Shifted lines provide a control. Native support uses one mask. Intersection support requires the crossing to survive both the sparse and square masks. See [boundaries.csv](expected/boundaries.csv).
- [bands.csv](input/bands.csv) gives rank counts separately for each distance band. [pairs.csv](input/pairs.csv) gives counts within the horizontal tiles, the vertical tiles and their intersections. Counts for exactly one layout equal horizontal plus vertical minus twice the intersection. The remainder share neither. The three contributions use the full regional denominator within the band. Conditional gains use the pairs in that category and are marked NA when there are none. See [bands.csv](expected/bands.csv) and [pairs.csv](expected/pairs.csv).
- [diagnostics.csv](input/diagnostics.csv) gives results for the whole PHerc. 841 field (full_A) and the optical crops. R is the previous mosaic. M_on_R and N_on_R use the shared sites with correction and with neutral masking. For the two crops of PHerc. 500P2, full_on_D uses complete input at sites retained under sparse loss. Main is the corrected map. Rev, mix and shuffle reverse depth, permute spatial blocks and permute depth levels respectively. The spatial permutation changes the denominator. See [diagnostics.csv](expected/diagnostics.csv) and [coverage.csv](expected/coverage.csv).
- [shape.csv](input/shape.csv) gives threshold hits after contrast enhancement. In the first optical crop a single uncut component overlapped both marks. The two rows count the sites of each mark in that component. [registration.csv](input/registration.csv) gives areas and intersections of transferred masks in grid sites. A Dice coefficient below 0.85 or contact with an edge precludes pixel-level agreement under my criteria. [overlap.csv](input/overlap.csv) records centres shared with my surface-sampling study under two rounding conventions. See [shape.csv](expected/shape.csv), [registration.csv](expected/registration.csv) and [overlap.csv](expected/overlap.csv).

## What the replication starts from

I counted wins and threshold hits from the archived score maps. For the 45 extra AUCs in the normalisation check and the 300 AUCs from the repeated masks I retained the original class counts and full-precision AUCs. Each implied a unique integer win count after doubling, with rounding error below 0.00001 of one count. The Dice intersections likewise follow from the two mask areas and full-precision Dice coefficients. I retained aggregate statistics only. Neither individual scores nor labels, registered images, CT data or model weights are in the package.

The result files give the numerical points in Figures 1 and 2. They do not redraw the plots. The program does not repeat acquisition, registration, region selection or inference. Connectivity and the locations of crossings cannot be recovered from aggregate counts. The paper describes these procedures and the source releases.

The step from the saved predictions to the ten input tables needs the author's archives, so it is not part of this repository. That step regenerated the first masks, checked the retained class counts for 75 repeat pairs, remeasured the boundaries, counted tied pairs and tested connectivity on the saved first-crop mask. I verified the rebuilt input files against all ten distributed CSVs.
