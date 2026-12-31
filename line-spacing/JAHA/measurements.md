# Numerical details of the comparisons

## Comparison of two scans and measurements on larger areas (Table 1)

For the 28 segments of PHerc. 139 for which both scans gave a measurement, Spearman’s rank correlation coefficient was 0.90. For the six segments of PHerc. 1667 the spacing on the finer scan was smaller in every case. See expected/summary.csv and expected/two_scans.csv.

Agreement was assessed only where both scans gave a measurement. For PHerc. 139 the median absolute difference relative to the 2.399 µm scan was 1.0% and the maximum was 4.0%. The corresponding values for PHerc. 1667 were 2.7% and 4.4%. For PHerc. 139 the surface to plane distance ratios were 0.990–0.996. On the 15 segments with both kinds of measurement, the median difference between the estimate from a larger area and the average for the common strip was 1.4% and the maximum was 6.0%. The areas had different dimensions and positions.

In PHerc. 1667 the accepted areas for the roll estimate came from w013 (two areas), w018 and w023 (seven each). Their segment medians were 6.7, 6.8 and 6.7 mm, respectively, before taking the median across segments. See expected/two_scans.csv, data/mesh_ratio.csv, expected/sheets.csv and placement/windows.csv.

## Preliminary tests (Appendix)

The conditions of the two tests were recorded locally. In the first test 11 of 17 comparisons agreed within 3%. The minimum requirements were 20 comparisons and 80% agreement. In the second test the minimum number of comparisons was reduced to 12 and the tolerance increased to 5%. All 13 comparisons agreed even within 3%. However, only six of nine areas with insufficient marks were rejected, below the required 80%. See expected/blind_tests.csv and expected/summary.csv. Table 2 uses the author’s manual measurements in K, M and R.

## Manual measurements (Table 2 and the following comparison)

In the first experiment the largest difference was in area 28 of PHerc. 172. The three manual fits gave 5.03–5.05 mm and the program gave 7.57 mm. In the second experiment the accepted set comprised 10 areas of PHerc. 139, four of PHerc. 172 and two of PHerc. 1667. Six of the seven areas with a manual estimate that failed selection were from PHerc. 172. The single profile was closer to the manual estimate in nine of the 16 accepted areas, and the cross spectrum in seven. This set is distinct from the 16 windows used to calculate the median for PHerc. 1667. See audit/results.csv and reassessment/estimators.csv.

For the second experiment the relative difference was calculated with respect to the manual estimate. The comparison before selection includes all areas with a manual estimate. Rule 2 was then applied separately to each method.

| Selection | Method | Areas compared | Median difference | Largest difference |
|---|---|---:|---:|---:|
| Before selection | Single profile | 23 | 1.24% | 27.57% |
| Before selection | Cross spectrum | 23 | 1.40% | 21.41% |
| Rule 2 | Single profile | 16 | 0.62% | 3.66% |
| Rule 2 | Cross spectrum | 16 | 1.03% | 3.67% |

Both methods selected the same 16 areas and rejected all seven transposed controls. The rows unfiltered and own in [comparison.csv](reassessment/comparison.csv) give the figures before rounding. The last row of the table above corresponds to the second experiment in Table 2.

## Opened fragments (Table 3 and Fig. 2)

Only one of four windows of PHerc. Paris 2 Fr. 143 and one of five of PHerc. 500 P2 met the selection criteria. Relative differences between the individual CT estimates and the periods measured directly on the photographs were 0.59% and 1.09% before rounding. With a second detector PHerc. 500 P2 gave 6.34 mm, again in one window only. For the outlines of the letters traced on these photographs the differences from the marked baselines were 0.41% and 3.90%, respectively. None of the five fragments met the requirement of confirmation in a second window. See data/fragments_program.csv and experiments/expected.

With Gaussian standard deviations of 1 and 2 mm the differences between the individual CT estimates and the infrared periods remained below 1.3%. The left and right halves of the photographs gave 3.90 and 3.79 mm for PHerc. Paris 2 Fr. 143 and 6.35 and 6.60 mm for PHerc. 500 P2. The periods for the full CT maps were 3.86 and 6.36 mm, respectively. For PHerc. 500 P2 the maximum was at the limiting angle of −15°. Transposition of the CT map and photograph of this fragment also gave similar periods (3.74 and 3.69 mm). See experiments/expected/infrared_halves.csv and experiments/expected/whole_field.csv.

## Opened rolls (Fig. 3)

Among 233 prose bookrolls in the Ancient Books Website table the 10th and 90th percentiles were 4.66 and 6.79 mm. Approximately 17% had values smaller than the median for PHerc. 139 and 89% smaller than that for PHerc. 1667. In 195 cases the earliest proposed date is AD 101 or later. For the other 38, some dated over long periods, the median spacing was 5.48 mm. See opened_rolls.py and the source citation in the main README.

## Masked marks (Table 4 and Figs. 4–5)

The 23 eligible images in the second experiment comprised 11 from PHerc. 139, ten from PHerc. 172 and two from PHerc. 1667. The estimate from other segments matched 127 of 127 counts for PHerc. 139, 87 of 138 for PHerc. 172 and 24 of 24 for PHerc. 1667. Using neighboring intervals and using other segments gave the same total, but the predictions differed in 61 trials. Both matched in 212 trials, each alone in 26 and neither in 25. Differences of at least two marks occurred twice for adjacent intervals, nine times each for other segments and fixed spacing, and 15 times for the remaining image.

With each image given the same weight, the mean fractions of matches were 83.9% for the remaining image, 81.7% for adjacent intervals, 69.6% for fixed spacing and 88.7% for other segments. Without area 1, the other segments gave 238 matches out of 259 and adjacent intervals gave 219. Without area 23 alone the corresponding counts were 224 and 233 out of 268. See additional/rates.csv, reassessment/influence.csv and placement/paired_matches.csv. The subset with a grid fit is included in the original trials.

When the same 289 mask positions were processed using the remaining image, the cross spectrum gave 226 matches and the single profile 225. In 220 trials both estimates agreed with the marked count. See [paired_matches.csv](placement/paired_matches.csv).

## Column 6 of PHerc. 1667 (Fig. 6 and Table 6)

The horizontal separation of the two centers was 29.84 mm. At the roll spacing, a vertical separation of 31.46 mm for horizontal lines gave 4.69 intervals. With the common inclination of lines 6–8, the separation was 29.64 mm and the quotient 4.42. The inclination of line 6 alone gave four missing lines, and that of line 7 or 8 gave three. In the six pairs of windows, the difference between the upper and lower spacings ranged from 0.11 to 0.84 mm. Refer to reassessment/inclination.csv, placement/pairs.csv and controls/README.md. Results in the tables are rounded only for display.

At a threshold of 128, the centers in Fig. 6A were U (38.72, 10.71) and L (8.88, 42.17) in millimeters from the upper left corner. The vertical distance was measured at x = 10 mm. With the inclination held constant, the projected positions were shifted independently by −1, −0.5, 0, 0.5 or 1 mm. Positive values indicate a downward displacement. Moving L down by 0.5 mm with U fixed increased the distance to 30.14 mm. The estimate based on lines 6–8 increased from three to four. The median for the roll still gave three.

Of the 25 combinations, 15 gave three missing lines and ten gave four with the spacing from lines 6–8. With the median for the roll the corresponding counts were 19 and six. The combinations describe the effect of assumed displacements. Their frequencies give no measure of the probability of either reading. See [centroids.csv](reassessment/centroids.csv) and [boundary_offsets.csv](reassessment/boundary_offsets.csv). The results for thresholds of 96 and 192 are listed separately in the same files.

At the original positions a division of 29.64 mm into four equal intervals would require 7.41 mm per interval. Five equal intervals would require 5.93 mm. The 16 accepted windows on the other segments gave values from 6.25 to 7.09 mm. These windows provide a comparison only. The original spacing in the damaged part of column 6 is unknown. See [windows.csv](placement/windows.csv) and [counts.csv](placement/counts.csv).

## Columns 16–18 of PHerc. 1667 (Table 5)

Each boundary was displaced by −0.5, 0 or 0.5 mm, giving nine combinations per column. For the image calculation see [examples.csv](columns/examples.csv). With column 16 on w023 the reference segments were w013 and w018. With columns 17 and 18 on w018 they were w013 and w023. Both the upper and lower medians gave three masked lines at all nine positions in each column. See [columns.csv](controls/columns.csv) and [the calculation for the control columns](controls/README.md). These examples are separate from the 289 trials in Table 4.
