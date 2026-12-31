# Original three comparisons for Table 4 and Figure 4

See ../additional/rates.csv for the fourth comparison added in revision. The original filenames table5.csv, figure6.png and figure6.py are retained for the calculation and its checksums.

In order to determine the number of missing lines, one to three consecutive lines were masked on CT ink maps. The calculation was based on the line spacing measured on the remaining parts of the image above and below each gap. For comparison, the spacing between adjacent marked lines and a fixed value of 5.60 mm were used. The latter is the median for 233 opened Greek prose rolls.

![Two pairs of CT ink maps. A gap of 20.18 mm hides three marked lines on PHerc. 139. A gap of 19.96 mm hides two on PHerc. 1667.](figure6.png)

**Figure 4.** The blue ticks mark the two bordering lines. The red ticks indicate the lines masked in the right-hand image of each pair. The scale bars are 10 mm. The original images were processed without ticks and labels. Two gaps of similar height were selected for illustration after the calculations.

## Table 4

The last three columns count exact answers in the second test. [Download the table](expected/table5.csv).

| Lines hidden | Areas | Gaps | Image | Adjacent intervals | Fixed spacing |
|---|---:|---:|---:|---:|---:|
| 1 | 23 | 119 | 103 | 110 | 102 |
| 2 | 22 | 96 | 74 | 74 | 56 |
| 3 | 21 | 74 | 49 | 54 | 22 |
| All | 23 | 289 | 226 | 238 | 180 |

The program returned 287 counts. It counted too few lines in 50 gaps and too many in 11. Both gaps without an estimate remain in the denominator. One area of PHerc. 172 (area 1) accounted for 30 undercounts. The median spacing from adjacent marks there was 3.15 mm, below the 3.5 mm search limit. The median image estimate was 6.44 mm.

The gaps overlap. Giving each area equal weight changes the order of the first two methods. The mean fractions correct were 83.9% for the image, 81.7% for adjacent intervals and 69.6% for fixed spacing. The experiment measures recovery of agreed marks. The borders were supplied by hand, and all three readings could miss a line.

## Repeat the calculation

From the line-spacing directory, use Python 3.12 and the packages in [requirements.txt](requirements.txt).

    python3 -m pip install -r gaps/requirements.txt
    python3 -B gaps/replicate.py

After installation the calculation runs offline. It verifies the files, repeats the black and white fill check for each placement, and compares all six CSV files with the saved tables. Numerical tolerance is 1e-7 absolute or relative. Add `--out results/gaps` to keep the new tables in a fresh directory.

The [local plan](plan.md) was written after the original measurements and before the gap counts were calculated. There was no public preregistration. The [manual readings](../audit/README.md), [key](../audit/key.csv), [display images](../audit/stimuli), [area list](../expected/blind_tests.csv) and [spacing functions](../spacing.py) are already in this repository. Only test and sheet identifiers, orientation and provenance are taken from the earlier result files. Earlier spacing estimates and screening decisions do not enter the count.

All 27 upright areas from the second experiment were used. A line required an unambiguous set of three marks, one each from K, M and R, within 1.5 mm. An unmatched mark broke the sequence. Each gap had to leave two marked lines on either side. Twenty-three areas qualified, including 11 on PHerc. 139, ten on PHerc. 172 and two on PHerc. 1667. [The areas with a manual estimate in the second experiment](../experiments/expected/areas_23.csv) and Table 4 share 21 areas. Areas 1 and 23 lacked a manual grid estimate. Areas 4 and 18 lacked a suitable sequence.

The program removed the pixels strictly between the two bordering centres before resizing or filtering. It calculated the cross spectrum on each usable side separately and averaged the available spectra. It divided the border distance by the estimated spacing, rounded to the nearest interval (halves up), subtracted one and set negative counts to zero. There was no upper cutoff. The adjacent-interval estimate uses the mean of one intact interval on each side.

## Find a result

- [All placements](expected/trials.csv) include the pixel positions, predictions and target counts. Scale is pixels per mm. Blank predictions mean no estimate.
- [Area list](expected/areas.csv) includes areas with no eligible gaps. [By area](expected/by_area.csv) and [by roll](expected/by_roll.csv) give the counts separately.
- [Summary](expected/summary.csv) uses image, neighbours and constant in the order shown in Table 4. Select test 2, tolerance_mm 1.5 and hidden all for the main totals. A tolerance of 1.0 mm gave the same counts in test 2.
- The separate check on the 29 upright areas in test 1 gave 173, 181 and 147 exact counts out of 219 at 1.5 mm. There were 21 gaps without an image estimate. The 1,011 rows in the trial file include both tests and both tolerances. Never pool them.

## Recreate Figure 4

Run `python3 -B gaps/figure6.py` with Tectonic, Arial and Poppler's pdftocairo available. It writes the plot to gaps/figures-out. The calculation of Table 4 does not require these programs.

Select test 2 and a tolerance of 1.5 mm in the placement file. The last row below is the error discussed after the figure.

| Example | Area | Upper and lower pixels | Distance (mm) | Image spacing (mm) | Predicted | Hidden |
|---|---:|---|---:|---:|---:|---:|
| A · PHerc. 139, w059 | 8 | 198–420 | 20.18 | 4.81 | 3 | 3 |
| B · PHerc. 1667, w013 | 10 | 224–412 | 19.96 | 6.73 | 2 | 2 |
| A shifted down one line | 8 | 256–476 | 20.00 | 5.82 | 2 | 3 |

Source maps by G. Angelotti et al., [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite). The author cropped, rescaled and contrast-adjusted the maps and added the masks and annotations. See the [map paths](../data/areas.csv) for sheets 8 and 10 of test2 and the [data notice](../LICENSE-DATA.md). The figure and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [code licence](../LICENSE) covers the scripts.
