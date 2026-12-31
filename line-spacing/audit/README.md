# Additional material for the revised manuscript

## Correction to the description of K, M and R

The author has clarified that the line positions in [K.csv](K.csv), [M.csv](M.csv) and [R.csv](R.csv) were marked by hand. The [earlier description](https://github.com/RomanSytnyk/herculaneum-ink-papers/blob/4565ce6c0f241cff7558b91b794ae04a73b2f4fd/line-spacing/audit/README.md) attributed these three sets to a second vision model and said that no human annotations were available. That attribution was incorrect according to the author. This correction changes the documentation only. The original protocol, images, coordinates, code and numerical results are unchanged.

The preliminary marks in [data/counts.csv](../data/counts.csv) were made by a vision model. The manual check followed the initial analysis. All readings of a given area use the same underlying image. Agreement between readings cannot establish absolute accuracy.

## Reading the results

In [results.csv](results.csv), `original_mm` refers to the preliminary model marks. The columns `K`, `M` and `R` contain fitted spacings from the manual readings. The median of at least two valid readings is stored in `second_panel_mm`. The current Table 2 uses this value as the reference. The earlier draft called the manual comparison Table 2B.

For each test, keep the rows with `turned = 0` and both `program_mm` and `second_panel_mm` present. The relative difference is `100 * abs(program_mm / second_panel_mm - 1)`. The first test gives 22 pairs. The second gives 16 pairs, with a median difference of 1.03% and a maximum of 3.67%. For the single-profile comparison on the selected areas in Table 3, use the same 16 rows and substitute `single_profile_mm` for `program_mm`. This gives a median of 0.62% and a maximum of 3.66%.

For all 23 manual estimates, including the seven areas excluded by rule 2, see [the paired comparison](../experiments/README.md). Figure 4 in the current manuscript shows the opened fragments. The old figure4.py script concerns preliminary readings only.

The original code uses “sheet” for an image area. The historical label “without visible rows” means fewer than two acceptable grid fits. Five of the nine such records have marks. Transposed controls were made by exchanging axes.

## Images and measurement

The files in stimuli are the exact images used in the additional reading. The key maps each presentation number to test, area, pixel dimensions, vertical pixels per millimetre and digest. The three CSV files K, M and R contain ordinates in pixels from the top of each image. Empty values mean no marks. No fit was used to edit marks. The five repeats from test 1 were shown and excluded from the comparison. Image 28 in test 1 is unrelated to image 28 in test 2.

The task was to mark the vertical pixel coordinate of the middle of every visible horizontal row of writing, measured from the top, with zero at the top. Images could contain no visible rows. Doubtful rows were to be omitted and missing rows were not to be inferred. Marks could be light or dark. The original instructions specified visual marking without computational help. Image numbers are local to each set. See [key.csv](key.csv) for the corresponding test and area numbers.

Test 1 uses the JPEG files embedded in the author's original counting form. For test 2, the public maps were processed by extract.load, transposed where specified and cropped using data/areas.csv. Intensities at the first and 99.5th percentiles over the covered area were mapped to white and black. Uncovered pixels were white. The images were resized with bicubic interpolation, using the original nominal display scales. The realised vertical scale after rounding the height was used to convert marks. Identity with the display originally used by the model is not assumed. The order was shuffled with Python random seeds 26122026, 26122027 and 26122028. The script make_packets.py documents the preparation and can rebuild all three packets from the included JPEGs and downloaded maps.

Program differences are absolute relative differences from the median of at least two valid readings. Panel differences use the median of the original readings as denominator. The single-profile comparison uses the unweighted mean of the same filtered unit-length profiles, with Hann weighting, no slope search and the usual peak interpolation. The earlier summary in recheck.py covers the 13 pairs with preliminary marks. Missing results are empty, never zero. In results.csv the word “error” is a column name for a difference from another estimate.

## Reproduction

Run these commands from the parent line-spacing directory using Python 3.11, NumPy 2.4.6 and SciPy 1.17.1. The last two optional commands use Matplotlib and Pillow, respectively. The figure4.py script draws the preliminary comparison from the earlier manuscript.

```sh
python3 -I -B reproduce.py
python3 -I -B test_spacing.py
python3 -I -B audit/check_tables.py
python3 -I -B audit/recheck.py new_results.csv
python3 -I -B audit/sensitivity.py
python3 -I -B audit/shifts.py
python3 -I -B audit/figure4.py new_figure4.png
python3 -I -B audit/make_packets.py . MAPS NEW_PACKETS
```

The check in check_tables.py also runs without an argument, in which case it checks the stimuli and the saved results. The historical --paper argument in reproduce.py looks for phrases in the first draft. The optional Markdown argument to check_tables.py applies to the earlier draft with Tables 2A, 2B and 3. The first test uses recorded program results. Archived fragment results cannot be regenerated by reproduce.py. The main README describes how to download the 162 maps for optional reconstruction. No map download is needed for the numerical comparisons.

The files sensitivity.txt and shift_results.txt contain the saved additional checks. The latter is a space-delimited table of test 2 area ID, decision with 200 shifts, decision with 10,000 shifts, number of shifted maxima at least as large as observed, observed maximum, 99th percentile with 200 shifts and 99th percentile with 10,000 shifts. Only the 18 cases passing both deterministic conditions are listed. The sequence of shifts starts at each area's archived seed. The 20 shorter repeats in sensitivity.py use seeds 1001 to 1020.

## Attribution

Image preparation and analysis by Roman Sytnyk. The author thanks the readers who marked the lines by hand. Source maps from G. Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), including the work of the surface and ink map contributors. The files are cropped, rescaled and contrast-adjusted derivatives. The images and measurements are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See also LICENSE-DATA.md. Source map paths and digests are recorded in data/maps.csv. The mapping for test 1 is based on the original counting form and data/test1_program.csv.
