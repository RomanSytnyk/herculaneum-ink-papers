# Window position, line spacing and the number of missing lines

These calculations were made after inspection of the original results. They are exploratory and use no new manual coordinates. Run the following in the directory containing verify_all.py.

    python3 -B window_positions.py

The program reads the saved profiles and image crops. It recalculates both estimates of spacing for 24 windows of PHerc. 1667 and checks all six CSV files in this directory. The default run is offline and writes nothing. To export the tables separately, append --out NEW_DIRECTORY. For the procedure starting with the original JPEG maps, see the parent README.

## PHerc. 1667, the six pairs of windows and Table 6

The field top_mm in windows.csv is the vertical coordinate of the upper edge of a window. Both coordinates are measured from the top left of each ink map. Each window is 45 mm wide and 60 mm high. Coordinates in data/areas.csv are in pixels of the 0.2 mm grid. All 24 windows of the set called rolls are included here for this papyrus, including rejected estimates. A missing spectral peak is indicated by nan. These are separate from the images for the comparison with manual marks.

The comparison preceding Table 6 uses all the pairs for which the cross spectrum satisfied rule 2 at both positions, the map and horizontal coordinate being the same. In pairs.csv, upper and lower refer to windows starting at 0 and 30 mm. They overlap by 30 mm. The six pairs occupy three segments. The four remaining accepted windows have no accepted counterpart. The same 12 windows were also processed using a single average profile and checked with that estimator. The columns for the two methods give the upper and lower spacings, the signed difference (lower minus upper) and the counts obtained by applying each spacing to the same gap. The column used for measuring the gap is on w036, outside the three segments used for the pairs.

For Table 6 the corrected distance of 29.642193 mm is kept fixed. It is calculated again from reassessment/w036.png using the two candidate traces, the threshold of 128 and the common slope of the three rows below them. The slope is estimated from centers of strokes by least squares. The local spacing is half the projected distance between lines 6 and 8. This differs from the exploratory short-window spectral estimate in reassessment/short_windows.csv.

For each group of larger windows in counts.csv, the spacing for a segment is the median of its accepted window measurements. The median for the group is the median of the three segment values. Rounding is applied only after division by the unrounded spacing. The transition between three and four missing lines is at 4.5 intervals. The rows have the following meanings.

* cross_all uses all 16 accepted windows. cross_paired_upper and cross_paired_lower use six windows each. single_paired_upper and single_paired_lower apply the second estimator to these same pairs.
* cross_all_upper and cross_all_lower include the four unpaired windows, giving eight windows in each group.
* common_strip_a and common_strip_b use rule 1 on the parts of w013, w018 and w023 covered by both scans, at voxel sizes of 2.399 and 1.129 µm. They use narrower windows and a different selection rule. These are alternative estimates for the same three segments.
* lines_6_to_8 is the local estimate from the surviving rows of the column. A blank entry means the column is inapplicable.

No change of hand, physical compression or systematic variation throughout the roll is inferred from these overlapping samples. The assignment of the two proposed traces to one column remains provisional. See Angelotti et al., https://arxiv.org/abs/2606.29085v2, pp. 9 and 28.

## PHerc. 172, Figure 5B

The position of mark 8 in area 23 is given in position_8.csv. The darker band on the right determines the original assignment. Mean darkness is 255 minus the gray level, averaged over the width of each half from 13 pixels above the center to 13 pixels below it, inclusive. With 13.05 pixels per millimeter the interval between positions 7 and 9 on the left is 11.264 mm. A second possible assignment allows a line on the left at the same height as mark 8 on the right. The apparent interval on the left then consists of two intervals of 5.824 and 5.441 mm.

The table area_23.csv keeps the original 12 pairs of boundaries on the left from reassessment/split_trials.csv. It records the number of marks strictly inside the boundaries, with and without the hypothetical left position. The column changed is 1 if these counts differ. Two of the six changed counts reach four marks, above the range of the original exercise. This is a sensitivity check of the target count. The additional position has not been added to the author's marks. No pair has been added to the 289 trials and no success rate is inferred from the alternative assignment.

## Table 4 and comparison with the single profile

paired_matches.csv uses all 289 second-experiment positions in additional/predictions.csv at the 1.5 mm tolerance. An agreement is an exact match to the number of masked marks. A missing result counts as a non-match. Both, first_only, second_only and neither refer to matching the marked sequence. Two non-matching answers can differ from one another.
