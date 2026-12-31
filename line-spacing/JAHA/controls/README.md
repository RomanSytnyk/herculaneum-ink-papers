# Additional calculations for PHerc. 1667

These checks were made after the columns had been examined. They use the existing measurements. No marks or trials were added to Table 4. Run the following in the directory containing verify_all.py after installing the dependencies in requirements.txt.

    python3 -B control_columns.py

## Comparing columns 16–18 with column 6

The comparison in the Discussion uses the distances from Table 5 and the pairs of upper and lower windows in placement/pairs.csv described before Table 6. The image of each column and the reference windows play different roles. For example, column 16 was measured on w023. Its distance was divided by the spacing estimated on w013 and w018, excluding w023. For columns 17 and 18 on w018, the reference segments were w013 and w023. For column 6 on w036 all three segments were available.

The program takes the accepted pairs from expected/areas.csv. See window_positions.py for recalculation of the window measurements. The target segment and both neighboring numbers are excluded. The spacing is the median of the segment medians, calculated separately for upper and lower positions. With two segments the median is the mean of the two values. Rounding is applied only after division. The rounded number of intervals is reduced by one.

The first row of columns.csv refers to the actual gap in column 6. The other rows give the nine placements of the two boundaries in each of columns 16–18 from columns/examples.csv. For each boundary the nominal shifts are −0.5, 0 and +0.5 mm. The distances were measured on the pixel grid. The three columns were chosen with the preliminary transcription available. The 27 placements concern three examples. See Angelotti et al., https://arxiv.org/abs/2606.29085v2, pp. 9, 28 and 31–32.

The fields using_upper and using_lower give the counts based on the two medians. These agree throughout the three controls. The Image column in Table 5 uses a different calculation on each masked image. The fields pairs, changed, min_individual and max_individual describe the individual pairs before aggregation. At the largest imposed distance in columns 16 and 18, some individual windows give a different count.

In masks_2.csv and masks_1.csv the same two medians are used for the PHerc. 1667 positions from the second and first experiments, respectively. The target is the number of masked marks and original denotes the estimate in additional/predictions.csv based on other segments. Both medians gave the marked count for the 24 positions on two images in the second experiment and the 45 positions on five images in the first. The trials overlap. The two sets are kept separate.

## Position of the lower trace in Fig. 6

The primary local spacing is half the projected distance between the centers of lines 6 and 8. As an additional check, L is assumed to belong to the immediately preceding line. The distance from L to line 8 is then divided by three. The common inclination is still fitted to lines 6–8. File local.csv gives the individual projected intervals, the mean, the unrounded quotient and the count. The identifiers 6-8 and L-8 distinguish the two calculations. The labels U and L in the diagram denote groups of traces. Only part of a line is visible at L. Including this point in the spacing estimate makes the result sensitive to the same point used to measure the gap. The calculation does not establish an additional lost line.

The program obtains all 51 positions directly from reassessment/w036.png for the three intensity thresholds and checks them against reassessment/centroids.csv. The slope is fitted by least squares with a separate intercept for each line. For verification against the original map use reassess.py --maps MAPS as described in the main README.

## Additional check of the six pairs

This calculation was made after the analysis reported in the paper. It combines the paired reference spacings with the displacements of U and L. Run `python3 -B paired_sensitivity.py` from the directory above. In [paired_sensitivity.csv](paired_sensitivity.csv) the first count in a pair uses the upper windows and the second uses the lower windows. The median was calculated first within each segment and then across the selected segments.

At the original positions and a threshold of 128, the counts were three and four. They remained so when w013, w018 or w023 was excluded in turn. With all three segments, the same result was obtained for all nine combinations of shifts up to 0.5 mm and for 21 of the 25 combinations up to 1 mm. The nine positions are included in the 25. At the higher threshold of 192 the result held for eight of nine positions up to 0.5 mm. These are assumed displacements of the same two traces. The frequencies do not indicate the probability of either reading.
