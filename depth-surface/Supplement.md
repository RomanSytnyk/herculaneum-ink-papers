# Supplementary methods and results

## Depth registration and surface sampling in ink measurements from X-ray CT of Herculaneum papyri

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128)

I kept two references for the same measurement. For the addition experiment I saved the original profile at the new depth as well as at the old one. For the detector comparison I kept the sheet and tangent views at the same centre. This let me check which differences survived when I used a common depth or a common intensity scale.

### S1. Registration of the optical fields

I matched the outer rows of each optical field to the CT surface without using ink labels. The correlations below refer to the central rows held out of the fit on the 9.362 µm stack. The first column uses the spacing recorded in the optical files. The last two use the value in the acquisition paper. The 28-pixel blocks restore nearly the same working step as the first column.

Table S1. Correlation with the transferred CT image. Block widths are in optical pixels.

| Field | 0.68793625 µm, 14 | 0.34 µm, 14 | 0.34 µm, 28 |
|---|---:|---:|---:|
| η | 0.274 | 0.078 | 0.069 |
| ιτ | 0.329 | 0.156 | 0.157 |
| ν | 0.571 | 0.044 | 0.046 |
| ν₂ | 0.576 | −0.013 | −0.017 |

At the recorded spacing, eight patches had enough support in each of ν and ν₂. In ν the 90th percentile of displacement was 48.1 µm by linear interpolation and 96.5 µm by nearest rank. I used the former, with a limit of 50 µm. In ν₂ the two values were 40.6 and 46.5 µm. Seven of 16 landmarks matched in each field. I required eight, including at least two ridges and two grooves. The patch and landmark checks test different aspects of the fit. I used the fields for a controlled addition. The registration gives limited evidence about the position of an individual stroke.

### S2. Which responses changed sign

At the original depth I compared the original profile with a profile containing a positive Gaussian addition. I kept the sites with a positive change in contrast for the sign comparison. The axial standard deviation was 8 µm and the flanks received the full local amplitude. The first comparison used a separate depth for each profile. In the second I sampled the original profile again at the refitted depth. I added this second comparison after seeing the initial reversals.

Table S2. Counts among initially positive responses. The last four columns partition the second column. A reversal means a negative change.

| Field | Positive at the original depth | Reversed in each comparison | Only with separate depths | Only at a common depth | Nonnegative in each comparison |
|---|---:|---:|---:|---:|---:|
| ν | 630 | 1 | 419 | 1 | 209 |
| ν₂ | 343 | 0 | 197 | 0 | 146 |

One reversal in ν persisted. A different site turned negative only in the common-depth comparison. Subtracting the two negative counts would miss that distinction. The counts concern selected sites with synthetic additions. They give no estimate of the prevalence of reversed contrast in real ink.

Table S3. Reversal rates using separate depths. The omission range covers the estimates after leaving out each occupied cell in turn.

| Field | Cells | Equal weight per site | Equal weight per cell | Omission range, equal cell weights |
|---|---:|---:|---:|---:|
| ν | 24 | 66.7% | 65.5% | 64.0% to 66.9% |
| ν₂ | 16 | 57.4% | 45.2% | 42.7% to 48.2% |

The planned majority test used cell weights. Each cell covered 50 × 50 pixels on the resampled optical grid. I divided the number of reversals in each cell by its number of initially positive responses and averaged those fractions. The omission ranges describe sensitivity to individual cells. The intervals in the paper come from resampling whole cells. In ν₂ the site rate exceeds one half and the cell rate falls below it.

### S3. The four versions of each reader input

At each of 3,861 points I sampled 17 layers in a 384 × 384 tile on the sheet and another on its tangent plane. A column entered the common mask only when its mesh position and normal were valid and the entire profile fitted inside the cube in each view. I compared the scores at the central pixel (192, 192), counting from zero. The normalisation used the same clipping limits, median and scale across all 17 depths in a view.

For S0 and S1 I calculated the transformation separately for each view. For J0 and J1 I calculated one transformation from the two views at that point. With suffix 0 I included padding zeros and transformed them with the data. With suffix 1 I used measured values, including measured zeros, then set the gaps to zero. This last change affects the fitted statistics and the values in the gaps together.

Table S4. AUC by view on the original samples. G is the sheet AUC minus the tangent AUC. The intervals use the same block draws for the two views.

| Scroll | Setting | Sheet | Tangent | G [95% interval] |
|---|---|---:|---:|---:|
| 841 | S0 | 0.8823 | 0.8572 | +0.0251 [+0.0075, +0.0455] |
| 841 | J0 | 0.8828 | 0.8569 | +0.0259 [+0.0084, +0.0465] |
| 841 | S1 | 0.8681 | 0.8594 | +0.0087 [−0.0063, +0.0242] |
| 841 | J1 | 0.8695 | 0.8577 | +0.0119 [−0.0033, +0.0282] |
| 1447 | S0 | 0.7844 | 0.7345 | +0.0499 [+0.0234, +0.0745] |
| 1447 | J0 | 0.7856 | 0.7336 | +0.0520 [+0.0248, +0.0766] |
| 1447 | S1 | 0.7702 | 0.7277 | +0.0425 [+0.0146, +0.0690] |
| 1447 | J1 | 0.7704 | 0.7285 | +0.0419 [+0.0139, +0.0682] |

I had already seen the original AUCs and checked one pair per block before planning this additional run. I used the same points and weights. The original decision required a gain of at least 0.03 and a positive lower bound on each scroll. The gain on PHerc. 841 fell short. I kept this decision and set no further pass threshold for the new contrasts.

Table S5. Paired differences in G. The first row is the main additional comparison. Intervals are individual 95% percentile intervals. The last row changes the scale rule and the treatment of padding together.

| Difference | PHerc. 841 | PHerc. 1447 |
|---|---:|---:|
| J1 − S1 | +0.0032 [+0.0009, +0.0063] | −0.0006 [−0.0036, +0.0021] |
| J0 − S0 | +0.0009 [+0.0002, +0.0016] | +0.0021 [−0.0007, +0.0050] |
| S1 − S0 | −0.0164 [−0.0320, −0.0009] | −0.0074 [−0.0317, +0.0177] |
| J1 − J0 | −0.0141 [−0.0295, +0.0010] | −0.0101 [−0.0337, +0.0148] |
| (J1 − S1) − (J0 − S0) | +0.0023 [−0.0001, +0.0054] | −0.0028 [−0.0060, +0.0004] |
| J1 − S0 | −0.0132 [−0.0288, +0.0020] | −0.0080 [−0.0321, +0.0173] |

I drew 125 spatial blocks with replacement on PHerc. 841 and 105 on PHerc. 1447. I repeated this 2,000 times per scroll, restarting NumPy's default random generator with seed 20261244 for each scroll. For each draw I compared every ink point with every background point, including pairs in different blocks. A tie counts as half a win. I formed the differences within each draw and then took the 2.5th and 97.5th percentiles by linear interpolation. I used unrounded values throughout.

The interaction in Table S5 asks how much the effect of sharing a scale changed when I excluded the padding from the fit. Its interval includes zero on each scroll. A positive estimate of G and a positive change in G answer different questions.

### S4. Padding and the scale used by the reader

Table S6. Descriptive results for points grouped by the fraction of the tile filled with padding. The last column counts pairs that needed a fallback scale in S0. J0 gave the same counts. No pair needed a fallback in S1 or J1.

| Scroll | Padding | Ink | Background | G in S0 | G in J1 | Fallback in S0 |
|---|---|---:|---:|---:|---:|---:|
| 841 | Up to half | 531 | 514 | 0.0134 | −0.0045 | 0 |
| 841 | Over half | 969 | 986 | 0.0323 | 0.0219 | 1955 |
| 1447 | Up to half | 347 | 346 | 0.0560 | 0.0536 | 0 |
| 1447 | Over half | 82 | 86 | 0.0180 | −0.0174 | 168 |

Within each group I compared only the ink and background points in that group. The full AUC also counts pairs that cross groups. The groups cover different regions. Their gains are descriptive and have no separate decision rule.

In each pair, the raw central values agreed over all 17 depths. Separate normalisation gave different central profiles in all 3,861 pairs under each padding rule. A common transformation preserved the match. The repeat of S0 gave the same 7,722 central scores as the archived run. The public counts allow a check of the four sets of rankings. The score and profile checks rely on summaries recorded during the run.

### S5. How gaps affect the AUC

I took the maximum recorded score at the five offsets along the reference normal. Missing scores received zero. In these data every recorded maximum was positive. A recorded ink score therefore beats a missing background score and two missing scores tie.

Table S7. Coverage by class and by ink–background pair. A complete pair has a score at each end.

| Scroll | Ink with scores | Background with scores | Complete pairs | AUC among scored points | AUC over all points |
|---|---:|---:|---:|---:|---:|
| 841 | 1232/1500 | 1232/1500 | 1,517,824/2,250,000 | 0.8215 | 0.7169 |
| 1447 | 382/429 | 387/432 | 147,834/185,328 | 0.7446 | 0.6924 |

For ink coverage p, background coverage q and AUC A among scored points, the three contributions are pqA, p(1 − q) and ½(1 − p)(1 − q). Their sum gives the formula in Section 4.6. On PHerc. 841, equal coverage in the two classes still left almost one pair in three without a score at one or more points.

### S6. Additional checks

**Depth of the edge.** On PHerc. 500P2, I located the largest outward fall in the smoothed CT profile and fitted a parabola through three consecutive differences. The position of its peak could move by up to half the spacing between layers. The median shifts of 1.54 and 1.51 µm describe changes in that estimate. The 5 µm step used for the contrast calculation came from interpolation. Of the 62 unmarked strips, one had only 79 usable positions out of 99. I required at least 80. The comparison of stripe widths used the 30 complete pairs.

**Shared offsets.** I ran 32 shuffles in each of ten windows. I chose the five windows in Fig. 2 after seeing the results. The [other five](../depth-registration/roll/other_windows/README.md) came from windings with label masks. I placed each window where the mask covered the most pixels, subject to at least 85% block coverage in each scan. The gain in mean correlation fell below 0.10 in w033 and w047 in the figure and in w035 and w039 in the other set.

**Spatial groups.** For [Table 9](additional/README.md), I kept the original scores and repeated the paired draws for J1. The bootstrap unit was one block or a group of 2 × 2 or 4 × 4 blocks within a segment. I used 2,000 draws for each row, starting with seed 20261244. After excluding 18 blocks on PHerc. 1447, 638 points contributed to the AUC. The estimate was 0.0322 at each grouping. The intervals for the larger groups included zero. I chose these checks after inspecting the earlier comparisons.

**Figure 7.** I changed the padding rule first, keeping separate scales. I then fitted a common scale to measured samples. The last row compares the final setting with the initial one using the same paired draws. The changes add up before rounding. Each interval comes from its own distribution of paired differences (Table S5).

### S7. What can be repeated

The [calculation guide](README.md) lists the inputs and commands. The [paired input example](method/README.md) tests the two padding rules and measured zeros. The [block counts](normalisation/README.md) reproduce the paired AUCs. Repeating the original image analysis requires the scans, meshes, optical data, annotations and trained weights. The article gives the study references and the figure credits.
