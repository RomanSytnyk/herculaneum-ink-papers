# Analysis decisions

I recorded the analysis plans locally before each experiment. [Original digests](originals.sha256) identify the source documents in the research log. The digests cover the original files. They do not establish an independent timestamp.

## Sampling and uncertainty

On PHerc0841 I used 1,500 ink and 1,500 background points in w00. A 4 × 4 pixel cell had to be uniform in class and fully within both masks. The 125 blocks each span 128 × 128 level-2 cells. On PHerc1447 I used 750 points per class per segment inside the certainty masks of w058 and w060. Each of the 152 blocks covers 256 × 256 pixels on one segment. Pooled AUC includes comparisons across segments.

The detector and tile comparisons use all points. The local experiments use all 156 crops on PHerc0841 and the first 120 entries of a seeded permutation of 394 eligible PHerc1447 crops (20261229). This left 861 points, including 429 ink points, in 105 blocks. The published reader map had already been evaluated on the full cohort.

AUC awards half credit for ties. I resampled whole blocks with replacement 2,000 times, used the same draws across methods and took the 2.5th and 97.5th percentiles. The orientation analysis resamples whole crops, weights points equally and assigns half credit to abstentions. Adjacent blocks may share CT context.

## Decisions made before the main comparisons

For each ratio use E(X) = AUC(X) − 0.5 on the same points in numerator and denominator. Compare the point estimate with the specified threshold.

| Experiment | Rule |
|---|---|
| Masking | E(M) / E(F) ≥ 0.85 supports continuing with local geometry. F is one full tile per point. |
| Point-seeded tracing | Select a tracing variant on PHerc0841 and keep it fixed for PHerc1447. I selected Vb with a threshold of 0.2 and a search range of ±12 voxels. On that scroll E(Vb) / E(M) ≥ 0.85 confirms retention. Partial retention requires 0.60 ≤ E(Vb) / E(M) < 0.85. |
| PTAN | Require a valid centre and at least 1,024 common pixels. Surface minus tangent must reach 0.03 with a positive lower paired confidence limit on both scrolls. Seed 20261244. |
| PVOL | Divide E(PVOL) by E(Vb). Require at least 0.90 on both scrolls for preservation, or at least 0.70 on both with one below 0.90 for partial retention. Seed 20261243. The ratio relative to M is secondary. |

## Departures and exploratory analyses

- Two of three PHerc0841 alignment cubes failed the original axial check. The study applied a 1.5-voxel axial correction and subsequently corrected the tangential positions on the flattened canvas. The early alternative-mesh comparison retained an offset.
- The S9 placement check reached 59.2% against a 60% minimum. The training run kept all seven tiles. The final evaluation used a complete CT inventory after a repeat run.
- Memory limits reduced the m7 window to 128³. The DINOVOL probe used 64³ inputs. Native-scale DINOVOL and surface texture failed their permutation checks.
- The first PHerc0841 tracing analysis used seed 20261226. The manuscript uses the registered 20261227. The PHerc1447 tracing analysis uses 20261232.
- Two development crops had been inspected before the full PVOL plan. The 5% redundancy rule used timing and coverage. The primary analysis assigns zero to every unwritten point. The exploratory comparison on written points rebuilds blocks after filtering and restarts seed 20261243 on each scroll. The exact original settings of that secondary bootstrap could not be recovered.
- I chose four windows per segment from crop footprints before viewing scores or labels. I then inspected wider views and selected an additional PHerc0841 detail for Figure 3 because of its visible pattern. It lies outside the original twelve windows. I had already seen a coarse overview with labels and later checked the detail against the annotations. No independent readers assessed legibility.
