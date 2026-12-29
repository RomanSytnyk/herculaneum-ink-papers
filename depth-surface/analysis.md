# Analysis record for the paired inputs

I summarised the plan after the run. The local plan for the additional comparison was dated 21 December 2026 at 17:24 CET. It was never registered publicly. The SHA-256 digest of the original file is `5d29cd2f44021533968e0d0e8b650970e2f2b809ad2e19eef8952fbe89902713`. The digest identifies the plan in my archive. It gives no independent proof of when I wrote it.

## Earlier results

In Table 7A I normalised each view separately, including the zeros outside the common mask. I required a gain of at least 0.03 and a positive lower bound on each scroll. The point estimate on PHerc. 841 fell below 0.03. I then checked one pair per spatial block. Separate normalisation changed the central profiles in all 230 pairs even though their raw values matched.

## What I fixed before running the four settings

I kept the same reader-v3 weights, mask, point order and crop assignments. The two samples comprised 3,000 points in 156 crops on PHerc. 841 and 861 points in 120 crops on PHerc. 1447. I kept all 125 and 105 spatial blocks, respectively. The raw central profile had to match at all 17 depths. I required this match again after each shared transformation. I also used a flat synthetic sheet and a curved one to check the centre and the neighbouring samples.

I compared the four [input settings](method/README.md) at the same points. For each setting G is the surface AUC minus the tangent AUC. The main additional contrast was G(J1) − G(S1). I also compared J0 with S0, changed the padding rule at each choice of scale, calculated the interaction and compared J1 with S0. I kept the original decision for Table 7A and set no new threshold for a gain.

I planned to reject incomplete runs. The AUC on each view in S0 and the difference between them had to agree with the archived values within 0.0005. The maximum difference between individual scores was a separate diagnostic. For each scroll I drew 2,000 samples of whole blocks with replacement using seed 20261244. I used the same draws across settings and views. I specified separate descriptive summaries for tiles with more than half their columns missing and for the remaining tiles.

## What I observed

The [reader-v3 checkpoint](https://huggingface.co/domenicor046/reader-v3) had SHA-256 `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`. I used [Villa at revision 47a9c37](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/vesuvius/src/vesuvius/image_proc/intensity/normalization.py), Python 3.11.18, NumPy 2.4.6 and PyTorch 2.15.0. I ran the model in evaluation mode on Apple MPS with float32 inputs.

All 3,861 points produced scores in each view under each setting. The S0 comparison matched all 7,722 archived scores. The [supplement](Supplement.md) gives the estimates and the paired differences. The [counts](normalisation/counts) preserve the comparisons needed for the AUC. Equality of individual scores and central profiles comes from the checks during the run. A second researcher can test the arithmetic without having those scores.

I checked the new CPU code on one point from each scroll and compared its inputs with the original implementation. The full set of results in the paper comes from the MPS run. The optional [source replay](method/SOURCE.md) explains how to calculate a separate set of results.
