# Credits and terms

## Code

The [Apache License, Version 2.0](LICENSE) covers the original Python scripts and tests, including the statistical and plotting routines. It excludes datasets, model weights, figures and third-party material. The [villa MIT notice](docs/licenses/villa-MIT.txt) applies to material from ScrollPrize/villa. It does not license this whole repository. Obtain external code, weights and training sets from their providers.

## Scans, labels and maps

The Vesuvius Challenge supplies the CT, reference surfaces, annotations and prediction maps. I evaluated [PHerc0841](https://scrollprize.org/data_browser/PHerc0841) and [PHerc1447](https://scrollprize.org/data_browser/PHerc1447). The training recipes also use [PHerc0139](https://scrollprize.org/data_browser/PHerc0139) and [PHerc0814](https://scrollprize.org/data_browser/PHerc0814).

[Recommended dataset citation](https://scrollprize.org/data#vesuvius-challenge---ct-scans-of-herculaneum-papyri)

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

Youssef Nader released [PHerc. 1447 surfaces w058 / w060 / w062 with ink predictions](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), revision `7e4d918712a8d8642a6fdeee45b80217c1e98317`. I used the annotations and certainty masks for w058 and w060. [Inkbench](https://github.com/inksweep/inkbench/blob/b391e2f94dc5564f9c7abe939f6f4030c15652ac/docs/results.md#pherc1447-p1447) reports that v8-in predictions helped refine the annotations.

The scan and annotation records specify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). It covers non-commercial uses and requires attribution, a licence reference and an indication of changes. Obtain data from the providers. The inventories in `data/` list source keys and checksums. The single-crop check identifies one input by its origin in the scan. No CT values, individual annotations, maps or checkpoint files accompany the code.

For Figure 3 I projected PVOL scores and write flags onto the Vesuvius Challenge mesh for PHerc0841 w00. I cropped the projection and adjusted the contrast. The repository includes the [plotting script](scripts/figure3.py) and [pixel counts and digests](summary/coverage.json). The panels belong to the paper and fall outside the code licence.

## External software and checkpoints

| Source | Terms stated by the provider |
|---|---|
| [ScrollPrize/villa](https://github.com/ScrollPrize/villa) | MIT. The [reader](docs/inference.md) and [stos](docs/training.md) use different revisions. |
| [Domenico Russo, reader-v3](https://huggingface.co/domenicor046/reader-v3) | MIT for the model release. The reader also supplied the S9 pseudo-labels. |
| [Surface m7](https://huggingface.co/scrollprize/surface_m7_nnunet#attribution--license) | Apache-2.0 on the card. The card gives priority to any differing terms from Tony Li, OzanM., Yiheng Wang and PaulG, the original authors. |
| [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures/blob/v0.4.4/LICENSE) | Apache-2.0 |
| [stos](https://huggingface.co/scrollprize/stos) and [stos supervision](https://huggingface.co/buckets/scrollprize/datasets/tree/stos) | The release cards list MIT. Check the underlying scans separately. |
| [DINOVOL v2](https://huggingface.co/scrollprize/models?search=dinovol) | MIT. The feature probes used patch size 8, step 352500, revision `6a8cccba`. |

## Publication conditions

The [Vesuvius Challenge FAQ](https://scrollprize.org/faq) asks researchers to cite the datasets and obtain written approval for disclosures of hidden text or associated code. The [Data Agreement](https://forms.gle/HV1J6dJbmCB2z5QL8) names ink label images and addresses redistribution separately. Check the terms that apply to your access and any additional conditions on the source scrolls before sharing results. The study reports point discrimination and coverage.

The weights incorporate training data from other scrolls. See the [reader training configuration](https://raw.githubusercontent.com/DomRusso2/reader-v3/4a9f1c633d2f30d9b522922ec1cb52c082013183/train_config.json) and the [v8-in inventory](https://huggingface.co/datasets/YoussefMoNader/ink-8um-v8-patchpack#segments). I could not establish which scrolls contributed to the m7 training fold.
