# Terms for the derived data

I share the measurements, counts and results in the CSV, JSON and NPZ files under the [Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).

If you reuse these data, credit Roman Sytnyk and the original data providers, link to the licence and say what you changed. The licence allows sharing and adaptation for non-commercial purposes.

## Sources and changes

I sampled profiles from the [Vesuvius Challenge CT scans and surface meshes](https://scrollprize.org/data#how-to-cite). I aligned the [optical measurements](https://huggingface.co/datasets/scrollprize/profilometer) with CT and compared detector scores with [Youssef Nader's annotations for PHerc. 1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces). The study folders describe how I grouped the measurements and calculated the tables.

The [optical data notice](depth-registration/source/Profilometry_license.txt) gives the terms for the profilometry release. The [pipeline credits](surface-geometry/pipeline/NOTICE.md) list the scan authors, annotation sources and model releases. The original scans, meshes, annotations and trained weights keep their providers' terms.

## Code and documentation

The [MIT licence](LICENSE) covers my original code and documentation unless a separate licence applies. The original scripts and tests in `surface-geometry/pipeline/` use [Apache 2.0](surface-geometry/pipeline/LICENSE). The [Villa notice](surface-geometry/pipeline/docs/licenses/villa-MIT.txt) applies to material from ScrollPrize/villa.
