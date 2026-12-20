# Bibliography checks

The [article references](../paper/references.tex) use 31 distinct keys.
On 20 December 2026 the arXiv identifiers, first authors, titles and years
were checked against the abstract pages. The following links use the exact
keys from the manuscript.

[transfer](https://arxiv.org/abs/2201.05587), [bat](https://arxiv.org/abs/2303.08976), [counters](https://arxiv.org/abs/2102.05297), [cdmpp](https://arxiv.org/abs/2311.09690), [gp](https://arxiv.org/abs/0912.3995), [elites](https://arxiv.org/abs/1504.04909), [kb](https://arxiv.org/abs/2502.10517), [atrex](https://arxiv.org/abs/2607.14541), [kopt](https://arxiv.org/abs/2609.30059), [cudaagent](https://arxiv.org/abs/2602.24286), [qwen](https://arxiv.org/abs/2505.09388), [clblast](https://arxiv.org/abs/1705.05249), [cltune](https://arxiv.org/abs/1703.06503), [few](https://arxiv.org/abs/2507.15277).

## Journal, proceedings and repository records

The DOI resolver and direct registration APIs were unavailable during this
check. The publication or repository records below identify the cited works.
For the Zenodo concept DOI the author record lists the software, date and
contributors. The snapshot used for the actual data is pinned separately.

| Key | Record used to check publication details |
| --- | --- |
| `roofline` | [Published article](https://aiichironakano.github.io/cs596/Williams-Roofline-CACM09.pdf#page=1) and [journal entry](https://cir.nii.ac.jp/crid/1360574095650088960), 52(4), 65–76 |
| `tuning` | [Future Generation Computer Systems](https://www.sciencedirect.com/science/article/pii/S0167739X18313359), 90, 347–358 |
| `hip` | [VU Amsterdam research record](https://research.vu.nl/en/publications/bringing-auto-tuning-tohip-analysis-oftuning-impact-anddifficulty/), Euro-Par 2024, Part I, 91–106 |
| `fair` | [Author ORCID works record](https://orcid.org/0000-0002-2947-9444) lists [Zenodo 15364124](https://doi.org/10.5281/zenodo.15364124) on 8 May 2025 |
| `methodology` | [Future Generation Computer Systems](https://www.sciencedirect.com/science/article/pii/S0167739X24002498), 159, 489–504 |
| `digits` | [UCI data and citation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) and [attribution terms](https://creativecommons.org/licenses/by/4.0/) |
| `clopper` | [Biometrika](https://academic.oup.com/biomet/article-abstract/26/4/404/291538), 26(4), 404–413 |
| `portfolio` | [PyTorch engineering article](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/), 6 March 2026 |

## Code and data

The GitHub API returned the cited full commit for every revision below.
The CLBlast files, parameter directory and digit data were checked at those
revisions. The original data and upstream search code keep their own terms.
A reference to software does not imply an end-to-end reproduction.

| Key | Pinned source |
| --- | --- |
| `ktcode` | [kernel_tuner 6fcc115](https://github.com/KernelTuner/kernel_tuner/tree/6fcc11533074b110236ed6d21271b931af797eb5) |
| `fair` | [benchmark_hub ca104e9](https://github.com/AutoTuningAssociation/benchmark_hub/tree/ca104e907d22c7a78067c234fb933da731d18a90) |
| `evolve` | [openevolve 3bbae63](https://github.com/algorithmicsuperintelligence/openevolve/tree/3bbae63ca87276e072eef475fbd13a38d9cc3ae0) |
| `hipagent` | [GEAK e0dbe58](https://github.com/AMD-AGI/GEAK/tree/e0dbe580e9096ec7f9cb785ec4e74922417fc94c) |
| `clarchive` | [CLBlast-database 6d5bdfa](https://github.com/CNugteren/CLBlast-database/tree/6d5bdfa765fa44e42186bfe1f81b81494aeee0a5), [CLBlast e040b54 db.py](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/scripts/database/database/db.py), [CLBlast e040b54 tuning.cpp](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/tuning.cpp), [CLBlast e040b54 kernels](https://github.com/CNugteren/CLBlast/tree/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/kernels) |
| `cldot` | [CLBlast e040b54 xdot.hpp](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/kernels/xdot.hpp) |
| `digits` | [scikit-learn f1a7d9c digits.csv.gz](https://github.com/scikit-learn/scikit-learn/blob/f1a7d9c526c9aef06718ec2269e55a8e10ea5c95/sklearn/datasets/data/digits.csv.gz) |

## Published hardware descriptions

The four remaining entries supply descriptors, separate from measured speed.
The Turing and Ada white papers include the reference board specifications.
For the simulated B200 the aggregate rates are divided by eight, as recorded
in the [reservation](../challenge/reservation.json).

| Key | Manufacturer documentation |
| --- | --- |
| `ada` | [Ada architecture, Appendix A](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) |
| `hopper` | [H100 SXM and NVL](https://www.nvidia.com/en-au/data-center/h100/) and [compute capabilities](https://developer.nvidia.com/cuda/gpus) |
| `turing` | [Turing, Table 1](https://developer.nvidia.com/blog/nvidia-turing-architecture-in-depth/), [RTX 3090](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/) and [RTX 3060 laptop](https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/gaming-laptops.html) |
| `blackwell` | [HGX](https://www.nvidia.com/en-us/data-center/hgx/), [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) and [RTX PRO 6000 Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) |

`python3 scripts/paper.py --bundle scratch/source.tar.gz` checks the local
citation graph and packages only the sources used. Building with
`--work`, `--pdf` and `--render` also inspects the PDF. These are local
consistency checks. They cannot guarantee future availability of links.
