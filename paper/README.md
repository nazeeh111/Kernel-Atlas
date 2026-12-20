# When Do GPU Kernel Probes Pay Off?

[Read the PDF](../output/pdf/Kernel-Atlas.pdf) · [Compressed source archive](../output/Kernel-Atlas-arXiv.tar.gz) · [Regenerate all tables and figures](../docs/reproduction.md#rebuild-the-figures-and-paper)

The paper asks when measuring other kernels on a new target repays the local trials those probes displace. It combines historical GPU measurements, simulated search with recorded model usage, compiler checks and CPU applications. None of those data establish a deployment win on physical hardware.

## Source package

The bundle follows the [arXiv TeX submission guidance](https://info.arxiv.org/help/submit_tex.html). It has a single root `main.tex`, modular inputs, an inline bibliography and vector figures drawn in LaTeX. It needs no shell escape, network, model weights, external figure conversion or bibliography processor. The paper omits branding and author identities. The artifact is prepared for submission. No upload, author declaration or distribution license selection has been made.

To compile independently, extract the source archive into an empty directory and run `pdflatex -no-shell-escape -halt-on-error main.tex` three times from that directory. The [packager](../scripts/paper.py) also checks source completeness, the citation set, PDF links, embedded fonts, build diagnostics and page count. The archive omits generated PDF, logs, local paths and private review notes. The build date is fixed for reproducibility. The [holdout history](../docs/holdouts.md) records the actual access order.

## Evidence by question

| Question | Procedure | Inputs and measurements | Reports |
|---|---|---|---|
| Do two calibration operators predict six others? | [Cross-vendor protocol](../portability/design.md) | [Source and two stages of target access](../traces/portability) | [Prediction and lookup rows](../results/portability), [reassignment and price](../results/attribution) |
| Does the result survive withheld operator labels? | [Operator reservation and tests](../unseen/design.md) | [Committed forecasts and observations](../traces/unseen) | [Each implementation](../results/unseen/summary.json), [overlap of proposed alternatives](../results/diagnostics/trial-overlap.csv) |
| How often is a better forecast followed by a worse choice? | [Profile aggregation](../scripts/measurements.py) | [Every profile and budget](../results/diagnostics/profile-outcomes.csv) | [Cross-tabulation](../results/diagnostics/discordance.csv), [interactive chart](../docs/measurements.html) |
| Were the probes cheap? | [Duration price assumptions](../docs/duration.md) | [Paired charges](../results/diagnostics/duration.csv) | [Price sensitivity](../results/diagnostics/duration.json), [upstream readback](../results/diagnostics/duration-readback.json) |
| Could errors in calibration overturn a mean error comparison? | [Sensitivity model](../docs/precision.md) | [Perturbations](../results/precision/witnesses.csv) | [Box bounds](../results/precision/calibration.json), [direct enumeration](../results/precision/readback.json) |
| What did the first transfer policy change? | [Protocol](../docs/protocol.md), [split](../protocols/split.json) | [Discovery, confirmation, score and meter](../traces/test) | [Original endpoints](../results/test), [fixed and adaptive replications](../results/adaptive) |
| How did the later policies perform? | [Pooled design](../followup/design.md), [last design](../challenge/design.md) | [Ada](../traces/ada), [Blackwell](../traces/challenge) | [Ada](../results/ada), [Blackwell](../results/challenge), [all points](../results/frontiers) |
| What changes when a competitor selects its own budget? | [Comparison script](../scripts/strongest.py) | [Checkpoint rows](../results/frontiers/points.csv) | [All considered reference points and sensitivity](../results/diagnostics/checkpoints.csv) |
| What do the two HIP table studies show? | [Provenance](../docs/data.md), [prediction replication](../docs/forecasts.md) | [Original samples](../traces/panels), [second study](../traces/replication) | [Table replay](../results/test/archive.json), [independent reader](../results/replication/readback.json) |
| Which work was paid for? | [Meter reader](../scripts/billing.py), [CPU rerun](../scripts/reinfer.py) | [Checkpoint bills](../results/billing/checkpoints.csv), [restart history](../traces/recovery.json) | [Original costs](../results/billing/summary.json), [separate replication](../traces/inference-check/completed.json), [combined usage](../results/replication-costs.json) |
| How often do the same nominations pass again? | [Frozen repeat procedure](../stability/design.md), [separate cost bounds](../stability/README.md) | [All builds and timing streams](../traces/stability) | [Joint results and gate decisions](../results/stability), [worker limits](../results/diagnostics/worker-bounds.csv) |
| Did applications recover their costs? | [Selected stages](../examples/README.md), [register tiles](../tiles/README.md) | [Clean build](../traces/clean-rebuild), [third checkout](../traces/release-host), [digit application](../traces/digits) | [Host and modeled costs](../results/diagnostics/clean.json), [six timed builds](../results/diagnostics/host-series.json), [all simulated draws](../results/frontiers/applications.csv) |

## Reference checks

The [bibliography](references.tex) gives direct DOI, arXiv, official product or revision links. Bibliographic checks covered titles, authors and identifiers on the publisher or preprint records. Hardware descriptors were checked against manufacturer specifications. Descriptors supply nominal inputs to the simulation. Software references use complete revision identifiers. The CLBlast records come from the pinned compressed object, the HIP panels retain source object identifiers, and the [pixel data](../examples/digits/README.md) include preprocessing and license attribution. Hyperlink equality between TeX and PDF is a separate check from verifying the cited material.
