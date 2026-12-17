# Do six probes tell us how a different workload will behave?

They reduced error on every one of the twelve simulated H100 draws. The two historical GPU studies gave a different answer. For the W7800 replay the mean change in absolute log-gain error was +0.00094 with a 95% interval spanning zero. On a second device, the RTX 2080 Ti, the probes slightly increased error for familiar operators.

## A second timing study

We used the [precommitted protocol](../replication/design.md) with the GPU timing tables in a separate part of the [pinned Benchmark Hub](https://github.com/AutoTuningAssociation/benchmark_hub/tree/ca104e907d22c7a78067c234fb933da731d18a90/currently_unused). The source boards were an RTX 3060 Laptop and an RTX 3090. For 16 disjoint configuration panels and three workloads, we used six settings from other operators to predict 128 untouched settings. We repeated the forecast after removing the predicted family's source results. Calibration and scoring schedules never overlapped.

Each setting's gain is the natural logarithm of the incumbent median divided by the setting's median. The main loss is mean absolute error over valid pairs. Each workload and panel has equal weight. Of 6,144 distinct scoring settings, 5,520 supplied complete timings and 624 failed. The underlying tables lack sufficient evidence of code identity and numerical equivalence for a replacement decision.

| Predictor | Error, familiar | Error, withheld | Familiar rank correlation | Withheld rank correlation |
|---|---:|---:|---:|---:|
| RTX 3060 Laptop source | 0.264290 | 0.572356 | 0.777 | 0.119 |
| RTX 3090 source | 0.266608 | 0.581471 | 0.766 | 0.076 |
| Equal source weights | 0.259244 | 0.575392 | 0.776 | 0.098 |
| Hardware weights | 0.259236 | 0.575368 | 0.776 | 0.099 |
| Fixed probes | 0.259160 | 0.575531 | 0.776 | 0.099 |
| Greedy probes | 0.259535 | 0.575566 | 0.776 | 0.096 |

The registered criterion required a negative upper endpoint for the change relative to **both** source controls in the familiar condition. The paired 95% interval against hardware weighting was [+0.000016, +0.000593]. Against equal weights it was [+0.000020, +0.000565]. Assigning a log gain of −2 to each failure preserved the direction of both differences.

The hardware weights were 0.50266 and 0.49734. The two blended predictions differed by only 0.000216 on average, compared with 0.08112 between single sources. Across the familiar folds the greedy policy paid for 288 probes with two failures. The fixed design had 30 failures at the same count. Greedy probes used an average 6.72 component seconds per fold plus 43.13 for reference banks. Better probe availability did not improve accuracy here.

A simple stop rule would offer the best predicted setting only if it cleared 1.03×. With source data for the operator it made 41 offers, 13 more than 3% slower than the incumbent. After withholding that operator it made no offers. A setting actually cleared 1.03× in 37 of those 48 folds. This is the risk of a zero-trial discard on an unfamiliar family.

## Inspect and recompute

The [forecast manifest](../traces/replication/forecasts/sealed.json) was published [before scoring](holdouts.md). The report regenerated all 96 folds and reimported the nine original Git objects. A [separate reader](../scripts/forecast_audit.py) uses the standard library to recalculate the targets, group averages, paired intervals and final decision. With no arguments it reads the reduced tables offline. The following commands reproduce the full check with the nine original files.

```sh
python3 -m replication.seal
python3 -m replication.study report --raw scratch/corpus --fetch --out scratch/corpus-report
python3 scripts/forecast_audit.py --raw scratch/corpus --out scratch/readback.json
```

[Raw panels](../traces/replication) · [Scored predictions](../results/replication/scores.json.gz) · [All folds](../results/replication/folds.csv) · [Grouped results](../results/replication/groups.csv) · [Intervals and prices](../results/replication/report.json) · [Readback](../results/replication/readback.json)
