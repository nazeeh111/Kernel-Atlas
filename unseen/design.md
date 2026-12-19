# Prediction on five unopened implementations

## Question and order

After scoring the original cross-vendor panel we found that one rank-one update implementation accounted for about 68% of the difference between two predictors. This motivates a test on implementations whose times have never entered the study. The device descriptors and calibration times have been examined before. This is a follow-up on previously examined devices. Only the new operator labels are held out.

The [reservation](reservation.json) precedes model construction for this analysis. The same [upstream snapshot](https://github.com/CNugteren/CLBlast-database/tree/6d5bdfa765fa44e42186bfe1f81b81494aeee0a5) and [license](../traces/portability/LICENSE) apply. The compressed database is public and under no independent custody. Drop all numbers at the JSON decoder in the metadata pass. Reuse the 65 target profile descriptors from the previous study and retain every unused FP32 GPU implementation present on at least 52 of them. The [full support counts](panel.json) leave five names. Intersect the five lists, leaving 63 profiles. Exactly one earlier AMD and one earlier NVIDIA profile are absent. Use the earliest matching section for each. Within an implementation select only unique argument-matched settings with support on every retained profile. Sort settings by the digest of the study identifier, kernel and key. The order in the original database is hidden from the predictor. This excludes unreported settings. Keep the two physical device exclusions.

| Stratum | Implementations | Settings each | Interpretation |
|---|---|---|---|
| Dot | Xdot, XdotEpilogue | 4, 4 | Two stages of one reduction family absent from the earlier CLBlast table |
| Related | TransposePadMatrix, Xgemv, XgemvFastRot | 6, 12, 44 | Variants related to earlier transpose and matrix-vector tasks |

The [dot tuner](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/kernels/xdot.hpp) explicitly warns that the intermediate result depends on a later stage. Never interpret two separately selected dot entries as one correct dispatch or add their times to simulate a pipeline. The experiment addresses ranking of individual recorded durations. Each stage is a separate table. The two stages form one stratum for inference. The [reduction](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/kernels/level1/xdot.opencl) has synchronization and a distinct epilogue, features absent from the transfer model.

## Source and predictions

Use the same 52 source devices and no timing rows except copy and AXPY. Use no observation of any of the five implementations on any device, including sources, until the predictions, prices, code and test plan are committed. Each target sees its previously recorded three purchases per anchor. Charge those six for each policy consuming them. Restrict each view to its own setting IDs. The pre-existing calibration table has all requested settings. Check the complete 65-profile slice against the [digest published with the original forecasts](https://github.com/nazeeh111/Kernel-Atlas/commit/0eacf25e266718cc4a949bbdc11c4646e0655211), including the two profiles omitted here. Abort on a changed or incomplete anchor table.

Use the [original geometry projection and weighted ridge update](../portability/design.md) with its fixed feature scaling, kernel width, hardware weights, neutral setting, regularization of 0.04 and 10-place rounding. Map the new implementations into workgroup size, work-per-thread parameter and vector width as follows, prior to the log transform.

| Table | Group size | Work proxy | Vector proxy |
|---|---|---|---|
| Xdot | WGS1 | 1 | 1 |
| XdotEpilogue | WGS2 | 1 | 1 |
| TransposePadMatrix | PADTRA_TILE squared | PADTRA_WPT squared | 1 |
| Xgemv | WGS1 | WPT1 | 1 |
| XgemvFastRot | WGS3 | WPT3 | VW3 |

The [transpose](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/kernels/transpose_pad.hpp) and [GEMV](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/kernels/xgemv.hpp) settings are proxies. The [rotated kernel](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/kernels/level2/xgemv_fast.opencl) also uses vectorized loads and local memory. One stands for an absent knob. In particular both stages of the dot product get identical forecasts for the same group size. This exposes an architectural limitation without using the new labels to fix it.

## Decision criteria

Compute log duration of the geometric neutral setting minus log duration of each other setting. Use mean absolute forecast error over non-neutral settings, then implementations in the given stratum, then devices. On each stratum compare variance probes with equal source weights and hardware weighting. Preserve device, implementation and strategy pairing by resampling whole descriptors 10,000 times with replacement within the seven original groups, at fixed observed counts, using the original generator and seed 825413. Report the difference, 95% percentile intervals, group results and range over omitted groups. Require the one-sided 98.75th percentile to be negative for each of the four comparisons. Bonferroni adjustment covers these four only. The singleton has no within-group variability. The related operators and device profiles do not constitute independent hardware replications.

Fixed probes and the cyclic reassignment within retained hardware groups are diagnostic. Report the top proposal's harm if it takes over 1.03 times the neutral duration. Mark nonpositive or nonfinite durations as failures, record affected profiles, exclude them from paired MAE and withhold every positive verdict in that case. Report descriptive MAE and changes on each of the five implementations as well, without testing additional hypotheses. A stratum-level result cannot establish a gain on each component.

## Secondary purchase test

Use the strongest equal-source forecast on each task as its common incumbent. Each strategy receives 16 lookups per profile. Five pay for the incumbents. Variance or fixed calibration costs six, leaving one local trial per task. Hardware or equal-source portfolios take two local trials per task, then spend the final slot where the next expected improvement is highest. Break ties by reservation order. Use the same greedy expected positive improvement over already covered source settings as the earlier study. Random search uses a deterministic hash permutation. The grid varies settings by farthest-first geometry. Both allocate the final third trial to the same hash-selected task.

A timing oracle accepts the fastest valid purchased setting at a ratio of at least 1.03 over that task's incumbent. A failed incumbent or rejected trial retains speed one and no admission. Charge all failed purchases. Report geometric mean across all five tasks and profiles, admissions out of 315, and the paired log-speed contrast and percentile interval versus direct hardware weighting. Additional rows give calibrated methods the same 11 local trials plus calibration for 22 lookups. No method can deploy code, measure GPU allocation or establish generated-kernel coverage from these repeated table reads. The entire replay uses zero model calls.

## Replay

The original operator study requires Python 3.12 and NumPy 2.3.5 for the reference numerical environment. Use `python3 -B -m unseen.study check` and `python3 -B -m unseen.study report --out scratch/unseen` to reconstruct the issued forecasts and re-evaluate every decision. Add `--raw /path/to/database.json.gz` to verify the extraction. The one-shot `issue` and `open` commands are for the recorded access sequence and refuse to overwrite an existing stage. See the [history](../docs/holdouts.md).
