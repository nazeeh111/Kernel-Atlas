# Terminal simulation on two Blackwell profiles

## Question and endpoint

Can a transfer policy afford enough local exploration if it measures the tasks being optimized, uses paired discovery ratios, and reserves part of the search budget for confirmation? This follow-up responds to missed admissions and unstable rankings on earlier profiles. The [reservation](reservation.json) specifies the exposure history and draw rule. All simulation results remain conditional on the same scenario model. Neither outcome of this test can change the registered H100 or RTX 4090 comparison. This is the last profile test in the study.

* Use four deterministic seeds on each of two new Blackwell descriptors. B200 approximates the per-GPU rates by dividing the [HGX FP32 rate](https://www.nvidia.com/en-us/data-center/hgx/) and [DGX HBM bandwidth](https://www.nvidia.com/en-us/data-center/dgx-b200/) by eight. RTX PRO 6000 is the [Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/). Use the source archive, compiler language, workloads, jitter, failure model and reference kernels of the original study. No Blackwell observation enters training.
* Compare the new policy **at 16** with minimal prompting, portfolio, evolution and the upstream population adapter, each **at 16**. All four conditions must hold against the same agent in a comparison. Require suite speed and admission fraction at least equal to the comparator, with both modeled worker-seconds and model tokens at most half its corresponding values. Use zero quality margins. A uniform success requires passing every named agent on all eight draws. A failed or incomplete study cannot support this conclusion. The primary test assumes the source archive is on hand. Repeat the four comparisons charging source construction and report preparation separately.
* Retain all three checkpoints, the 13 original policies, the two independently imported strategies and the earlier pooled allocation. Display matched-cap alternatives and the full non-dominated set. A zero-token comparison uses the literal inequality. Its percentage saving is undefined. Missing gates, failed compilation or rejection keep the incumbent. A fallback contributes one to speed and zero to generated admissions. A row cannot activate a physical GPU replacement.

## Budgeted policy

The learner receives the existing source prior, the requested tasks, the total cost of preparing both reference kernels, the mean source compilation time and a callback that purchases one observation. There are no auxiliary shape probes or model queries. In descending order of size each task first gets one measurement, even if the source estimate is poor. Any successful measurement can update the residual process of another shape of that operator. Failed trials consume their full charge. We count the initial purchase as reuse when that schedule previously achieved a discovery ratio of at least 1.05 on a sibling shape. A further purchase on a task is a retune.

For each discovery triplet take the log ratio of each reference latency to the candidate. Average the seven log ratios separately for the two references, then retain the smaller mean. This suppresses common multiplicative noise. Deduct from the posterior mean a penalty for consecutive outputs within a thread of 0.08 times the base-two logarithm of the width, as in the preceding allocation. Also deduct a weighted source regret. For each source shape on each device, the regret is the difference between the best log gain and the schedule's log gain, capped at 0.5. Use its median for the same family, falling back to workload class. This ranking term distinguishes configurations that consistently trail their peers even when absolute gains are task-dependent.

Rank proposals by the preceding pooled expected-improvement function with its threshold set to 1.05. Stop when the largest utility is below 0.00025 or the available capacity is exhausted. A schedule is offered for confirmation only if its discovery estimate exceeds 1.02. These are decision thresholds. All offered schedules face the same independent 1.03 speed gate and disjoint score blocks as the other methods.

The worker allowance is a forecast. Let \(I\) be the actual price through the initial observations including all setup, \(D\) the current cumulative setup and discovery price, and \(b\) mean source build time. Let \(L\) be the number of offers at past checkpoints, \(H\) the number that would be offered now, and \(R\) the number of checkpoints remaining including the current one. Reserve \(2b(L+RH)\) for confirmations. Before another purchase require

\[
 D+b\ \leq\ I+q\max(0,T-I-2b(L+RH)).
\]

Here \(q\) is 0.36, 0.68 or 1 at the three checkpoints and \(T\) is the planning allowance. This rule sees no gate data. Realized costs may exceed the projection. Bill every reference, attempt and independent confirmation using its actual simulated charge. Enforce the original per-task and suite caps. The first task can depend on the whole allocation, so charge the entire discovery prefix, earlier confirmations and the first task's current confirmation to time-to-first-result.

## Choice before target access

Cross allowances 255 and 283 seconds with rank weights 0, 0.35 and 0.75 on the same three W6600 development seeds as the preceding design. Rank eligible settings by mean log suite speed plus admission fraction at 16. Require peak worker time at most 300 seconds. Break ties by lower mean cost, then smaller allowance, then lower weight. If none qualifies, minimize peak time. Save all 18 trajectories and re-execute them when sealing the design. Charge this selection separately and show the one-off source price.

## Confirmation and analysis

Before reporting, regenerate each decision, including the imported algorithms, using the recorded inference results. Bind every receipt to the prompt, sample count, model and engine. Charge every logical invocation including cache hits. Separately report distinct physical model calls and inference wall time. Reserve interrupted or failed work explicitly if it occurs.

Once decisions are fixed, extend each new policy's local discovery prefix to 16 unique trials per task with a within-task GP upper confidence rule. Use only its discovery observations and source prior. Repeat the same nomination rule, gate and score. Show net speed change and both newly admitted and lost tasks. Account separately for the extra trials, failures and repeated confirmations. Classify a valid reuse as harmful when its latent simulated duration exceeds the faster incumbent by more than 3%. Report failures separately.

Rebuild the union of offers at each checkpoint including the continuation at 16, checking every distinct offered task and schedule within that checkpoint. Use fresh device-IR test seeds 317901, 318301 and 319101, plus the same offsets for full-size and PTX cases as the preceding study. Check actual gate and score arithmetic, fallback identity, all proposed programs, the entire task list and all cost totals before reporting.

Use 2,000 paired bootstrap resamples of operator families within a draw for the registered comparisons. Also resample whole paired draws descriptively overall and by profile. Family intervals condition on a realized search. Draw intervals are sensitive to the mixture of the two scenario profiles. Report aggregate geometric speed, mean coverage, mean costs and joint flags at those means separately from the required per-draw conjunction. No interval estimates between-architecture performance on real devices.

## Report integrity

The execution journal starts with an empty private inference cache. The writer records each pending call before invoking the engine, including its context and cache status. A restart reconciles any pending event with its durable receipt. Keep an interrupted or failed start visible and reserve the whole prompt plus all three possible output tokens when exact counts are absent. If a start remains incompletely metered the study cannot claim uniform success. A logical replay charges the successful receipt in full even on a cache hit.

Check saved and regenerated point scores and impose exact agreement on the strict joint decisions and frontier memberships at the corresponding comparisons. A small scalar tolerance for mathematical functions cannot change a verdict. Compute the report from the regenerated traces. Separately check every additional discovery charge in the stopping diagnostic, both timing bounds, the independent score and the cumulative confirmation fee.
