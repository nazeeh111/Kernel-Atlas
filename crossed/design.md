# One fixed optimizer on all 23 open draws

This is a retrospective completion of the matrix at revision
`c056cfe0bb75429d9c2bfb9c7f3d552b00121f29`. All outcome panels were
already open. The original comparisons and their registered decisions stand.
There is no new holdout, tuning, schedule, device, or claim of deployment.
The simulations refer to descriptors. Physical Hopper and Volta observations
remain excluded. The public archive studies are separate evidence.

## What is missing

Keep all 342 existing trajectories. Use the 23 profile and seed pairs in
`stability.inputs.expected` and all 17 policies in `challenge.runs.MODES`.
Fill precisely these cells using the sealed simulators and policies.

| Profile | Draws | Additions | New trajectories |
| --- | ---: | --- | ---: |
| H100 | 12 | allocation and budgeted | 24 |
| H100 excluding the original seed | 11 | Kernel Tuner MLS and the OpenEvolve database adapter | 22 |
| RTX 4090 | 3 | budgeted | 3 |
| B200 and RTX PRO 6000 | 8 | none | 0 |

The fifteen pre-Blackwell draws are retrospective applications of the last
policy. Only the eight Blackwell draws were originally held out for it.
Preserve the 24 tasks, the six families in three classes, the 21 schedules
and the entire cost, timing and admission model. Compare the 4, 8 and 16
prefixes independently. Each is a per-task ceiling. The suite limits at
those checkpoints are 768, 1536 and 3072 modeled worker-seconds, and
1536, 3072 and 6144 logical tokens. Retain stopped prefixes as observed.
Rebuild every distinct submitted task and schedule at each checkpoint,
including rejected nominations and continuation offers at 16. Use fresh host
sanitizers and independent LLVM lowering with extra boundary cases.
Use test seeds 7,241,000 plus
10,000 times the cap, offset by 5,000 for LLVM and 9,000 more for PTX.
Failure to verify the full matrix
invalidates the comparison. The physical decision stays with the incumbent.

## Fixed tests

The candidate is always the W6600-selected budgeted policy at 16
(283 seconds of planned work, 0.35 ranking weight). Require at least the
reference suite speed and admission count with at most half its worker
time and half its tokens. Use full precision and zero comparison margins.
Each accepted speed divides the faster reference median by the generated
median on the score block. Each of two independent builds must first clear
the existing one-sided 1.03 gate against both references. Fallback contributes
one to the geometric mean across all 24 tasks and zero admissions.

* Compare separately with minimal, portfolio, evolution and the OpenEvolve
  adapter, each at 16. The original development choice is evolution.
  The primary comparison uses the archive on hand. A uniform success
  requires all 92 comparisons to pass at that price and complete metering.
  Repeat all comparisons at each finite archive price.
* Also identify one strongest fixed agent over the entire cohort at 16 by
  geometric mean speed, then mean admissions, then lower mean worker time,
  then the order just listed. Report the number of paired passes and the
  four tests at the aggregate point. Identify the fastest **per draw** by
  the same rule as a separate, hindsight benchmark. Keep all four coordinates
  of every comparator together. No retraining or test-time selection by the
  candidate is allowed. These are reproducible bounded strategies.
* Show a sensitivity including scratch, GP, autotune and Kernel Tuner MLS,
  the full 51-point frontier per draw, all matched-cap alternatives, and
  a stepwise comparison with the original mixed policies. Recover the
  matched 3/23 series (8 against 8 on H100 and RTX 4090, 16 against 16
  on Blackwell). Keep the registered H100 comparison of 8 against 16
  separate. Complete the agent pool at the original caps, then use the
  last policy at the original caps, then use 16 on both sides. This order is descriptive.
* Use equal draw weights. Rerank under equal profile weights as a sensitivity.
  For each weighting report its own winner. Quantify
  uncertainty with 10,000 paired resamples of whole draws within each fixed
  profile, preserving profile counts, with Python random seed 97241 and
  interpolated 2.5 and 97.5 percentiles. Report ratios of geometric mean
  speeds, differences in admission fractions and ratios of mean costs.
  Keep the cohort winner fixed in its conditional intervals and separately
  reselect that winner inside each resample. No population inference across
  hardware or independent replicates from checkpoints or tasks.

## Accounting and diagnostics

Charge both reference preparations, all workers, failures, probes, builds,
score blocks, and earlier confirmations in the prefix. Bill all logical
requests including repeated prompts with measured sampler totals including
EOS. The pinned CPU model has thinking disabled. Journal new starts from
an empty cache, bind them to prompts, count failures and reserve the prompt
plus the maximum three decoded tokens for unfinished uncached requests.
List realized inference separately from logical charges. A missing meter
or failed or interrupted start with incomplete usage blocks a uniform cost
claim even when elapsed time was recovered. Preserve the two historical
reserves in traces/recovery.json separately from logical comparisons.
Report the marginal and cold first-result costs
including prior feedback. Price one archive at 1, 10 and 100 deployments
and with the archive on hand. Report the least deployment count for the
half-time test and which other criteria still fail. Preserve the separate
development price. Count zero-token comparisons literally with no percentage
saving on a zero denominator.

After the decisions, use the original forced-continuation audit for all
23 budgeted runs. Reuse the original eight audits. Report its extra spend
separately, detrimental sibling transfers, lost and recovered admissions,
and score changes. Do not feed continuations back to the optimizer. Report
results by workload class and familiarity, and charge the existing application
mix with the full suite cost for payback. Failure to pay back is a result.
