# What can a first purchase predict about an untouched task?

This diagnostic concerns the [completed policy](design.md) and the same 23
already exposed simulation draws. It does not change an optimizer, search
trajectory, reference, margin or the original archival study. The exercise
is retrospective. The latent scenario labels were available to the authors.

## Prefix and estimators

Use each operator's four tasks in the order of the first 24 purchases by
the frozen budgeted policy. That order is descending output count with
ties resolved by the original task list. A task is never used to predict
itself. Keep the first (largest) task in each family as a pilot. Score
the remaining three, including failed and subsequently discarded tasks.
There are 18 prediction tasks per draw, 414 total, with 21 schedules each.
Here an unseen family is one with no source label. A pilot is still a
target measurement of that family.

For each of the four following predictors report the pre-measurement
mean log speed relative to the faster modeled reference.

1. Use the original source kernel regression with equal device weights.
2. Reweight source measurements by hardware descriptors.
3. Update the hardware prior with only the first purchase in the same
   family. This uses six local pilot attempts per draw across the suite.
4. At each task, update the same prior with the previous one, two or three
   first purchases for this operator. This is the live posterior mean in
   the transfer search before any purchase on the forecast task. Compare
   the recorded mean for its chosen schedule exactly. Acquisition also
   considers uncertainty and penalties, which are outside this prediction test.

A failed pilot costs the full amount and supplies no label. Bind prices,
success and paired log ratios to the original seven discovery triplets.
Retain all schedule predictions before revealing the scored labels. Use
a separate output for truth. Only earlier local purchases can update a
given prediction. The six pilot forecasts are fixed once and never see
another measurement. The fourth predictor explicitly uses more measurements
as the prefix grows. Account for reference setup on the six pilot tasks
and report the original batch preparation separately. Do not rebill a
purchase as a fresh search or claim a performance win from a prediction.

## Fixed contrasts

Use absolute error in log gain. Mean over valid schedules in a task, then
over all 18 tasks in a draw and finally over 23 draws. Report signed
differences for the one-pilot update relative to **each** unupdated prior,
both pooled and for familiar and source-unseen families. A descriptive
improvement over both requires both paired intervals to lie below zero.
Report all six operators, regardless of sign. Also give direction accuracy,
unbuildable first choices, conditional log regret on valid alternatives,
and the corresponding results for the online update. Select the first
maximum in schedule order on exact ties. A missing valid label for an
entire task withholds the estimate.

Use 10,000 paired resamples of whole draws, keeping profile counts fixed
as in the [comparison](design.md). Report marginal 95% percentile
intervals. They describe seeded simulator variation at the specified mix
and are unadjusted for multiple views. Keep all original forecast and
search outcomes unchanged. These checks cannot establish a GPU saving.
