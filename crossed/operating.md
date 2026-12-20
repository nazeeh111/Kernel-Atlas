# Does the comparator need the full search budget?

This is a retrospective sensitivity analysis of the existing [matrix](design.md).
The aggregate cap-16 result and the original comparison were already known
when we specified it. This exercise changes no optimizer, measurement, trial
cap, reference bill or primary decision.

Keep the budgeted policy at cap 16. Give the comparator a choice of earlier
operating points without interpolating between them. A point is a named
policy and a single per-task cap throughout the cohort. It supplies the
suite speed, admissions, cumulative worker bill and cumulative model tokens
together. Compare the following pools.

1. The four metered agents at 16, to recover the main ranking.
2. The same four agents at 4, 8 and 16, giving twelve choices.
3. Also include scratch search, the scratch Gaussian process, ordered
   autotuning and Kernel Tuner multi-start search. Use the same three
   checkpoints, giving 24 choices. Methods using no tokens can meet a
   zero ceiling and receive no percentage token saving.

Rank each pool by geometric mean suite speed, then mean admissions, lower
mean worker time, the declared method order, and the earlier cap. Use
equal draw weights, then equal profile weights. Also count per-draw passes
against the fixed winning point and against a reference selected again
on each draw. Apply each of the four archive prices and report every
aggregate comparison without selecting a point on the basis of transfer
outcomes.

Use integer comparisons on the recorded binary values. A product of
suite speeds replaces the geometric mean for ranking. A weighted sum
replaces the average for each of the other three comparisons. In the
equal-profile analysis repeat each draw 1, 4, 3 or 3 times for H100,
RTX 4090, B200 or RTX PRO 6000 respectively, giving 12 entries per profile.
Repeated entries are weights only. Reconcile the four-agent cap-16
ranking and decisions with the primary report.

For the already-available archive, use the same 10,000 within-profile
bootstrap index samples as in the primary analysis. Score the **joint**
decision on each entire sample, keeping the winning policy and cap fixed
in one view and reselecting both together in the other. Save the sampled
indices, selected reference identities, all four decision bits for each
view and the counts. A bit is set for speed (1), admissions (2), half
time (4) or half tokens (8), so a joint pass has value 15. Include every
miss. These frequencies describe stability to changing the empirical draw
mix within profile. They are neither independent experiments nor confidence
that a physical transfer will work. There is no additional inference or
timing charge.
