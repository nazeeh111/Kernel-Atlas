# Enforcing a hard limit in the simulator

The earlier [equal-spending analysis](spending.md) asks which stored
checkpoint fits. Here we interrupt the fixed policy during execution. A
controller with no knowledge of the future can recover a complete older
checkpoint, yet it must still pay for what it did after that checkpoint.
This is a separate retrospective diagnostic on the 23 public profiles
and seed pairs. It changes no primary price, training, optimizer setting,
gate, timing, or endpoint. The experiment assumes instantaneous cancellation
by a simulator. This assumption excludes physical use.

## Execution contract

* Use the same source archive, plan, task order, trial sequence, code
  generator, and three sets of independent confirmations. The worker
  ceiling is an integer number of nanoseconds. There are no model calls.
* The archive charge is known in advance. Use zero for an available
  archive and its full price divided by the number of deployments when
  sharing construction. Block the search before doing any work if this
  fixed charge alone exceeds the ceiling. Do not bill an archive that
  was never purchased. Always report the required price.
* Reserve the remaining worker time for each operation, in serial order.
  Respect the frozen cumulative per-task limits of 32, 64 and 128 seconds
  at caps 4, 8 and 16. Setup counts toward the first limit. Use the smaller
  of the global and per-task balances. The source price is a suite cost.
  Pay for the 48 reference builds in task order, vendor before compiled.
  Then run discovery in acquisition order through cap 4, independently
  check each offer in task order, and commit the checkpoint. Continue
  through 8 and 16 in that order. Generate each prefix using only earlier
  discovery observations and setup prices. Reuse saved observations
  during reconstruction without a second charge. Neither gate decisions
  nor their prices affect what discovery buys.
* The simulator privately computes the duration of a newly requested
  operation. Each discovery operation includes the compile, even on
  failure, and its measurements if successful. One confirmation operation
  includes both independent rebuilds, both gates and the score block.
  Round each positive duration **up** to the next integer nanosecond if
  needed, using its exact stored binary value. Round reference limits down.
* If an operation runs past the limit, interrupt it at the limit. Charge
  all time up to interruption, reveal no observation, discard every
  uncommitted decision and stop. If the worker balance is already zero,
  issue no further operation. Disallow execution of a new purchase after
  either stop. If the final required operation fits exactly, complete the
  corresponding checkpoint. Never roll back charges.
* Return the latest fully confirmed prefix or the all-incumbent suite if
  there is none. A completed prefix always counts all 24 tasks. Keep
  the real implementation. No GPU is used or billed by this simulator.

## Comparisons and checks

Run the available archive at the existing 283-second planning target.
Then give the policy half of the worker time and at most half the tokens
of the cohort-wide fastest fixed agent at 16 on each draw. Use the same
single reference as in the [paired study](design.md) and all four archive
prices. Pass only the ceiling and archive convention into the optimizer.
The reference is a previously completed simulation. Use all 23 draws,
keeping the per-draw reference and the chosen price fixed throughout.
No search sees any agent's proposals, effects or quality.

Reconcile each completed operation by identity, order, raw event digest
and fee with a separate reader of the original untruncated trajectory.
Check that an interruption is at the first unaffordable operation and
the last complete checkpoint and suite decisions match. Verify the two
available-archive series against the affordable saved-prefix calculation.
Report any discrepancy. Refuse a repayment or success claim based on
charging only a returned checkpoint. Report the number of stops, the
failed and cancelled work, total charge, cost beyond the returned
checkpoint, speed, admissions and same-point joint passes. A fallback
that cost no work is still a fallback.

The diagnostic assumes no cancellation latency, no minimum billing unit
beyond the modeled nanosecond, and an atomic return from a completed
simulated operation. It does not price a GPU scheduler or inference service.
Report these additional simulations separately from both the full primary
study and the timing repeats. No hours or tokens are refunded on any of them.
