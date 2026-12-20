# Reading a miss after the choices are fixed

These diagnostics use the existing [completion](design.md). All four profiles
were already public inputs to simulation. The new searches use the existing
optimizer. This analysis changes no primary decision, threshold, limit,
optimization setting or target. It adds no model prompts. A confirmation
repeat is conditional on the observed discovery history, including failed
trials. It cannot stand in for a new search or a physical measurement.

## Locating losses

On each draw compare the cap-16 choices with each of the four agents. Summarize
the fastest fixed agent under draw weighting, the fastest at each draw, and
all four separately. For every pair of outcomes preserve the original fallback
identities. Sum signed log-speed differences over all 552 task opportunities
for each reference rule. The exponential of their mean must recover the
paired suite ratio. Reconcile admission gains, losses and ties separately.

For a loss to an admitted reference program, determine whether the transfer
policy purchased that schedule. If it did, record whether it offered nothing,
offered another rejected program or admitted another program. A shared offer
must yield identical gate data. A reference fallback that beats an admitted
program is its own category. Also count how often the independent continuation
recovered the specific reference winner or matched its task score. These are
descriptive partitions. They do not identify gains from a hypothetical
oracle, changing the optimizer, or extending an arbitrary budget.

## Repeating the final gate

Follow the [earlier repeat protocol](../stability/design.md) at the common
cap of 16 with exactly five policies on each of the 23 draws. Reuse the
unchanged eight Blackwell panels by identity. For the other fifteen draws
use the original random stream rule, including the cap and owner in its
input, and the same 2,048 PCG64 repetitions. Keep the same task order and
the original compiler, search, prior confirmations and token prices.
Replace only the last gate and score launch times. In the shared analysis
the alphabetically first submitter supplies a common time block for
identical programs on the same task. In the separate analysis each submitter
keeps its own block. Each pays the full confirmation cost in either case.

Use the strongest cohort-wide fixed agent from the completed 23 draws as
one reference. In a second view choose the fastest of the four agents anew
on every draw and repetition. Break ties by admissions, worker time and the
[declared order](design.md). Use the same reference point on all four axes.
Report marginal and cold pass counts. For the four marginal views retain the
same one-sided binomial lower limit at tail 0.05 / 92, with repeatability
defined by a limit of at least 0.95 in all four views. The intervals quantify
Monte Carlo uncertainty conditional on the frozen histories and the observed
cohort winner. Keep these results separate from the prior analysis at mixed
caps. Do not combine the two studies as independent evidence.

Only start this additional retiming after the comparison is complete and
bound to the new checkpoint rebuilds. Record the source identity, every
stream seed, first block and admission bitmap, panel charges and issue log.
Recreate all series with an independent gate implementation and recheck all
prices before reporting. Charge each new draw of a duration once and report
the prior panels separately. Do not add diagnostic costs to the policy being
evaluated. No evaluation here can trigger deployment.
