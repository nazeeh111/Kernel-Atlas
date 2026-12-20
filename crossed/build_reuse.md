# What if a source is compiled once?

This diagnostic follows inspection of the completed [worker ledger](../results/crossed-costs). It asks whether the half-time test depends on repeatedly charging for builds of the same program. This is a sensitivity of the saved receipts. It does not change a search, its allocation, a verification gate or a reported result.

Compare the budgeted policy with the fastest fixed metered policy, portfolio. Hold both at 16 on each of the same 23 draws, with the source archive on hand. Keep the same 552 task decisions per policy, reference preparation, failures, launches, separate confirmation builds, score blocks and token charges. Treat all failed discovery builds as paid even if an earlier build of that source succeeded. Neither populate a cache with failures nor refund one. Do not recycle any freed budget.

The CUDA source takes its shape and stride as arguments. Within each policy and draw, group successful discovery requests by the SHA-256 of the complete emitted source. Try two sharing rules.

* **Per worker** keeps separate caches for different worker IDs. The portfolio has four worker IDs and transfer has one.
* **Shared** deduplicates across workers in a single policy. No policy can draw on the other's builds or on a previous draw.

Reconstruct serial submission order from the recorded allocation sequence for transfer and the family, checkpoint, task and within-task loops for the portfolio. Charge the first success in full. Let a common fraction of each later successful build charge be avoidable, from zero to one. Full reuse assumes no extra lookup, storage, waiting or invalidation cost. The simulator assigns costs and failures by task. This experiment changes only the bill and does not model new outcomes or claim that a compiler can realize these discounts.

If G is the original worker bill and D sums the eligible repeat charges, the adjusted bill is G − hD. For the fixed pair A and B, the worker condition is

    G_B − 2 G_A ≥ h (D_B − 2 D_A).

Solve for the largest admissible fraction in [0, 1] at the aggregate point, using exact ratios of the stored binary prices. Compute the same result separately by draw. Report the unchanged quality and token decisions, the worker ratio and the number of joint passes at zero, half and full discount. For the full discount, also bound the effect of build order by retaining the cheapest or dearest successful build for each key in its first successful checkpoint. These are outer bounds. Different orderings need not be attainable together. Respect checkpoints in both bounds.

The original worker hours and token counts remain charged. The sensitivity creates no additional model requests or GPU allocations.

## Findings

The original comparison charges every discovery compile. Both policies make fewer payments under reuse. The portfolio benefits more because it repeatedly tries the same code on different shapes. The table gives modeled mean worker-seconds per suite, the ratio of means and the number of joint passes on 23 draws. Each charged attempt retains its original launch time.

| Discovery build reuse | Transfer | Portfolio | Ratio | Half time | All four |
|---|---:|---:|---:|---:|---:|
| None | 277.66 | 642.72 | 0.4320 | 23 | 16 |
| Half of repeats per worker | 242.98 | 514.51 | 0.4723 | 22 | 15 |
| All repeats per worker | 208.29 | 386.31 | 0.5392 | 3 | 2 |
| Half of repeats shared | 242.98 | 477.84 | 0.5085 | 8 | 6 |
| All repeats shared | 208.29 | 312.95 | 0.6656 | 0 | 0 |

Transfer had 1,164 eligible repeats in either case. The portfolio had 4,437 per-worker repeats and 5,712 with sharing. The 539 failed discoveries across both policies cost 688.14 modeled seconds. All remained charged. The unchanged independent confirmation builds also remained charged.

The aggregate half-time condition held up to 74.27% of repeated cost avoided per worker and 45.75% with sharing, rounded to two decimal places. At a half discount per worker, sharing the source archive across at least 101 deployments would satisfy the aggregate worker condition. The original price required 33. At a half discount with a shared build cache no finite number suffices.

With full sharing, even the lower bound on the aggregate ratio across the build orders considered was 0.5118. The upper bound was 0.8799. The corresponding bounds for separate worker caches were 0.4338 and 0.6796. The bounds are deterministic under the pricing assumptions. They do not represent sampling uncertainty. The calculation cannot estimate savings on hardware or predict which programs a cache-aware search would buy.

## Reproduce the sensitivity

From a checkout run the following standard-library commands. The first recomputes all baseline and discounted charges and compares the issued tables. The second also evaluates a chosen discount. The third writes a fresh copy.

```sh
python3 -BS -m crossed.build_reuse
python3 -BS -m crossed.build_reuse --discount 1/2
python3 -BS -m crossed.build_reuse --out scratch/build-reuse
```

The [aggregate summary](../results/build-reuse/summary.json) reports both policies at each sharing rule. In the [per-draw charges](../results/build-reuse/charges.csv), `repeat_s` is the entire eligible cost and `min_repeat_s` and `max_repeat_s` bound it across orders. The [paired rows](../results/build-reuse/pairs.csv) give full-discount outcomes and the exact rational boundary of the original worker test. A blank minimum archive use count means that no positive finite count can satisfy the time condition. The appended path digest binds submission order, task, schedule, worker, checkpoint, failure, build charge and emitted source identity.

For the input evidence, see the [original stage prices](../results/crossed-costs/stages.csv), [transfer path](../challenge/evaluate.py), [portfolio loop](../atlas/search.py) and [CUDA template](../kernels/lane.cuh).
