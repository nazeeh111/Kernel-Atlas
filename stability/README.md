# Conditional repeatability of the final decision

A search result can change even if the optimizer chooses exactly the same programs. This analysis measures that risk on **23 previously opened simulations**. All timing and the worker cost of the final launches are synthetic. Independent host builds, compiler identities and host elapsed times are measured. This diagnostic cannot authorize a deployment.

[Prior release](https://github.com/nazeeh111/Kernel-Atlas/commit/35d0fee7ab8accfa19bf163fdeec8b7fd45fac63) · [Plan frozen before these timing draws](https://github.com/nazeeh111/Kernel-Atlas/commit/c9da685ae186d92f7a8430319e7df9cd62f790ca) · [Analysis rules](design.md) · [Result](../results/stability/summary.json) · [Independent audit](../results/stability/readback.json)

## What changed when the programs were timed again?

The [original matched comparison](../results/diagnostics/matched-agents.csv) had three warm passes. Two tied the reference on speed. Under separate timing and reselection, the three passed 633, 1,946 and 704 times out of 2,048. The strongest observed rate was 95.02% but its adjusted lower limit was 93.26%. None reached the required 1,977 passes in every view. The mean number of passes across all 23 draws fell from 3.35 under shared timing to 2.33 under separate timing when the reference was reselected.

In a future comparison, distinguish identical code evaluated once from independent remeasurement. Report both effects when claiming repeatability. For these searches, reducing work before the final launches is more promising than retiming the same submissions. Even if every final duration could double or halve, 16 warm worker-budget misses against the original leaders would remain. Fourteen would miss against any eligible leader. This conclusion depends on the frozen prices and proposals. A new target, search policy or compilation cost needs a fresh comparison.

## Inspect one decision

1. Download [the explorer](../docs/explorer.html), open it locally, select **Rechecks** and choose a previous win. The frequency bars count repetitions that meet speed, admissions and both cost requirements together.
2. Change the **timing** assumption. Under shared timing two policies running the same kernel on the same task use the same result. Under separate timing each policy gets its own measurements. Each policy is charged in full.
3. Hold the original agent fixed, then reselect the fastest at each repetition. Changing this control can change all four thresholds. A failed gate means speed 1 and zero generated credit for that task. All 24 tasks still contribute to speed.
4. Inspect the original pair on the frontier. The historical decision and each repeatability distribution answer different questions. A 95% lower bound here concerns only the Monte Carlo pass probability for an already chosen search.

## Follow an offer back to its measurements

| Record | Contents |
|---|---|
| [Full set of operating points](../results/frontiers/points.csv) | For the 104 selected points, filter by the [matched draw and cap](../results/diagnostics/matched-agents.csv), available archive, transfer policy and each available prompted competitor. The full CSV also includes other caps, controls and prices. |
| [Compilation records](../traces/stability/builds) | Four starts, host and adapted device-IR results for two caps, emitted PTX, source and executable digests. Host binaries are excluded. |
| [Panel index](../traces/stability/panels/complete.json) | Digest of every compressed draw in the matched table's order. [Starts](../traces/stability/panels/starts.json) records execution attempts. |
| [953 offers](../results/stability/offers.csv) | Join on profile, seed, operator task identifier, code and owner. Identical submissions on a task in one draw share the original confirmation digest. Each owner has a separate repeat stream. |
| [92 comparisons](../results/stability/comparisons.csv) | Four views per draw. Each row keeps the reference selection rule, pass counts, speed-ratio interval, tie counts and adjusted one-sided lower bound. |

In each `draw-XX.json.gz`, `panel.offers[task + "/" + code].owners[policy]` contains the seed, all 103 triplets of repetition zero and a hexadecimal admission bitmap. Bit `j % 8` of byte `j // 8` records repetition `j`. `panel.series[mode][policy]` contains all 2,048 suite speeds, worker bills and 24-task admission masks. The order of mask bits is `stability.inputs.TASKS`. To keep the archive small, later triplets are represented by seeds and the exact generator version. The [independent reader](validate.py) can recreate and check every one.

## Check the issued results

Run from the repository root. The first three commands need only Python 3.11 or newer. The last needs NumPy 2.3.5 and also executes the stored PTX in the bounded interpreter. The published run used Python 3.12.16 on arm64. See [NumPy's stream compatibility policy](https://numpy.org/doc/2.3/reference/random/compatibility.html).

```sh
python3 -B -m stability.inputs --check-histories
python3 -B -m stability.validate
python3 -B -m stability.summary --out scratch/repeated-scores
python3 -B -m stability.validate --assembly --regenerate --out scratch/regenerated.json
```

The default reader checks every bitmap against the admission masks, the first complete measurement of every proposal, each aggregate comparison and the admission probability integral. Use `--regenerate` to check the individual worker times and scores beyond the first repetition. `scripts/artifact.py` additionally regenerates the public tables and interactive report.

## Repeat compilation and measurement from scratch

Use a new directory, a sanitizer-capable C++17 compiler, Clang's CUDA front end and an LLVM `llc` executable with NVPTX. The experiment used Apple Clang 21, LLVM 21.1.8 and the NumPy environment above. Set `LLC` to the executable path. These stages can take substantial CPU time.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
D=scratch/reconfirmation
python3 -B -m stability.rebuild --work "$D/work" --out "$D/builds" --llc "$LLC"
python3 -B -m stability.clock --work "$D/work" --builds "$D/builds" --out "$D/panels" --llc "$LLC"
python3 -B -m stability.summary --builds "$D/builds" --panels "$D/panels" --out "$D/report"
python3 -B -m stability.validate --traces "$D" --results "$D/report" \
  --out "$D/readback.json" --regenerate --assembly
```

After interruption inspect the appropriate `starts.json` and last completed file. For an unfinished rebuild or clock run, use the same arguments with `--resume` after the previous process exits. Retain the build directory until clock generation finishes. Expect local elapsed time, compiler artifacts and dependent digests to vary. The published [cost fields](../results/stability/summary.json) separate actual host time from modeled confirmation charges. Earlier search costs enter each comparison once. The same synthetic launches reused by several analyses incur only one additional experimental charge.

## Could the worker criterion change?

[This supplementary calculation](../scripts/worker_bounds.py) is a post hoc sensitivity check outside the locked procedure. Run `python3 -B scripts/worker_bounds.py --out scratch/worker-bounds`. It gives every terminal duration an independent factor in $[1/2,2]$, even when two offers share a clock. Compilation, failed attempts and earlier checkpoints stay fixed. Let $P$ be the worker bill excluding final launches and $M$ the sum of their nominal durations. Then

$$
P + M/2 \le G \le P + 2M.
$$

The [row-level report](../results/diagnostics/worker-bounds.csv) rounds each endpoint outward to nanoseconds with one additional microsecond of padding. It records the extremes of $G_R - 2G_A$ for every eligible reference and both archive prices. Negative upper endpoints rule out the worker condition across this entire interval. Nonnegative lower endpoints certify the worker condition alone. Tokens are compared exactly and separately. In [the summary](../results/diagnostics/worker-bounds.json), `any_leader` requires agreement for all eligible leaders. Mixed outcomes remain uncertain.

For scale, all simulated durations are within this interval whenever every standard normal shock has magnitude at most 10, since $20\sigma=0.30<\log 2$. Under the ideal Gaussian law, a union bound over all 804,118,528 variates gives an escape probability below $1.3\times10^{-14}$. This only concerns the chosen simulation law. A real change in search strategy, compilation, hardware utilization or queueing falls outside the bound.
