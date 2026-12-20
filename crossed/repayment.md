# Will the same application still recover the search bill?

This diagnostic follows the [fixed comparison](design.md) and the
[repeat design](diagnostics.md). All underlying search profiles are open.
We specified this readout before producing the 15 additional timing panels.
The other eight panels already existed. This is a secondary analysis.

Keep the original serial application with shape 512 by 1024. Its GEMM has
inner dimension 128 and always uses the faster incumbent. The next three
stages are AXPBY, bias plus ReLU and a SiLU gate. Each of the three uses
its nominated schedule only when the two final gates admit it. Otherwise
use the faster incumbent. Use the original simulator's nominal stage times
for execution on the graph. Selection noise affects admissions and the
search bill. It does not perturb graph durations a second time.

## Measurements

Use the existing cap-16 candidates and all four metered competitors on
each of the 23 draws. Recover the original graph, including the identity
of the selected program for each stage. Check its times and payments
against the search report before reading the repetitions. Then use both
timing associations with all 2,048 repetitions separately. Keep the
cohort-wide comparator fixed, with no new rankings.

* For each policy, enumerate the at most eight possible graph selections.
  Weight each by the product of the existing two-build gate probabilities
  and complementary probabilities for rejected stages. This assumes the
  simulator's independent streams across distinct tasks. Report the
  conditional probability of any positive recurring gain alongside the
  empirical frequency. The two timing associations may correlate outcomes
  across policies. They have the same law for each policy considered alone.
* Charge the full suite worker bill of that repetition including
  preparations, failed trials and all confirmation launches. Price a
  source archive as available or shared by 1, 10 and 100 uses. Model tokens
  remain a separate axis in joint comparisons. There is no currency conversion.
* The threshold in graph invocations is the ceiling of the ratio of
  up-front cost in microseconds to positive recurring savings in microseconds.
  Use integer arithmetic on
  the exact ratios of the recorded charge and saving before rounding the
  call count. Put zero or negative savings at infinity. Report inverse empirical CDF
  quantiles at 2.5%, 50% and 97.5% with infinities retained. Count repayments
  by 1 million, 100 million, 1 billion and 10 billion calls.
* On the same draw and repetition, count how often the candidate both
  satisfies the original four-coordinate test against the fixed agent
  and recovers the search cost by each call count. Check the marginal
  and cold joint counts against the independent timing analysis.

Produce both draw-level and equally draw-weighted summaries. A null
quantile denotes no finite threshold at that percentile. Preserve the
number of repetitions and draws behind every rate. The ranges are
conditional simulated variation. The draws represent four profiles at
fixed weights. No independence across profiles, empirical graph noise,
new timing charges, production saving or physical allocation is inferred.

## Reproduction

Run the following after the fixed comparison and the two timing views
are present. Add `--out scratch/repayment` for a fresh directory. The
default checks the released results.

```sh
python3 -B -m crossed.repayment
```
