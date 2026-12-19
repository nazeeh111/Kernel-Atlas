# When a trial costs more than a probe

A lookup cap treats a quick copy and a long matrix multiplication equally. We repriced the settings that each policy actually bought in the two CLBlast studies. The treatment is post hoc. It changes no forecast, order, stopping decision, admission or timing.

At 24 lookups the variance probes were usually cheap. On 63 of 65 profiles in each information regime, their six recorded durations summed to less than the six local trials they displaced. Most of that price advantage did not convert into both higher speed and more accepted settings. The table below uses weak inequalities for matching.

| Source information | Median probe price ÷ direct price | Profiles with a lower price | At most half price | Also matched speed and admissions |
|---|---:|---:|---:|---:|
| Familiar operators | 0.799 | 60/65 | 3/65 | 1/65 |
| Source timings withheld | 0.817 | 53/65 | 3/65 | 1/65 |

The [profile rows](../results/diagnostics/duration.csv) cover 453 comparisons. The [summary](../results/diagnostics/duration.json) includes 12, 24 and 48 readings under each source condition and 16 on the five additional implementations. At 48 with source times withheld, the median price ratio rose to 1.056 even though the probes remained cheaper than the displaced trials on 63 profiles. The two portfolios also tried different local settings.

## What is priced

The [tuner](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/tuning/tuning.cpp) writes a duration score in milliseconds. The [archive merger](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/scripts/database/database/db.py) can retain the faster of duplicate reports. The historical entries do not establish a common tool version, run count or environment. We assume comparability of durations within a profile for this calculation. We use exact integer ticks of 0.001 database time units. No physical billing data accompany them.

For a given profile, charge each method once for each incumbent and every setting in its published purchase list. Charge the calibrated portfolio for its six observations, even if an observation was also used in another comparison. Charge the direct portfolio for its longer trial prefixes. In the additional panel this includes one second trial per implementation and a third on the implementation specified in the purchase order. Each reduction stage is a separate query. The stages cannot be combined into a runnable pipeline by adding their prices.

Write \(P\) and \(D\) for the cost with and without probes, \(n\) for the common cap and \(c\) for a constant overhead added to each purchase. The condition for halving this hypothetical price is

$$
2(P+nc)\le D+nc \quad\Longleftrightarrow\quad nc\le D-2P .
$$

A negative right side rules out halving the price for all nonnegative overheads. Otherwise the last affordable whole tick is the floor of \((D-2P)/n\). An empty `max_extra_ticks_per_read_for_half` in the CSV means that even zero overhead fails. The [interactive report](measurements.html) varies overhead as a fraction of the mean incumbent duration on each profile. This changes no nominee or score. A real compiler can have strongly variant-dependent costs. Neither elapsed search time nor GPU allocation can be inferred from these sums. Both strategies made zero model calls.

## Two instructive cases at 24 lookups

| Regime and profile | Direct ticks | With probes | Matrix product share of direct | Last affordable overhead per lookup |
|---|---:|---:|---:|---:|
| Familiar · Intel Ivy Bridge `63c0828a53ee` | 764,163 | 306,357 | 96.4% | 6,310 ticks |
| Withheld · Mali-G610 `f108d77c7073` | 674,362 | 331,293 | 89.8% | 490 ticks |

These were the two profiles meeting the half-price and both quality conditions at zero overhead. Their calibrated-to-direct speed ratios were 1.1756 and 1.0098, with admission differences of +1 and 0. On the second profile just 491 ticks of common overhead per lookup removes the half-price result. Neither case survives overhead set to one mean incumbent duration. The [second reading](../results/diagnostics/duration-readback.json) gives the individual charges by implementation. The large matrix product is the 1,024-cubed task. The smaller direct matrix product is a different task.

## Reproduce

```sh
python3 -B scripts/duration_cost.py --out scratch/duration
diff results/diagnostics/duration.csv scratch/duration/duration.csv
diff results/diagnostics/duration.json scratch/duration/duration.json
python3 -B scripts/duration_readback.py --raw "$CLBLAST" \
  --table scratch/duration/duration.csv --out scratch/duration/readback.json
diff results/diagnostics/duration-readback.json scratch/duration/readback.json
```

The [first reader](../scripts/duration_cost.py) reconstructs the orders from the issued forecasts. It checks the gates, selections and per-device speed ratios against the decisions and paired outcomes. The [second reader](../scripts/duration_readback.py) uses the explorer's ordered trials and the [pinned original object](reproduction.md). It re-reads the settings by section, operator and parameter key. In total 7,579 distinct readings account for 23,856 charges, including shared prefixes. These repeated charges describe alternative experiments on the same data.
