# How much error in the probes can change the comparison?

The [timing archive](../portability/design.md) has one retained duration per configuration. It gives no estimate of the measurement uncertainty in a new probe. This post hoc calculation asks how the frozen ridge predictor responds to specified perturbations, without assuming a noise distribution. It applies to the mean forecast error. It leaves the published purchase orders, hypotheses and results intact.

## Error model

Keep source durations, profile descriptors, task labels and all uncalibrated predictions fixed. For each device independently, multiply each of the six calibration times by any number between `1/f` and `f`. At `f = 1.10` each reading may rise by 10% or fall by about 9.1%. All configurations and tasks on that device see the same six altered readings. Each reported stratum has its own maximization.

The two calibration operators are copy and AXPY in that order. For each, buy one reference and two alternatives. Convert log times to two contrasts by subtracting each alternative from the reference. A common scaling of an entire operator cancels. For a timing perturbation vector `e` on the log scale, the forecast changes by `eᵀ Rᵀ B`, with `R` forming the four contrasts and `B` the fixed weighted ridge coefficients. The maximum over a box of six log errors is attainable at a vertex. Each interior point is a convex combination of vertices, and the weighted sum of absolute errors is convex. Evaluate every vertex, maximize the resulting average error for each profile, then average over profiles. Choosing a separate vertex per setting would exaggerate the effect of a measurement error.

At a factor of 1.10 the reduction bound rises to 0.21824, above the equal-source control at 0.21501 and below the hardware control at 0.22094. The original two regimes remain below both controls at that factor.

The [implementation](../scripts/precision.py) checks the unrounded predictor against the previously issued forecasts, allows 2 × 10⁻¹⁰ of absolute loss for numerical differences and searches nested perturbation sets. It compares the bound with the lower mean error of the hardware and equal-source predictors. The following factors bracket the first crossing in each population.

| Prediction population | Lower worst-case error through | First adverse factor on the grid |
|---|---:|---:|
| Familiar | 1.165390 | 1.165391 |
| Source timings withheld | 1.137919 | 1.137920 |
| Two new reduction stages | 1.087130 | 1.087131 |
| Three related implementations | Already worse | 1.000000 |

Digits show numerical search resolution. They do not indicate timing precision. This is a bound conditional on the exact archived profiles and labels, with no sampling confidence claim. It says nothing about robustness of the selected winner, budgeted portfolio, GPU speed or the direction of a real timing error.

## Reproduction

Use Python 3.12 with NumPy 2.3.5. Both scripts operate on the existing records. The calibration forecasts use no language-model calls.

```sh
python3 -B scripts/precision.py --out scratch/precision
python3 -B scripts/precision_check.py --out scratch/precision/readback.json
```

The [sensitivity curves](../results/precision/calibration.json) include worst-case errors at eight fixed factors. The [witness rows](../results/precision/witnesses.csv) encode a perturbation for each profile. The six bits follow the purchase order in the [saved probe plans](../traces/portability/training.json). One multiplies a duration by the indicated factor and zero divides it. The related-operator rows use 1.05 as a diagnostic because there was no initial advantage to remove.

The [independent replay](../scripts/precision_check.py) directly varies the six times and calls the original estimators at all 64 vertices for each profile. It recomputes the actual target errors with the original rounding and checks agreement at the bracket endpoints and the additional 1.05 diagnostic. See the [readback](../results/precision/readback.json).
