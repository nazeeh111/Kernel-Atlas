# Choose measurements with a real GPU timing archive

This command turns a new hardware description and a log of purchased timings into an ordered set of [CLBlast](../portability/design.md) configurations to measure. It needs NumPy. It never loads the historical score tables. It can suggest an independent rebuild but cannot install code. Use the [CUDA optimizer](runtime.md) for generated FP32 kernels.

## Try the six-probe path

The [example request](../examples/portability.json) contains the six archived calibration purchases for the AMD FirePro W8100 profile, identifier `5a28e7c15f77`. The planner reads only the supplied purchases, source tables and frozen parameters. This diagnostic forces the variance probes so the update is visible.

```sh
python3 scripts/portable_plan.py --request examples/portability.json --out scratch/proposals.json
```

The result has 18 pending measurements. Six compare against the starting configurations and twelve test alternatives. To see the first step on the same device, remove the observations from a copy of the request. The next six entries will be the copy and AXPY probes.

## Start a new request

```json
{
  "device": {"vendor": "AMD", "cu": 40, "mhz": 824},
  "regime": "familiar",
  "strategy": "selective",
  "budget": 24,
  "observations": []
}
```

- Use the reported compute-unit count and core clock in MHz. A clock of 1 is the archive's missing-clock marker. The planner uses nominal descriptors, so cross-vendor counts need care.
- `familiar` uses the eight source tables. `withheld` omits all source timings for the six scored tasks from estimation and uses their geometry. The original device support and task definitions remain fixed.
- `selective` weights prior leave-one-architecture-group-out changes in suite speed and admission count. The gate is trained at 24 lookups and applies its choice at 12, 24 and 48. In this example the gate selects direct search. `hardware` forces direct search, `fixed` buys reference and hash-selected calibrations, and `probes` buys reference and conditional-variance calibrations.
- `next` contains an ordered queue for the current phase. Each entry binds the request, phase and setting to a ticket and gives the kernel, original arguments and named tuning parameters. An unsupported setting is a failed measurement. Each measurement, including the reference, costs one lookup.
- Append any completed prefix to `observations`, preserving the original request fields. Each entry must supply the returned `ticket` string and either a positive `duration` or `"failed": true`. Keep units identical within each operator. Run the command again. It rejects unexpected tickets, duplicates, extra results, nonfinite times and cross-request changes. A failed calibration consumes its slot. After all six it uses the hardware prior without refunding their cost.
- On completion `results` contains the screen ratio for each operator and the next action. The fastest valid purchased configuration must reach a ratio of 1.03 against a valid starting measurement to merit independent testing. Missing references and rejected trials keep the original. These single readings provide no synchronized confirmation, executable identity or GPU-hours.

## Check the implementation

```sh
python3 scripts/check_plan.py --example scratch/example.json --out scratch/planner.json
diff examples/portability.json scratch/example.json
diff results/diagnostics/planner.json scratch/planner.json
```

The separate replay driver supplies only the requested entries. It checks each configuration against the proposal issued before scoring, then checks the resulting selection, action, price and ratio against the original decisions. This covers 65 profiles, two regimes, four routes and three caps, giving [1,560 requests and 9,360 task decisions](../results/diagnostics/planner.json). The logical ticket count includes repeated use of stored entries.
