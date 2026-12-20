# Kernel Atlas

Kernel Atlas chooses which GPU kernel settings to reuse, probe, retune or discard on an unfamiliar device. It combines a source performance model with a Gaussian process that learns from target measurements. It emits bounded FP32 CUDA programs. The [live optimizer](physical/runtime.py) returns the existing callable when it cannot verify the candidate.

**Physical decision — keep the existing implementation.** The optimizer can run locally in simulation. The reported worker times are modeled, and the application measurements are from the host. This environment provided no compatible development GPU or allocation meter.

[Paper](output/pdf/Kernel-Atlas.pdf) · [LaTeX source bundle](output/Kernel-Atlas-arXiv.tar.gz) · [Reproduction guide](docs/reproduction.md) · [Device inventory](physical/README.md) · [Kernel contract](kernels/README.md)

**Simulation result.** The fixed policy used 43.2% of the portfolio agent's modeled worker time and zero model tokens. Its small speed and coverage advantage [did not survive every comparison](#did-one-policy-meet-both-quality-targets-at-half-of-both-costs).

## Recompute the main comparison

These commands use only Python’s standard library. They combine the 9,384 task decisions with worker and model charges, reconstruct the fixed reference and check each exported CUDA file.

```sh
python3 -BS scripts/check_result.py
python3 -BS scripts/check_result.py --equal-profiles
python3 -BS scripts/check_result.py --uses 1
```

The first command gives each simulation draw the same weight and assumes an available archive. The second changes the mix. The third charges the entire archive. All three use the same checkpoint for cost and quality. For the [full audit](docs/reproduction.md), use `scripts/artifact.py`.

## Run the fixed optimizer

From the repository root, use Python 3.11 or newer. The following commands use only the standard library. They require neither GPU access nor model weights.

```sh
python3 -B -m crossed --out scratch/campaign
python3 -B -m crossed --verify scratch/campaign
python3 -B -m crossed.economics --campaign scratch/campaign --calls 500000000
python3 -B -m crossed.payback
```

The [budgeted policy](crossed/README.md) chooses among 21 schedules across 24 tasks. It writes every purchased observation, three checkpoint bills, all fallbacks and standalone CUDA candidates. On the original H100 simulation the 16-trial checkpoint made 97 attempts, including five failures, and admitted seven replacements. The remaining 17 tasks kept their existing implementation. The modeled suite speed was **1.03213×** at 292.54 worker-seconds with the archive available and zero model tokens.

To simulate a different descriptor, edit a copy of [this example](examples/ada-device.json). Bandwidth is in GB/s, single-precision throughput in TFLOP/s, and wave size in lanes. The following example reproduces an open RTX 4090 draw.

```sh
python3 -B -m crossed --device examples/ada-device.json --seed 1652843696 --out scratch/ada
```

To [run the emitted lane code on host arrays](docs/demo.md#run-on-your-own-arrays), use `python3 -B -m crossed.arrays --campaign scratch/campaign --out scratch/result.f32`. A C++17 compiler with sanitizers is required.

For [one independent build check](crossed/README.md#check-one-candidate), provide LLVM with NVPTX support. For a real device, use the [guarded callable](docs/runtime.md) or the [batch measurement interface](docs/batch.md). An offline score can never replace the callable.

### See a transfer, a retune and a fallback

In the [four-shape example](docs/demo.md#follow-one-schedule-across-four-shapes), Atlas carries a weighted-sum schedule to a strided input, changes it for a smaller input and keeps the incumbent on a third. Use `python3 -B -m crossed.economics --campaign shapes --task axpby-377x1031x1-s2` after creating the example campaign. The kernel-only calculation requires that one task repay the full search. Without `--task`, the command prices the separate four-stage application.

### Set a hard worker limit in simulation

```sh
python3 -B -m crossed.deadline --worker-ns 283000000000 --out scratch/capped
python3 -B -m crossed.deadline --verify scratch/capped
```

At 283 modeled seconds the simulator interrupts a SiLU confirmation on the original H100 draw. It returns the completed **eight-trial checkpoint**, with 7/24 admissions and 1.03187× suite speed. The worker bill includes 59.23 seconds after that checkpoint. An interrupted operation yields no label. With no complete checkpoint all 24 tasks keep their incumbent.

Use `--reference-ns` in place of `--worker-ns` to set the ceiling at half of a given comparator time. Add `--uses 1` to charge a fresh archive. The [simulation assumes instantaneous cancellation](crossed/deadline.md). The comparator flag supplies one price and cannot establish a performance gain or control a GPU scheduler.

## Inspect one task

The original policy can also inspect or emit one schedule at a time.

```sh
python3 -m atlas plan axpby 512 1024 --bandwidth 900 --fp32-tflops 31
python3 -m atlas simulate bias_relu 377 1031 --stride 2 --out scratch/example.json
python3 -m atlas emit bias_relu b256w4s > scratch/candidate.cu
python3 scripts/clean_check.py
```

The first command proposes a probe at `b128w4s` and keeps the incumbent. The next two simulate a search and write a standalone CUDA candidate. The last checks a transferred program and recomputes the application bills from archived measurements. Add `--full` to interpret the paired register-tile assembly too. To check the whole release offline, run `python3 scripts/artifact.py --out scratch/verification.json` with a fresh report filename.

- **One task.** Use [the runtime guide](docs/runtime.md) for measured feedback and the optional callable interface. The default CUDA ranking prior is simulated. A measured prior can be supplied separately.
- **A batch.** Run `python3 scripts/batch.py --request examples/batch-one.json --out scratch/batch` to [choose the next task and program](docs/batch.md) from a recorded observation. For a hard spending limit, run [the budget check](docs/budget.md) before issuing a program. Missing worker or token prices withhold the proposal.
- **Archived GPU data.** With NumPy, `python3 scripts/portable_plan.py --request examples/portability.json --out scratch/proposals.json` converts six actual calibration readings into [the next 18 configuration measurements](docs/portable-plan.md). These are CLBlast settings, separate from the CUDA generator.

## Did one policy meet both quality targets at half of both costs?

**At the aggregate point with an existing archive, yes in simulation.** On individual draws, Atlas passed 16 of 23 times against the strongest fixed metered agent. With a fresh archive it passed on none. The quality margins were small enough to change sign with a different mix of profiles.

| At 16 trials per task | Suite speed | Admitted out of 552 | Mean worker-seconds | Mean tokens |
|---|---:|---:|---:|---:|
| Kernel Atlas | 1.03552× | 156 | 277.66 | 0 |
| Portfolio agent | 1.03524× | 153 | 642.72 | 2,654.52 |
| Ordered autotuning | 1.03607× | 156 | 659.26 | 0 |

The [portfolio agent](docs/baselines.md) won among four metered search strategies, even when it could choose an earlier checkpoint. All four reference values come from that single point. The model strategies use recorded queries to a local model in a shared schedule space. Unrestricted coding agents are outside this comparison. The wider comparison including ordinary autotuning missed the speed target. When neither method spends tokens, there is no percentage token saving.

![The fixed policy met the speed threshold 16 times, admissions 22 times and each half-cost threshold on all 23 draws. Charging for a new source archive erased all joint passes.](docs/fixed-card.png)

- **Uncertainty.** The speed ratio to the portfolio was 1.00027 with a paired 95% interval of 0.99945–1.00115. The admission gain was 0.54 percentage points with an interval of −0.18 to 1.27. The worker ratio was 0.4320 with an interval of 0.4255–0.4387. Weighting the four profiles equally reduced the speed ratio to 0.99997.
- **First use.** A shared search delayed the first result to 253.06 modeled seconds, compared with 65.80 for the portfolio. Across the batch the corresponding costs were 11.57 and 26.78 seconds per task. At mean prices, source construction has to be shared across at least 33 deployments to meet the half-time limit. At 33 uses the joint target still holds on only seven individual draws.
- **Coverage.** The 396 fallbacks each contribute 1× to speed and count as zero admissions. Of 156 replacements, 80 came from source-unseen families, all on the SiLU gate. Neither compute family nor transpose had any admissions.
- **Early stopping.** Continuing to 16 trials on every task cost another 9,025.89 modeled worker-seconds and added one admission. Of 55 initial transfers between related shapes, five failed and eight were more than 3% slower than the faster reference.
- **Generalization.** The 23 draws share four device descriptions. Twelve represent the H100 profile. This [completed comparison](crossed/design.md) is retrospective. Only eight draws were originally held out for this policy. On each draw the same implementation and seed determine the simulated observations.

[Explore the 51 checkpoints per draw offline](docs/fixed.html) · [See all 4,692 priced points](results/crossed/points.csv) · [Find the winning or missed schedules](results/crossed/losses.csv) · [Inspect the 29 CUDA sources](examples/crossed) · [Recompute expenses](results/crossed-costs) · [Check agent selection](results/operating)

### Did a cheap target probe predict gains on unmeasured shapes?

The first purchase in each family lowered log-gain error on 414 other task instances by 7.4% relative to equal-weight source results and 5.0% relative to hardware-weighted results. The latter comparison hid a split. Error rose 1.4% on familiar operators and fell 9.8% on families with no source measurements. A better error score did not yield a better first choice among valid schedules. The mean log distance from the best choice rose from 0.0934 to 0.1091.

[Prediction design](crossed/prediction.md) · [Closed forecasts](traces/sibling-prediction) · [Errors and choices](results/sibling-prediction)

## Did calibration pay for itself on archived GPU measurements?

Download and open the [measurement explorer](docs/measurements.html) locally. Change the budget or hardware group, select a profile and inspect the decisions for each implementation. All three explorers are standalone HTML files and work offline.

We committed the procedure and forecasts before reading the scored durations on **65 historical GPU profiles**. Six probes on copy and AXPY improved forecasts for six other implementations. At 24 lookups, direct search could also test one more setting per task. It won on overall speed in both regimes.

| Information on source devices | Reduction in mean absolute log-gain error | Speed with probes | Speed with direct trials | Profiles with better forecasts but lower speed |
|---|---:|---:|---:|---:|
| Timings for familiar operators | 15.0% | 1.256× | 1.288× | 42 of 65 |
| Scored operator timings withheld | 2.8% | 1.490× | 1.599× | 47 of 65 |

The speed columns compare recorded choices with a common source-informed incumbent **within each row**. Selection and scoring use the same archived times. A lookup gives no independent timing, correctness or generated-coverage evidence.

The probes themselves were usually cheaper. When we [priced each lookup by its recorded duration](docs/duration.md), the median portfolio price fell by 20.1% and 18.3%, respectively. Only one profile per regime met both quality targets at half this price. At one mean incumbent duration of extra overhead per lookup, neither passed. Change the overhead in the explorer to inspect the cases.

In a [second test](unseen/design.md) we withheld five more implementations on every device, including sources. On 63 of the original profiles, probes reduced error by 11.8% for a new reduction family and increased it by 2.7% on three related implementations. The joint prediction test failed. At 16 lookups the calibrated search lost on all 63 profiles. Direct search included the calibrated method's proposed alternative on [312 of 315 tasks](results/diagnostics/trial-overlap.csv).

[Archive design](portability/design.md) · [Forecast results](results/portability/summary.json) · [Cost decomposition](results/attribution) · [Calibration sensitivity](docs/precision.md) · [Second test](results/unseen) · [Raw extractions](traces/portability) · [Access history](docs/holdouts.md)

## How did the earlier, changing policies compare?

![Equal trial caps on 23 simulated draws. Fourteen match speed, 21 match admissions, seven halve modeled worker time and all 23 halve tokens. Three pass jointly with an available archive. None pass from cold start.](docs/scorecard.png)

At **equal trial caps**, the selected transfer policies met all four thresholds against the fastest metered agent on [3 of 23 simulated draws](results/diagnostics/matched-agents.csv) with an existing archive and **0 of 23** charging for its construction. All three passes came from the final policy, which used no model calls. Two tied on speed. The third gained 0.185%. Worker time was the main constraint. Neither of the earlier policies halved it on a single matched draw.

These are retrospective comparisons of three successive policies. On 15 draws the selected cap was eight attempts per task and on eight it was sixteen. Giving every competitor 16 attempts produced seven joint point passes, including four at unequal caps. Letting each competitor choose its fastest checkpoint produced [five](results/diagnostics/checkpoints.json). Each test keeps the reference's speed, admissions, modeled worker time and tokens together. The study uses a bounded schedule language and cannot rank unrestricted coding agents on real hardware.

**Would those three wins repeat?** We [froze a new timing check](stability/design.md) on the 953 original submissions, including 392 that had failed. Each received 2,048 simulated confirmations. With identical submissions timed separately and the fastest agent selected again, the mean was **2.33 passes per 23 draws**. The original wins passed again 633, 1,946 and 704 times. None met the 1,977-pass requirement in all four comparisons. The strongest case reached 95.02% in this view, with an adjusted lower bound of 93.26%.

Allowing each final launch to take anywhere from half to twice its nominal time left [all 16 original worker-budget misses](results/diagnostics/worker-bounds.csv) unchanged. Fourteen still missed against every eligible agent. All 23 cold starts missed every agent’s worker limit. These calculations hold discovery and compilation costs fixed.

[All equal-cap controls](results/diagnostics/matched-all.csv) · [Comparator selection and uncertainty](results/diagnostics/checkpoints.csv) · [Reproduce the repeats](stability/README.md) · [All 92 comparisons](results/stability/comparisons.csv)

The [simulation explorer](docs/explorer.html) shows every point, accepted program, fallback and first-use price. Start with the fastest agent at the same trial cap. Switch to the original development reference, inspect the effect of remeasuring the same code, change archive reuse and application assumptions, or replay a premature stop.

| Original H100 simulation | Trial cap | Suite speed | Admissions | Modeled worker time | Model tokens |
|---|---:|---:|---:|---:|---:|
| Kernel Atlas | 8 | 1.03121× | 7/24 | 205.11 s | 240 |
| Portfolio, fastest at the same cap | 8 | 1.02156× | 6/24 | 355.12 s | 1,651 |
| Evolution, selected in development | 16 | 1.03055× | 7/24 | 648.07 s | 2,683 |
| Minimal prompt | 16 | 1.03139× | 7/24 | 638.73 s | 594 |
| Portfolio | 16 | 1.02959× | 7/24 | 658.19 s | 2,640 |
| Kernel Tuner multi-start | 16 | 1.03366× | 7/24 | 665.10 s | 0 |

All tasks contribute to geometric mean speed against the faster simulated vendor or compiled implementation. Fallback contributes 1× and zero generated coverage. Against the eight-trial portfolio the first draw missed only the worker limit. In the original eight-versus-sixteen comparison, the first draw passed against the development-selected reference at the point estimate, with a paired relative-speed interval of 0.9944–1.0078. It missed the minimal agent on speed. The first result cost 16.15 modeled seconds with the archive, 1,450.56 from cold start. The full cold suite cost 2.53 times the evolutionary reference.

[All 5,130 priced points](results/frontiers/points.csv) · [Single-point comparisons](results/frontiers/comparisons.csv) · [Meter and failures](results/billing/summary.json) · [Selection uncertainty](results/frontiers/resampling.csv) · [Baselines](docs/baselines.md) · [Search adapters](supplements/design.md)

## What actually ran?

| Evidence | What it establishes |
|---|---|
| [Complete matrix](results/replayed-search.json) and [checkpoint builds](traces/crossed/builds) | Replayed 391 searches without fresh inference. The 10,020 nominations and 223 stopping-study offers included 3,938 rejections. All 7,120 host and adapted-IR checks and 668 interpreted PTX cases passed. |
| [Functional checks on standalone exports](traces/specializations) | All 62 source and target combinations matched their catalog entries on four PTX cases each. This tests the generated code on a host. |
| [Fresh model execution](traces/inference-check) | A second empty-cache CPU run reproduced all 88 choices and eight search paths on the original W6600 and H100 scenarios. It used [12,358 additional tokens](results/replication-costs.json) and 7,802.87 summed wall-seconds. |
| [Generated catalog](examples/catalog) and [checkpoint checks](traces/rebuilds) | Thirty distinct emitted CUDA files cover the simulated selections. Host sanitizers, device-front-end compilation and functional PTX interpretation check execution semantics. |
| [Finalist rebuilds](traces/stability/builds) and [timing replay](results/stability/readback.json) | The two trial caps passed 3,640 host and adapted device-IR checks and 348 interpreted PTX cases. A second reader regenerates 201,029,632 simulated timing triplets. |
| [New register tiles](tiles/README.md) | Five blocking choices transferred from measured source GEMM settings to fresh CUDA matrix and distance kernels. In 14 paired PTX cases the tiles read 55.6% fewer operand words. Four cases executed more instructions. |
| [Three clean checkouts](results/diagnostics/host-series.json) and [a fourth](results/host-replication.json) | All eight timed CPU graph builds missed the speed gate. Across 328 rounds, the four speed ratios were 0.347×, 0.487×, 0.470× and 0.236×. There was no measured host payback. The simulated application needs 347,142,299 calls with the original policy and 495,119,331 with the fixed policy on the same initial H100 draw. |
| [Digit classification](examples/digits/README.md) | The clean run checked 9,804,400 distances across 400 host calls. The transferred path lost to Accelerate. Neither host application had finite payback. |
| [Historical HIP measurements](docs/forecasts.md) | An early stop on the W7800 missed a 1.181× convolution setting. Six probes slightly worsened familiar-operator prediction on the separate RTX 2080 Ti test. |
| [KERNELDARWIN audit](docs/audit.md) | The upstream checks and 24 CPU traces informed the evaluator. No historical acceptance flag authorizes deployment. |

The [workload split](protocols/split.json) pairs familiar and unseen families across compute, memory and fused workloads. Physical Hopper and Volta remain [reserved](docs/holdouts.md). Use the [development comparison](physical/README.md) on a different, authorized device before opening a physical target.

The release excludes model weights, compiler binaries, credentials, private working files and full external checkouts. The extracted [benchmark panels](traces/panels/LICENSE), [CLBlast tables](traces/portability/LICENSE) and [digit inputs](examples/digits/README.md) retain their upstream terms.
