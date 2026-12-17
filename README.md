# Kernel Atlas

**Transfer-aware GPU kernel search with a fallback.** Kernel Atlas learns which schedules are promising on a new device, chooses a few measurements, and decides whether to reuse a setting, retune or stop. It emits CUDA from a bounded FP32 template. The optional CUDA evaluator returns the original callable if it cannot establish correctness, actual dispatch, memory safety and a speed advantage.

[Offline results explorer](docs/explorer.html) · [Try a decision](#try-a-decision) · [Plan a batch](docs/batch.md) · [Evidence](#what-the-experiment-found) · [Runtime](docs/runtime.md) · [Kernel contract](kernels/README.md) · [Study design](docs/protocol.md)

![Simulation on the H100 profile. Seven tasks passed, six of them fused. With an existing source archive, transfer used 31.6% of the evolutionary agent's modeled worker time and 8.9% of its tokens.](docs/overview.png)

Download the [standalone explorer](docs/explorer.html) and open it locally to compare the full cost frontier, adjust payback assumptions or replay the skipped convolution. It works offline.

## What the experiment found

The main study is a **simulation** with actual local model calls. Two separate experiments use archived GPU measurements. Compiler and memory checks run independently on a CPU. The host had no usable GPU runtime, so the GPU decision stays **keep the existing implementation**.

| One H100-profile scenario | Trial cap | Suite speed | Admitted | Modeled worker time | Tokens |
|---|---:|---:|---:|---:|---:|
| Kernel Atlas | 8 | 1.03121× | 7/24 | 205.11 s | 240 |
| Evolution, selected on development | 16 | 1.03055× | 7/24 | 648.07 s | 2,683 |
| Minimal prompt | 16 | 1.03139× | 7/24 | 638.73 s | 594 |
| Portfolio | 16 | 1.02959× | 7/24 | 658.19 s | 2,640 |
| Kernel Tuner multi-start | 16 | 1.03366× | 7/24 | 665.10 s | 0 |

The transfer policy met all four **point** targets against the frozen evolutionary reference with a pre-existing archive. It missed the fastest model agent on speed. The paired 95% interval for speed relative to the frozen reference was 0.9944–1.0078. A cold suite cost 2.53 times the reference. The model requires 13 deployments at equal marginal cost to reach the half-time threshold. Removing the language-model call selected the same seven schedules.

Speed is a geometric mean over all 24 tasks relative to the faster simulated vendor or compiler reference. A fallback contributes 1× and no generated coverage. Admission here means passing the simulation gate and the independent program checks. No historical table lookup counts as a generated replacement.

- **Prediction.** Six probes reduced mean absolute log-speed error on the simulated suite, but the paired interval included zero. They did not improve the W7800 archive average. In the [RTX 2080 Ti replication](docs/forecasts.md) six probes slightly increased average forecast error on familiar operators.
- **Early stopping.** In the W7800 replay, six GEMM probes led to a premature rejection of convolution. Five local trials would have uncovered a 1.181× schedule. At 16 lookups per task the transfer policy reached 1.019× overall, compared with 1.066× for scratch GP search.
- **Break-even.** A four-stage simulation saved 0.591 microseconds per call. Recovering the full suite's target search cost would take about 347 million calls. The [CPU application](examples/README.md) was slower than its best incumbent.

[All 39 operating points](results/test/points.csv) · [Paired comparisons](results/test/scenario.json) · [Measured table replay](results/test/archive.json) · [Lookup payback](results/diagnostics/archive-payback.csv) · [Upstream strategy adapters](supplements/design.md) · [Raw event ledger](results/test/ledger.csv)

## Try a decision

Run from the repository root with Python 3.11 or newer. The planner and replay paths use the standard library. They need no provider key, GPU, model download or installation step.

```sh
python3 -m atlas plan axpby 512 1024 --bandwidth 900 --fp32-tflops 31
python3 -m atlas simulate bias_relu 377 1031 --stride 2 --out scratch/example.json
python3 -m atlas emit bias_relu b256w4s > scratch/candidate.cu
python3 scripts/batch.py --request examples/batch-one.json --out scratch/batch
```

The first command proposes a schedule for a supplied device description. Feed the next measurement back with `--measurements`. The second simulates a search. The third writes a standalone CUDA source file. The last command uses a [saved observation](examples/batch-one.json) to choose the next measurement across 24 tasks. Generating a candidate never installs it.

## Reproduce the decision

```sh
python3 scripts/verify.py
python3 scripts/transfer.py --recompute traces/clean/raw.json --out scratch/transfer
python3 scripts/application.py --recompute traces/application/raw.json --out scratch/graph
python3 scripts/report.py --out scratch/report
python3 -m unittest discover -s tests
```

The first command checks the frozen study, verifies a selected standalone kernel and recalculates both application bills offline. The next two commands reproduce the transfer and graph calculations individually. The report verifies costs, candidate identities, gates, checkpoint builds and the complete task list. Add `--full` for decision replay and functional PTX execution. To compile a [fresh host transfer and graph](examples/README.md), run `python3 scripts/verify.py --fresh --out scratch/fresh` with a C++17 compiler, Clang's CUDA front end and host sanitizers.

## Evidence map

| Question | Entry point |
|---|---|
| What could the optimizer observe? | [Holdout history](docs/holdouts.md), [Reservation](protocols/reservation.json), [operator split](protocols/split.json), [frozen inputs](protocols/freeze.json) |
| How are proposals selected? | [Prior and posterior](atlas/policy.py), [search policies](atlas/search.py), [inference meter](atlas/model.py) |
| What can replace an incumbent? | [CUDA path](atlas/cuda.py), [guard conditions](docs/runtime.md), [paired tests](atlas/metrics.py) |
| What was independently compiled? | [Selected CUDA files](examples/selected), [Four PTX targets](traces/targets), [Kernel catalog](traces/ptx), [FP32 boundary checks](traces/boundaries), [checkpoint evidence](traces/rebuilds), [clean transfer](traces/clean) |
| What did the earlier projects contribute? | [KERNELDARWIN audit](docs/audit.md), [baseline assessment](docs/baselines.md), [data provenance](docs/data.md) |
| What changed after the first freeze? | [Reader and reporting notes](docs/report-order.md), [adaptive repetitions](supplements/repeats.md), [second simulation](followup/design.md) |

The archived timing subset retains the [upstream license](traces/panels/LICENSE). The repository excludes weights, vendor binaries, credentials, private working data and full external checkouts.
