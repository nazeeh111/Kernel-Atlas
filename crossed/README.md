# One fixed optimizer on four simulation profiles

The [design](design.md) holds one setting and one checkpoint fixed across
all 23 original draws. This is a retrospective comparison. It does not reopen
the physical reservations or replace the earlier tests. The
[lock commit](https://github.com/nazeeh111/Kernel-Atlas/commit/08a505d382113572070f72864dd97ff5625fd48f)
precedes collection. The [diagnostics](diagnostics.md) define how to locate
a loss and how to repeat the confirmation without restarting search.

The source policy is [the W6600 choice](../traces/challenge/development/selected.json).
It purchases local observations, fits residual performance across related shapes,
and sets aside worker time to verify promising candidates. The planner can exceed
its forecast. The comparison charges the realized simulation cost. See
[batch planning](../docs/batch.md) for a callable search with a measured prefix
and [the live interface](../docs/runtime.md) for the physical fallback rules.

## Check one candidate

The [simulator](optimizer.py) accepts a hardware descriptor and integer seed.
Use a new directory when changing either. The descriptor controls a latency
model with simulated compiler failures. The candidates use CUDA even for
a hypothetical description of another vendor. No hardware is opened by
these commands.

```sh
python3 -B -m crossed --out scratch/campaign
python3 -B -m crossed --verify scratch/campaign \
  --task bias_relu-512x1024x1-s1 --llc "$LLC" --proof scratch/program-check
```

Set `LLC` to an LLVM compiler executable with NVPTX support. The second
command also requires Clang with C++17, the CUDA front end and host address
and undefined-behavior sanitizers. Omit all options following the campaign
path to replay on a standard-library-only system. A replay reconstructs the
whole search, charges the first result for shared work, compares all timing
records and checks every emitted file. A changed file fails verification.

The default campaign writes 72 decision rows in `decisions.csv`, the
discovery and confirmation records in `trace.json.gz`, charges and action
counts in `summary.json`, and sources under `kernels/`. The last checkpoint
of the example contains 22 probes, two reuses and 73 retunes. A host check
exercises the final selected task, ten hidden cases and nine layout and
tail boundaries in each of two compilations, plus four interpreted PTX
cases. An unselected task instead returns a keep decision without issuing
any program. This proof is for function and source identity only.

## Reprice an application

```sh
python3 -B -m crossed.economics --campaign scratch/campaign --calls 500000000
python3 -B -m crossed.economics --campaign scratch/campaign --uses 10 \
  --incumbent-reduction 3 --calls 1000000000 --out scratch/repriced.json
```

The second example charges one tenth of source construction and reduces
the incumbent graph time by 3%. Neither policy is retuned. A positive
`net_worker_seconds` means the fixed simulated path has recovered its
up-front cost at that call count. This calculation uses modeled timings.
An unavailable or slower replacement gives no finite payback.

For a single-task threshold, pass `--task` with an ID from the final checkpoint. The [four-shape example](../docs/demo.md#follow-one-schedule-across-four-shapes) reports the ratio of score medians, conditional variation and the distinct cost of the graph. This calculator reads a standard campaign from `python3 -m crossed`. The [hard spending simulator](deadline.md) has its own interrupted-run format.

## Trace inventory

| Records | Contents |
|---|---|
| [Original frontier](../results/frontiers/points.csv) | 342 complete trajectories. Use the archive-available rows at 4, 8 and 16 to get each point once. |
| [H100 additions](../traces/crossed/H100) | Both newer transfer policies on all twelve draws. Two imported search strategies are required on the eleven secondary draws. |
| [RTX 4090 additions](../traces/crossed/RTX4090) | The last policy on the three Ada draws. |
| [Continued searches](../traces/crossed/continuation) | Fifteen extensions. The other eight [original audits](../results/challenge/continuation) already exist. |
| [Standalone builds](../traces/specializations/checks.json) | Each selected operator and schedule compiled for each target that chose it. Every retained translation unit includes IR, PTX, compiler flags and four functional examples. |
| [Fresh host observations](../traces/host-replication) | CPU application timings, compiler identities, reference choices, device inventory and a separately built transfer. |

The H100 and Ada runs add 15 budgeted trajectories, 12 earlier allocations
and 11 Kernel Tuner trajectories without model calls. The other 11 additions
run the pinned OpenEvolve population adapter with a local Qwen3 model.
The two agents with evolutionary prompts share the model protocol but have
different search logic. Report the controller's logical request cost and the
independent process counter separately. An interrupted process with unknown
usage precludes an exact total even if its later answer was recovered.

## Reproduce a transfer

Run from the repository root with Python 3.11 or newer.

```sh
python3 -B -m crossed.frame
python3 -B -m crossed.evidence --replay
python3 -B -m crossed.payback
```

The first command verifies the sealed input set. The second reruns the
post-search continuations and reprices their discovery failures and new
confirmations. The last recomputes the [application costs](../results/host-replication.json)
from raw CPU timings and two separate simulation bills. It refuses to compare
graphs with different stage choices or program bytes.

For a new host execution, use a clean Git checkout. Choose fresh output folders
and set `LLC` to the LLVM compiler with NVPTX support.

```sh
python3 -B scripts/verify.py --fresh --llc "$LLC" --out scratch/recheck
python3 -B -m tiles.digits --out scratch/recheck-digits
python3 -B -m crossed.payback --host scratch/recheck --digits scratch/recheck-digits \
  --out scratch/recheck-cost.json
```

The four stages on the original H100 draw are identical for both policies.
The generated bias and SiLU kernels have the same source hashes. One simulation
bill prices the original 8-trial policy, the other the budgeted 16-trial policy.
The 347,142,299 and 495,119,331 projected calls assume an available source archive,
a serial graph and no additional fusion. The host trial used Accelerate,
a compiled implementation and a fused implementation as competitors. It had no
finite payback. The digit application is a separate host workload.

## Check the release build procedure

An independent standalone recompilation uses two empty directories. The second
command reinterprets the emitted code and compares load and store counts,
dispatch and errors with the original grid for each simulated target.

```sh
python3 -B -m crossed.specialize --out scratch/standalone --work scratch/standalone-work --llc "$LLC"
python3 -B -m crossed.specialize --out scratch/standalone
```

An interrupted compiler run can use `--resume` with the same paths. Preserve both
directories so the verifier can compare the actual retained objects. A complete
run is read-only. The 62 builds cover 29 distinct sources and 156 admissions
across 552 task opportunities. The SM target changes the compiler target.
The PTX tests run in the bounded host interpreter. They cannot establish
device dispatch or hardware speed.
