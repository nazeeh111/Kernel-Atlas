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
