# Physical execution boundary

The [Volta reservation](reservation.json) is an exclusion from tuning. The original physical Hopper reservation also remains closed. A new live campaign cannot be inferred from any simulator or timing table. The [protocol](protocol.json) records the intended comparison and the pieces that remain unavailable. Its scope requires the source, software and price records of a live study before exposure. There is no physical result.

## Metering before a proposed purchase

Use the [budget preflight](../docs/budget.md) with a closed allocation ledger and a maximum for the next ticket. It charges parallel workers additively, counts metered reasoning once and withholds proposals that would exceed either limit. Incomplete meters leave physical savings unknown. This check never submits a job.

## Development comparison

Use a distinct, authorized CUDA development machine, one visible GPU, PyTorch with TorchInductor, CuPy, NumPy, profiling support and Compute Sanitizer. The example requires full FP32. The script uses the checked transfer source and a new output directory.

```sh
python3 -m physical.development --out scratch/dev-pair
```

This validates exactly one 512 by 1024 bias-plus-ReLU candidate against the eager implementation and its compiled counterpart. Four isolated sanitizer workers perform memory, race, initialization and synchronization checks. Two fresh worker processes rebuild the candidate and references, check hidden boundary inputs, inspect the generated dispatch and collect 41 synchronized randomized timing triplets each. Each new worker has a separate compiler cache. The helper verifies the entry, source, test IDs, pattern, seed, error, tool and paired lower limits. It records failures before propagating an error. No action in this comparison installs a kernel.

The record distinguishes a completed measurement from a speed win. An unavailable tool or GPU returns exit status 2 and a durable reason. A worker exception records a failure. An existing output refuses a new launch, including after interruption. Inspect the last effect before beginning a separate run. Host elapsed seconds are diagnostic. The allocation meter is null even on an otherwise successful development comparison.

## Inventory at resumption

The [development record](../traces/physical/development.json) reports macOS on arm64, an OS-visible ten-core M4, no default Metal device and no CUDA toolchain. Metal enumeration returned zero both in the workspace and on a second host probe. The alternate OpenCL API listed a platform but device enumeration returned error −30. The offline Metal compiler reported a missing component. There were zero registered runners in either of the two project repositories and zero runs of the upstream explicit CUDA validation workflow at the check. No external device was purchased. The local model evidence consists of saved llama.cpp input and sampler counters. A failed preflight has no usage reading. No third-party API key is needed for replay.

For a live single-callable optimization with compatible hardware see the [CUDA interface](../docs/runtime.md). Keep reserved families away from development. The software may return a generated implementation only with a fresh local decision. The offline program collection has no authority to promote it.
