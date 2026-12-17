# What each trace can establish

| Evidence | Location | How to read it |
|---|---|---|
| Historical GPU measurements | [Panels](../traces/panels) | Each row is an upstream parameter tuple with raw times, costs and status. Selection in this table does not establish that a new kernel ran. |
| Synthetic source sweep | [Source archive](../traces/source.json.gz) | Four development profiles, 12 training shapes and 21 schedules. Each independent estimate uses seven generated and reference latencies. |
| Executed host kernels | [Sanitized grid](../traces/grid), [first transfer](../traces/host-first.json) | CPU compilation and execution of lane semantics. Compiler identity, random seeds, error bounds, dispatch IDs and time series are retained. |
| Independent frontend check | [Six-operator smoke](../traces/ir-smoke.json) | Clang parsed CUDA, emitted NVPTX-targeted LLVM IR, and a host adapter supplied thread indices. The output was checked against a separate FP64 reference. |
| Development and target search | `traces/development`, `traces/test` | A gzipped JSON object per policy. The event log holds metered requests, probe/setup bills, each arm choice and reason, failures, validation blocks, score samples and costs. Scenario times are simulated. |
| Archived replay | `traces/replay` | An episode per operator, raw forecast vectors and the trial histories of the online policies. A table lookup represents access to a logged measurement. |

## Data and rights

The measured subset is adapted from Floris-Jan Willemsen, Rob V. van Nieuwpoort and Ben van Werkhoven, [FAIR Benchmark Hub for Auto-Tuning](https://doi.org/10.5281/zenodo.15364124). Use the [pinned snapshot](https://github.com/AutoTuningAssociation/benchmark_hub/tree/ca104e907d22c7a78067c234fb933da731d18a90) and [per-object identifiers](../protocols/hub.json). The [upstream MIT notice](../traces/panels/LICENSE) applies to the extracted panels. The underlying HIP tuning study describes the workload implementations and device campaign. [Lurati et al., Euro-Par 2024](https://doi.org/10.1007/978-3-031-69577-3_7).

Each reduced file contains the original parameter names and values, time in milliseconds, available repetitions, compile, verification, benchmark, strategy and framework components in milliseconds, plus an eligibility flag and mean-consistency check. Timestamps are omitted. The panels use the canonical `DEVICE.json.gz` entries, excluding T4 conversions, duplicate originals and unused archives. The 144 retained keys per family are chosen by sorting the A100 parameter tuples on SHA-256 of `atlas:v1:FAMILY:KEY`. The first 16 form the reference bank. Hotspot is restricted to temporal factor two. Missing target keys are retained as failed attempts. The reference bank is paid once per family and tabulated separately.

An explicit upstream failure takes precedence over stale numbers. A short prefix of fewer than eight measurements is unusable. Any incomplete suffix prevents confirmation. On the five development devices there are 15 short W6600 GEMM records and eight A6000 convolution failures with timings. Twenty-two otherwise usable records differ from the arithmetic mean of their 32 samples beyond the relative tolerance of 0.00001 and absolute tolerance of 0.0000001 ms. The evaluator uses the recorded repetitions directly. Some AMD records have empty device strings. Device assignment follows the upstream filename and hardware inventory. No attempt is made to authenticate the original chip.

Replay charges include the recorded component sum, floored at the observed time for timed kernels. A missing or zero charge has a five-second floor. This is an accounting proxy. Components may include host work and do not define a GPU allocation. Only the simulated campaign produces a modeled GPU-hour value.

## Nominal profiles

Peak rates are descriptors. Actual clocks, effective memory bandwidth and utilization were not measured. The MI250X row assumes a single compute die, with half of both quoted board rates.

| Profile | FP32 TFLOP/s | Bandwidth GB/s | Wave | Source |
|---|---:|---:|---:|---|
| A100 PCIe 40 GB | 19.5 | 1555 | 32 | [NVIDIA](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) |
| RTX A4000 | 19.2 | 448 | 32 | [NVIDIA](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a4000-datasheet.pdf) |
| RTX A6000 | 38.7 | 768 | 32 | [NVIDIA](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf) |
| MI250X per die | 23.95 | 1600 | 64 | [AMD board](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html), [compute dies](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi250.html) |
| Radeon PRO W6600 | 10.4 | 224 | 32 | [AMD](https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-pro/radeon-pro-w6000-series/amd-radeon-pro-w6600.html) |
| Radeon PRO W7800 | 45.25 | 576 | 32 | [AMD](https://www.amd.com/content/dam/amd/en/documents/products/graphics/workstation/radeon-pro-w7800-datasheet.pdf) |
| H100 SXM | 67 | 3350 | 32 | [NVIDIA](https://www.nvidia.com/en-au/data-center/h100/) |

Wave width is the nominal SIMT group size used by this model. [AMD architecture tables](https://rocm.docs.amd.com/en/docs-6.2.1/reference/gpu-arch-specs.html), [NVIDIA compute capabilities](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/05-appendices/compute-capabilities.html).

## Local model

The public traces store schedule choices, complete prompts, constrained grammars, engine version, the model-file SHA-256 and llama.cpp performance counters. The recorded model is Qwen3 0.6B. No weights, local paths, private conversations or credentials are included. The query grammar accepts only a letter from the enumerated set. A provider's hidden reasoning cannot be inferred from text length. Here the sampler produced only the letter and end marker with thinking disabled. [Qwen3 technical report](https://arxiv.org/abs/2505.09388), [llama.cpp b13407](https://github.com/ggml-org/llama.cpp/releases/tag/b13407).

A reproduced score using the bundled proposal log spends no new inference. It still charges the original sampler counts to each policy that would make those calls. Repeated requests shared intentionally across four shapes of one operator are billed once per policy. All raw inference receipts use the same GGUF digest.
