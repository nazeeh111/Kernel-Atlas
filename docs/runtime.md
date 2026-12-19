# Using Kernel Atlas

## Get a proposal without running a GPU

Run from the repository root with Python 3.11 or newer.

```sh
python3 -m atlas plan axpby 512 1024 --bandwidth 900 --fp32-tflops 31
```

This example uses a hypothetical NVIDIA profile with 900 GB/s peak bandwidth, 31 FP32 TFLOP/s and 32 lanes. The first proposal is `b128w4s`. Its block size is 128 threads. It assigns four outputs to each lane, with consecutive elements across neighboring lanes.

Use `--vendor AMD --wave 64` for a matching 64-lane description. These parameters affect planning. The emitted source and optional deployment evaluator currently target CUDA.

For iterative planning, pass `--measurements observations.json`. The following is an example input format with **illustrative** times.

```json
[{"task":"axpby-512x1024x1-s1","code":"b128w4s","baseline_us":94,"candidate_us":101}]
```

That observation triggers a retune at `b256w4s`. Input rows can identify the current task or a declared [probe shape](../protocols/split.json). Each task and schedule pair must be unique. A supplied score can inform the next decision. It cannot activate a kernel.

```sh
python3 -m atlas simulate bias_relu 377 1031 --stride 2 --out scratch/example.json
python3 -m atlas emit bias_relu b128w4s > scratch/candidate.cu
```

This standalone example runs the policy without a language-model query, using the W6600 simulation. The CLI reports the simulation selection separately from the actual deployment action. See [the kernel ABI](../kernels/README.md) for shape requirements, layout and grid dimensions.

## Host transfer and independent checks

```sh
python3 -m atlas smoke --out scratch/smoke.json
python3 -m atlas payback scratch/smoke.json
python3 scripts/check_space.py --out scratch/grid
```

The first two commands need a C++17 compiler with AddressSanitizer and UndefinedBehaviorSanitizer. Discovery uses a 127 by 1025 bias-and-ReLU problem. Rebuilds check a 383 by 1023 target and evaluator-only boundary cases. The pipeline adds row-wise energy reduction to every alternative. The native comparison includes the independent optimizing-compiler loop and, on Apple platforms, Accelerate. The recurring saving must be positive and both the kernel and pipeline gates must pass to report finite payback. The CPU implementation serializes GPU lanes. Treat this as a functional transfer and a host timing experiment.

## Optional CUDA use

The CUDA path needs an NVIDIA GPU, Python, compatible PyTorch and CuPy installations, NumPy, the working compiler toolchain for TorchInductor, a CUDA profiler and NVIDIA Compute Sanitizer. Use one GPU per process and full FP32 precision. Supply a trusted, side-effect-free existing callable implementing the same contract. The optimizer returns that exact callable whenever it cannot establish every required condition.

```python
import torch
from atlas.core import Task
from physical.runtime import optimize

def current(x, y):
    return torch.relu(x + y)

task = Task("bias_relu", 383, 1023)
decision = optimize(task, current, cap=8)
print(decision.status, decision.trace.get("reason"))
if torch.cuda.is_available():
    x = torch.randn(383, 1023, device="cuda")
    y = torch.randn(1023, device="cuda")
    z = decision.implementation(x, y)
    torch.testing.assert_close(z, current(x, y))
```

The public [entry point](../physical/runtime.py) checks for the [held-out device families](holdouts.md) and compatible tools before invoking the frozen CUDA search. It then reconstructs the probes and local search path from individual times, checks the stop or cap, verifies all hidden-case identities, the four sanitizer summaries and both dispatches, and recalculates the margin against every comparator. Any missing prerequisite, stale result or failed check returns the original callable by identity. A returned kernel is scoped to this process, device, task and FP32 inference contract. There is no API to activate an archived result.

The trace records the measured host wait for this invocation. The optional kernel-only break-even point equates one host second of search with one second of savings in repeated identical launches. It excludes archive acquisition, graph effects, device allocation and price differences. The allocation field stays unknown. Use the separate [development pair](../physical/README.md) to validate a new machine. The generic lower-level routine in the historical protocol omits the study exclusions. Use this guarded entry point when working on the study.

The default source model uses simulated labels. Pass a mapping of `Device` objects to `Label` lists through `sources` to supply a measured prior, or an empty dictionary for a cold start. The live path does no external inference. It has a separate operating point from the simulated model-assisted experiment.

The search generates only allowlisted specializations. It launches on the active PyTorch stream, cross-checks output and input integrity, compares the existing, built-in and compiled functions, and validates finalists in fresh processes. Device promotion requires clean memcheck, racecheck, initcheck and synccheck summaries, a profiler event for the named kernel, and two independent timing blocks. The deployment wrapper returns to the incumbent on other shapes, layouts, devices, autograd or autocast. The finite-domain FP32 contract applies to every call. Do not use it for NaN semantics or training.

The hardware path depends on drivers and framework versions. This release exercised its fail-closed behavior on a CPU host. The emitted CUDA, host sanitizer checks and device IR replay are available for inspection. They cannot independently establish real device execution. [CuPy RawKernel](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html), [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html), [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html).
