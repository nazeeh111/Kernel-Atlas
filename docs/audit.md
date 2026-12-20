# KERNELDARWIN evidence audit

The reviewed source is [KERNELDARWIN at 9288445](https://github.com/nazeeh111/KERNELDARWIN/tree/9288445276fb477fef4d3f75b35c09cc5f5793d6), default branch main. Its Apache-2.0 software and historical corpus stay upstream. Kernel Atlas implements its own checks. No old winner, wrapper or model is imported as GPU evidence.

| Source | Observation | Use here |
|---|---|---|
| `scripts/check_evidence.py`, `evidence/cpu-2026-10-26` | The historical validator accepted the provenance of 24 CPU records with 72 observations. Each has 40 timings per implementation. Its modern promotion gate refuses the 20 accepted historical winners. The other four are no-improvement controls. | Keep a separate replay lane, hash code and re-evaluate from measurements. Never upgrade old acceptance flags. |
| `src/kerneldarwin/gpu.py` | Reference comparisons cover boundary shapes, patterns and strides. Timings randomize pair order, synchronize CUDA events and collect a separate optional profile. | Check full outputs and mutation guards. Require the expected dispatch. Keep profiling separate. |
| `src/kerneldarwin/promotion.py`, `records.py` | The promotion identity binds implementations, evaluator, environment and workload. Checks distinguish discovery from confirmation and require positive finite observations. | Recompute paired decisions. Verify the code and the reference used. Separate host and GPU authority. |
| `selector.py`, `cpu_replay.py` | Grouped training and a sequential GP comparator isolate held-out labels. | Pass the proposal policy only the source records and purchased observations. Retain a scratch sequential baseline. |
| `scripts/sanitizer_check.py`, `.github/workflows/gpu.yml` | The sanitizer target includes strided layouts. The dispatch-only workflow requires a self-hosted CUDA runner. At audit the runner list and run history were empty. | Keep host sanitizer checks separate from device diagnostics. Do not reuse workflow configuration as proof of execution. |

I ran the upstream evidence checker and all 47 Python tests in a clean shallow clone using the bundled Python with NumPy. Both passed. The system Python lacked NumPy, which stopped the first checker attempt at the current control smoke test. Reproduce in an environment with NumPy using the following commands at the pinned revision.

```sh
PYTHONPATH=src python3 scripts/check_evidence.py
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py'
```

## Resource inventory at reservation

The host identified an Apple M4 with ten GPU cores and 32 GiB unified memory. Metal enumerated zero usable devices and the default device was null. Xcode's host compiler was available, while invoking the offline Metal compiler reported a missing toolchain component. There was no local CUDA or ROCm toolchain, device meter or attached self-hosted GPU runner. No capacity was rented. A GPU-hour cannot be reconstructed from a host clock or from a historical kernel's elapsed time alone.

A local quantized Qwen3 0.6B model was present. The Ollama loopback service could not be reached from the execution environment. Model weights, prompts containing private data, service credentials and machine identifiers are excluded. Budget accounting for the experiment covers optimizer inference. Development of the software and manuscript is outside that boundary.

## Recheck on resumption

On 19 and 20 December 2026 the upstream head still resolved to 9288445276fb477fef4d3f75b35c09cc5f5793d6. The upstream validator and 47 tests passed again. The 24 old records and 72 observations remain useful CPU fixtures. All 20 historical winners still failed the current acceptance rule. We found no registered runner for either repository and no completed upstream GPU validation to reuse. The [device inventory](../physical/README.md) and [development receipt](../traces/physical/development.json) preserve the live limitation. The [physical exclusions](holdouts.md) still apply.

The resumed model check uses the local GGUF directly through the recorded llama.cpp CPU engine. It requires no online inference service. Host wall time and sampler counters have separate meanings from accelerator allocation.

On 20 December the clean upstream checkout passed its evidence reader
and 47 tests under Python 3.12.16 with NumPy 2.3.5. The current control
smoke check passed. All 20 historical winners still failed promotion.
The upstream source, saved model, evaluation and duplicate records matched
their historical evidence. The Git working tree remained clean.
