# Kernel Atlas

Kernel Atlas decides when to reuse a GPU schedule, buy a probe, retune, or keep the existing operator. A source model estimates gains for a new shape. Each measurement updates the estimate and its uncertainty. Candidate generation is limited to a checked CUDA template.

**Research preview.** The [reservation](protocols/reservation.json) predates tuning. Historical measurements, simulations and compiled host checks are reported separately. No simulation can replace a live GPU implementation.

## Try one decision

```sh
python3 -m atlas plan axpby 512 1024 --bandwidth 900 --fp32-tflops 31
python3 -m atlas simulate bias_relu 377 1031 --stride 2 --out scratch/example.json
```

The first command proposes a probe on a new device profile. The second walks through an entire simulated search. Read the [runtime guide](docs/runtime.md) to supply measurements or use the CUDA evaluator.

[Design](docs/protocol.md) · [Hardware and traces](docs/data.md) · [Baseline audit](docs/baselines.md) · [KERNELDARWIN audit](docs/audit.md)

## Run the host transfer

Use Python 3.11 or later and a C++17 compiler with AddressSanitizer and UndefinedBehaviorSanitizer. Run these commands in the repository root.

```sh
python3 -m unittest discover -s tests
python3 -m atlas smoke --out scratch/smoke.json
python3 -m atlas payback scratch/smoke.json
python3 -m atlas emit bias_relu b128w4s > scratch/candidate.cu
```

The smoke test times four schedules on one shape, rebuilds the best for a new shape, checks it against an FP64 oracle, and times both a kernel and a pipeline with a downstream reduction. On macOS it also compares Apple Accelerate. A null payback means the run did not establish a finite break-even count. The emitted CUDA file uses the [kernel contract](kernels/README.md).

[Selection model](atlas/policy.py) · [Source and target split](protocols/reservation.json) · [Study criteria](docs/requirements.md) · [Scoring](atlas/metrics.py)
