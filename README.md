# Kernel Atlas

Kernel Atlas decides when to reuse a GPU schedule, buy a probe, retune, or keep the existing operator. A source model estimates gains for a new shape. Each measurement updates the estimate and its uncertainty. Candidate generation is limited to a checked CUDA template.

**Research preview.** The host path works without CUDA. A host check never replaces a GPU implementation. The [reservation](protocols/reservation.json) predates tuning. See the [evidence audit](docs/audit.md) for the available hardware and KERNELDARWIN results.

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
