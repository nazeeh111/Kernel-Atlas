# A transferred schedule

[This CUDA example](bias_relu.cu) computes bias addition followed by ReLU on FP32 matrices. It is the first schedule proposed for the 512 by 1024 bias-and-ReLU task by the frozen transfer policy. It was retained by the simulation at the primary checkpoint. The transfer history contains 16 source observations for the same setting. See the [contract](../kernels/README.md) and [deployment gates](../docs/runtime.md).

To recreate the example, run `python3 -m atlas emit bias_relu b256w4s`. Each 256-thread block owns 1,024 cells. Thread zero computes columns 0, 256, 512 and 768 in one row for this particular shape. A code path for the incomplete final block handles other shapes.

Run `python3 scripts/transfer.py` with Clang 21 or a compatible compiler. The checker reconstructs the simulated decision, binds the source digest, performs a sanitized build, runs the CUDA front end and CPU-adapted device IR, then independently rebuilds and times the CPU version. It writes `scratch/one-transfer/raw.json` and `payback.json`. Add `--llc /path/to/llc` for PTX compilation. This exercise cannot authorize a production GPU substitution.

## Rebuild the complete application

[application.cpp](application.cpp) runs the 512 by 1024 block used to estimate application payback. The linear map is a 512 by 128 matrix multiplied by a 128 by 1024 matrix. The other stages interpolate a residual, add a bias with ReLU and apply a gated SiLU. The host build includes [the selected bias kernel](bias_relu.cu) and [the selected gate kernel](silu_gate.cu) directly in C++ lane mode. Both programs are checked against the original search before compilation.

```sh
python3 scripts/application.py --out scratch/app
python3 scripts/application.py --recompute scratch/app/raw.json --out scratch/repriced
```

Use an empty output directory for a fresh experiment. It contains a checkpoint for each successful build and full-precision timing vectors in randomized order. The first build enables address and undefined-behavior sanitizers. Two fresh optimized builds each run 41 timed rounds. Every path uses preallocated intermediates, includes the linear map and checks all 524,288 outputs outside each timing region. The oracle accumulates products in FP64 and propagates a dot-product tolerance through the remaining pointwise operations. Inputs include zero gates and saturated biases.

On macOS, all paths share Accelerate SGEMM. We request one vector-library thread. Alternatives use separate compiler loops, a fused compiler loop, or Accelerate vector routines. Other systems use a common C++ matrix loop and omit the Accelerate alternative. CPU payback charges the time to compile and test the graph. The simulation charges the full target search separately. Either calculation returns a null call count when the relevant comparison fails. CPU wall times depend on concurrent host load. Neither path replaces a live GPU operator.
