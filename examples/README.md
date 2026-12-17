# A transferred schedule

[This CUDA example](bias_relu.cu) computes bias addition followed by ReLU on FP32 matrices. It is the first schedule proposed for the 512 by 1024 bias-and-ReLU task by the frozen transfer policy. It was retained by the simulation at the primary checkpoint. The transfer history contains 16 source observations for the same setting. See the [contract](../kernels/README.md) and [deployment gates](../docs/runtime.md).

To recreate the example, run `python3 -m atlas emit bias_relu b256w4s`. Each 256-thread block owns 1,024 cells. Thread zero computes columns 0, 256, 512 and 768 in one row for this particular shape. A code path for the incomplete final block handles other shapes.

Run `python3 scripts/transfer.py` with Clang 21 or a compatible compiler. The checker reconstructs the simulated decision, binds the source digest, performs a sanitized build, runs the CUDA front end and CPU-adapted device IR, then independently rebuilds and times the CPU version. It writes `scratch/one-transfer/raw.json` and `payback.json`. Add `--llc /path/to/llc` for PTX compilation. This exercise cannot authorize a production GPU substitution.
