# Kernel Atlas · Offline simulator

This example is self-contained. Unzip it, open the resulting directory
and run the commands below with Python 3.11 or newer. The first check
uses the standard library. No GPU, model weights, network or package
installation is required.

```sh
python3 -B scripts/check_demo.py
```

This regenerates the search, verifies the emitted sources and host
receipts, and interprets four PTX cases again. It does not launch GPU code.
The example uses a simulated H100, one of the open research profiles.
Changing the device parameters produces a new scenario.

## Read the results

- Decisions (`example/decisions.csv`) records all 24 tasks at each of three checkpoints.
  The last checkpoint admits seven programs and retains seventeen fallbacks.
  Each fallback contributes 1× to suite speed and zero admissions.
- Summary (`example/summary.json`) gives simulated speed, active probes, reuse,
  retuning and cumulative prices. Do not add the three checkpoint totals.
- Bias and ReLU (`example/kernels/bias_relu_b256w4s.cu`) is a standalone FP32
  candidate. Kernel contract (`kernels/README.md`) gives the shape and grid rules.
  Verification (`example-proof/checks.json`) identifies the independent builds.
- Trace (`example/trace.json.gz`) contains purchased observations, failed
  trials, gate samples and independent score blocks.

## Try another device description

Edit a copy of the Ada descriptor (`examples/ada-device.json`) and use a fresh
name for new specifications. Bandwidth is measured in GB/s, single-precision
throughput in TFLOP/s, and wave size in lanes. These commands repeat an
RTX 4090 scenario from the study.

```sh
python3 -B -m crossed --device examples/ada-device.json --seed 1652843696 --out my-run
python3 -B -m crossed --verify my-run
```

To rebuild the included transfer independently, provide Clang with a CUDA
front end, host ASan and UBSan support, and LLVM with NVPTX support. Set
`LLC` to the full path of the LLVM `llc` compiler.

```sh
python3 -B -m crossed --verify example --task bias_relu-512x1024x1-s1 \
  --llc "$LLC" --proof my-check
```

The simulator keeps the existing physical implementation. A live decision
needs actual hardware checks, timing and an authorized allocation. The
[full repository](https://github.com/nazeeh111/Kernel-Atlas) includes the
guarded runtime, comparison agents, held-out protocols and paper. The files
under `protocols/`, `traces/` and the supporting code retained in this small
archive are inputs required to verify the frozen search. Use the full
repository for research commands outside this example.
