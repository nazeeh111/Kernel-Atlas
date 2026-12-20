# Kernel Atlas · Offline simulator

This example is self-contained. Unzip it, open the resulting directory
and run the commands below with Python 3.11 or newer. The first check
uses the standard library. No GPU, model weights, network or package
installation is required.

```sh
python3 -B scripts/check_demo.py
```

This regenerates the search, verifies the emitted sources and host
receipts, interprets four PTX cases again and recalculates the application cost. It does not launch GPU code.
The example uses a simulated H100, one of the open research profiles.
Changing the device parameters produces a new scenario.

## Check the headline across all four profiles

The archive also contains task decisions for 17 policies on all 23 draws,
worker and model bills, and 29 generated CUDA sources. These commands
use the Python standard library.

```sh
python3 -BS scripts/check_result.py
python3 -BS scripts/check_result.py --equal-profiles
python3 -BS scripts/check_result.py --uses 1
python3 -BS scripts/check_result.py --uses 33 --json
```

At equal draw weights the budgeted optimizer meets the aggregate target
with the archive available. It passes 16 of 23 individual draws. Equal
profile weighting changes the aggregate speed verdict. A fresh archive
removes all joint passes. At 33 deployments the mean bill first meets
the worker ceiling and seven draws pass. These are modeled costs. The
selected comparator is the fastest fixed agent among the four metered
strategies. The full repository includes the raw event and timing
readers and the separate comparison against conventional tuners.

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

## Stop at a hard simulation limit

For a 283-second limit, pass the worker budget in integer nanoseconds.
The verifier checks the entire interrupted run and every emitted source.

```sh
python3 -B -m crossed.deadline --worker-ns 283000000000 --out limited
python3 -B -m crossed.deadline --verify limited
```

On this draw a final check is still running at 283 seconds. The simulator
charges the full allowance and discards the incomplete 16-trial decisions.
It returns the completed eight-trial checkpoint with seven admissions.
All 24 final decisions are in `limited/decisions.csv`. The charge includes
59.23 seconds spent after that checkpoint. The interrupted operation gives
no usable value.

To supply a comparator's time in nanoseconds instead, use
`--reference-ns` in place of `--worker-ns`. The simulator permits at most
half that many nanoseconds and makes no model calls. The flag sets a
ceiling. It cannot establish the comparator's quality or meter. Add
`--uses 1` to charge an entire new archive or `--uses 10` to share it
over ten deployments. If even the archive cannot fit, the simulator buys
nothing and returns every incumbent. This mode assumes instant cancellation
and does not control a live GPU allocation.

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


## Follow one schedule across four shapes

This example uses one previously published RTX 4090 simulation. It was
chosen after reading the results to illustrate three different decisions.
The suite comparison includes all 23 draws.

```sh
python3 -B -m crossed --device examples/ada-device.json --seed 1486247482 --out shapes
python3 -B -m crossed.economics --campaign shapes --task axpby-377x1031x1-s2 --calls 423848301
python3 -B -m crossed.economics --campaign shapes --task axpby-512x1024x1-s1
python3 -B -m crossed.economics --campaign shapes --calls 146175302
```

Atlas first tested a weighted sum with 128 threads per block and four
outputs per thread in striped order. That configuration passed on the
largest shape. Atlas then tried it on three more shapes. All four
shapes also received further trials.

| Rows × columns | Input stride | Initial discovery ratio | Final choice | Final score |
|---|---:|---:|---|---:|
| 1,536 × 2,048 | 1 | 1.1222× | Initial probe, `b128w4s` | 1.1204× |
| 512 × 1,024 | 1 | 1.0073× | Keep the incumbent | 1× |
| 377 × 1,031 | 2 | 1.0620× | Reuse `b128w4s` | 1.0629× |
| 191 × 513 | 1 | 0.7728× | Retune to `b128w1p` | 1.0903× |

The discovery ratio uses the smaller geometric mean of seven paired
reference-to-candidate ratios. The final score uses the ratio of medians
from 41 separate simulated triplets, after two independent gates.
A fallback has no recurring saving.

With `--task`, the chosen task must repay the entire suite search by
itself. On the strided input it saves 0.632299 simulated microseconds per
invocation, giving 423,848,301 calls with an existing archive. The central
95% range is 370,367,814 to 481,992,316 calls. This range resamples the
41 score triplets together 2,000 times, reselects the faster reference
and holds the admission and up-front bill fixed. A nonpositive saving
gives an infinite threshold.

Without `--task`, the four-stage graph uses 512 by 1,024 tensors.
It keeps the weighted sum there and saves time on the SiLU gate.
Its separate threshold is 146,175,302 calls. These are alternative
ways to charge the same search. A workload running both would need
an explicit invocation mix.

To exercise the reused schedule on actual arrays with a C++17 compiler
and sanitizers, use the following command. The inputs contain 388,687
logical values each. The host runner inserts stride padding and checks
every result against FP64.

```sh
python3 -B -m crossed.arrays --campaign shapes --task axpby-377x1031x1-s2 --out reused.f32
```

To repeat the independent compiler and interpreter checks, set `LLC` to
an LLVM compiler with NVPTX support and run the following command.

```sh
python3 -B -m crossed --verify shapes --task axpby-377x1031x1-s2 --proof reuse-check --llc "$LLC"
```

## When does the application repay the search?

The archive includes a real four-stage CPU graph measurement. The optimizer
and earlier search chose the same two generated programs for this graph. The
generated path was slower on the CPU. The check recomputes the medians and
reports no host payback. It also recomputes the separate simulation projection
of 495,119,331 calls with the archive on hand.

```sh
python3 -B -m crossed.economics --campaign example --calls 500000000
python3 -B -m crossed.economics --campaign example --uses 10 \
  --incumbent-reduction 3 --calls 1000000000
```

The first command holds the archive price at zero. The second spreads archive
construction over ten deployments and asks what happens if a better incumbent
cuts its own application time by 3%. The program choices stay fixed. At that
price there is no recurring saving, even with a billion calls. Both projections
use simulated worker-seconds. Each run accepts an optional new `--out` JSON
path. To repeat the CPU timings use `python3 -B scripts/application.py --out
new-graph` with a C++17 compiler and host sanitizer support.


## Run on your own arrays

The optional host runner uses a C++17 compiler with AddressSanitizer and
UndefinedBehaviorSanitizer. It issues the same lane math used inside the
CUDA kernel. It validates output ownership, padding, input integrity and
accuracy against double precision before returning any result.

```sh
python3 -B -m crossed.arrays --campaign example --out result.f32
```

With no input files the runner uses deterministic example values. To try
your own data, supply `--x left.f32 --y right.f32`. The default task takes
a 512 by 1,024 input and a 1,024-element bias. Files contain only native
endian FP32 words, in row-major order. The output has 524,288 elements.
For a non-unit stride, supply packed logical inputs. The runner inserts the
gaps and checks the untouched padding. A fallback does not write a result.
Choose an unused output path outside the campaign.

A program can call the same routine directly.

```python
from crossed.arrays import run

values, receipt = run("example", "bias_relu-512x1024x1-s1",
                     (0.25 for _ in range(512 * 1024)),
                     (j / 1024 for j in range(1024)))
assert values is not None and len(values) == 524288
assert values[0] == 0.25 and values[1023] == 1.2490234375
```

The host result is a contiguous `array('f')`. Host validation cannot
measure GPU throughput. No call changes your installed GPU implementation.
