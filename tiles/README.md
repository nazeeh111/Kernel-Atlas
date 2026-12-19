# From archived measurements to a new CUDA program

This post-study demonstration reuses a blocking decision. It leaves every frozen endpoint and the live dispatch table unchanged.

1. Read the [52 source profiles](../portability/design.md) and use the common set of 199 single-precision GEMM configurations. Minimize geometric mean duration with one vote per profile. The winner is index 71 (zero-based). No target duration is read. The panel's common support was fixed with metadata from all profiles.
2. Transfer five fields from the [chosen setting](../examples/tiles/transfer.json) into [a register tile](register.cuh). The kernel generator emits [matrix multiplication](../examples/tiles/gemm.cu) and [squared Euclidean distance](../examples/tiles/distance.cu). All other choices are local to the generator. This is fresh CUDA code with no claim to duplicate CLBlast's OpenCL implementation, configuration timing or layout.
3. Check the emitted bytes and both independently compiled forms. The CPU harness counts writes, checks dispatch, guards, unchanged inputs and numerical error, and runs AddressSanitizer and UndefinedBehaviorSanitizer. An interpreter runs the actual PTX with explicit FP32 rounding, checks all memory accesses it executes and rejects unknown instructions. A second interpreter cross-checks the flat control.
4. Keep the current implementation on the GPU. Host tests leave device compilation, race checks, allocation costs and speed unresolved.

## Shape and launch

Compile one specialization per translation unit with C++17, FP32, contraction disabled and no fast math. The arguments of `atlas_register_tile` and [the data contract](../kernels/README.md) are the same as for the flat implementation. Use disjoint buffers and positive, bounded sizes as in `atlas.core.Task`. The grid differs.

- Launch `(ceil(m/16) * ceil(n/32), 1, 1)` blocks with exactly `(64, 1, 1)` threads each.
- Block `g` owns one row-major 16 by 32 tile. Lane `l` owns rows `l/8 + 8h` for `h = 0,1` and columns `l%8 + 8w` for `w = 0,1,2,3` within that tile, using integer division. Each in-range cell determines a unique block, lane, `h` and `w` by quotient and remainder.
- Accumulate in original depth order in spans of 32. For a complete tile each active lane reads two row and four column values per depth instead of two per cell. Tail predication and irregular shapes can reduce the advantage.

## Reproduction

From the repository root, Python 3.11+ can reproduce source selection, check the published PTX and re-evaluate the stored host observations. For a fresh build supply Clang with the CUDA front end and host sanitizers and an LLVM `llc` with NVPTX support. The checked-in assembly was generated with LLVM 21.1.8 for `sm_80` and PTX 7.0. Different compiler output may need additional interpreter support and must fail closed.

```sh
python3 -m tiles.generate --out scratch/candidates
diff -ru examples/tiles scratch/candidates
python3 -m tiles.verify
python3 -m tiles.verify --llc /path/to/llc --work scratch/build-tiles --out scratch/newtiles
python3 -m tiles.digits --out scratch/digits
python3 -m tiles.digits --recompute scratch/digits/raw.json --out scratch/repriced
diff scratch/digits/payback.json scratch/repriced/payback.json
```

The [14 paired PTX cases](../traces/tiles/checks.json) executed 97,852 input word loads for tiles and 220,264 for flat code at the same 64 threads and eight outputs per lane. Four cases needed more lane instructions. Instruction and word counts do not model coalescing, caches, occupancy or wall time. The [36 instrumented checks and 41 paired host rounds](../traces/tiles/host-results.json) include simple compiled loops and Accelerate for GEMM. The simple loops give a misleading impression of the benefit. The [digit application](../examples/digits/README.md) adds a column-oriented loop and a vendor implementation of squared distance using matrix multiplication. The [pilot](../traces/digits/pilot) records the development checkout separately. No host or interpreted result contributes to GPU coverage.
