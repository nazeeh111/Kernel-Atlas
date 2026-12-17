# Precision at the FP32 boundaries

This diagnostic uses 17 by 127 outputs and input strides of one, two and three. Every shape has a partial final thread block. The oracle uses powers of two, copies, exact affine transformations and saturated activation values. The inputs span signed zeros, subnormal numbers, the normal boundary, values neighboring one, and large finite magnitudes. Matrix tests use depth one to isolate rounding. The squared distances use safe input powers whose squares are representable. Zero signs are equivalent for arithmetic outputs and compared bit-for-bit in transposition. The test is deliberately strict on its chosen inputs. It does not imply that all floating-point implementations are bit-exact on arbitrary inputs.

[The harness](../../tests/boundaries.cpp) checks guards and input bytes. Unused padding is initialized with NaNs. Every logical output must match the analytic FP32 result. The address and undefined-behavior sanitizers instrument the harness. The independently lowered lane object is separate. Device safety still requires the CUDA runtime checks.

The order of entry points in [this build](boundary.ptx.gz) is lexical. The original [catalog](../ptx/catalog.ptx.gz) follows schedule enumeration order. File hashes differ. The verifier binds both hashes and compares every function body after stripping comments, collapsing white space and removing only the emission ordinal in each basic block label. All 126 instruction bodies match.

```sh
python3 scripts/boundaries.py --recompute traces/boundaries/cases.json.gz --out scratch/boundary-report
python3 scripts/boundaries.py --llc /path/to/llc --out scratch/new-boundaries
```

The first command needs only Python. The second uses Clang with the CUDA front end and LLVM's NVPTX backend. Other compiler versions can legitimately produce different instructions. No CUDA SDK or weights are distributed.
