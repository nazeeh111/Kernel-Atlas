# Kernel contract

Run `python3 -m atlas emit bias_relu b128w4s > kernel.cu`. The CUDA entry point takes three device pointers (input x, input y and output z, all disjoint FP32) and four positive int32 arguments m, n, k and s. Use the generated BLOCK as blockDim.x and ceil(m n / (BLOCK WIDTH)) blocks in one dimension. Layout s is the physical step in floats for each logical element of either input. Output is a packed row-major m by n matrix. Use the bounds enforced in `Task`. Inputs must be finite, with intermediates and outputs representable in FP32. There is no mixed precision mode.

| Family | x | y | Output at i,j |
|---|---|---|---|
| gemm | m by k | k by n | dot of row i and column j |
| distance | m by k | k by n | squared Euclidean distance of row i and column j |
| axpby | m by n | m by n | 0.625 x + 0.375 y |
| transpose | n by m | unused | x at j,i |
| bias_relu | m by n | n | max(0, x + y[j]) |
| silu_gate | m by n | m by n | SiLU(x) times y |

The width is the number of results per lane. Packed layouts assign consecutive cells to a lane. Striped layouts assign consecutive cells to adjacent lanes. The map within each block is the quotient-remainder bijection of a block-sized rectangle or its transpose. Consecutive blocks partition the flattened output. A predicate guards each tail cell including every inner-product read. No reduction crosses threads. The host checker also counts writes and verifies guard regions.

A generated file is a candidate. Use the evaluator before replacing an incumbent. The CPU harness dispatches the same lane math through a host loop. It cannot check device compilation, memory faults or hardware speed.
