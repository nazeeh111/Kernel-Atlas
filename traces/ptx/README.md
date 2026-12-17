# Functional PTX checks

The [catalog](catalog.ptx.gz) contains 126 entry points lowered from the ordered schedule grid to PTX 7.0, targeting SM80. [Per-case results](functional.json.gz) include the input seed, launch dimensions, output and load counts, interpreted instructions, 32-byte sectors touched by lanes of the same warp at a dynamic memory instruction and maximum error divided by its tolerance. Counts have no clock or bandwidth interpretation.

The interpreter handles only instructions in this catalog. It rejects unsupported operations, addresses outside the logical inputs or output, misaligned accesses, incomplete stores and duplicate writes. Its external exponential rounds a host computation to FP32. Actual CUDA builds should use the emitted source so the CUDA toolchain resolves the device math function. A PTX listing containing `__nv_expf` is an intermediate module, not a standalone loadable image.

Run `python3 scripts/ptx.py` to replay the archived module or add `--llc /path/to/llc` to rebuild it with Clang and LLVM's NVPTX backend. The retained source grid was compiled with Apple Clang 21.0.0, the [standalone CUDA declarations](../../kernels/frontend.h) and [LLVM 21.1.8](https://github.com/llvm/llvm-project/releases/tag/llvmorg-21.1.8). The [summary](summary.json) binds the CUDA unit and PTX by digest. No vendor binary, driver or SDK is bundled.
