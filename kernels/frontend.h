// Standalone Clang device front end, without installing NVIDIA's SDK.
// No definition for libdevice expf. Linking of that symbol is a runtime responsibility.
#define __CUDACC__ 1
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __forceinline__ inline __attribute__((always_inline))
#include <__clang_cuda_builtin_vars.h>
extern "C" __device__ float __nv_expf(float);
__device__ __forceinline__ float expf(float x) { return __nv_expf(x); }
__device__ __forceinline__ float fabsf(float x) { return __builtin_fabsf(x); }
__device__ __forceinline__ float fmaxf(float x, float y) { return __builtin_fmaxf(x,y); }
