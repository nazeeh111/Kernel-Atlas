#define OP 5
#define BLOCK 128
#define WIDTH 8
#define STRIPED 1
// One output owner per cell. The host checker compiles this same lane function.
// A and B have logical element stride s, C is contiguous. See kernels/README.md.
#ifdef __CUDACC__
#define ATLAS_FN __device__ __forceinline__
#else
#include <cmath>
#define ATLAS_FN inline
#endif

template<int Op, int Block, int W, int Striped>
ATLAS_FN void atlas_lane(const float* x, const float* y, float* z,
                         int m, int n, int k, int s, int group, int lane) {
    int start = group * Block * W + (Striped ? lane : lane * W);
    int index[W], row[W], col[W];
    float accum[W] = {};
    #pragma unroll
    for (int j=0; j<W; ++j) {
        index[j] = start + (Striped ? j * Block : j);
        row[j] = index[j] / n;
        col[j] = index[j] % n;
    }
    if constexpr (Op < 2) {
        for (int p=0; p<k; ++p) {
            #pragma unroll
            for (int j=0; j<W; ++j) {
                if (row[j] < m) {
                    float a = x[(row[j]*k+p)*s], b = y[(p*n+col[j])*s];
                    if constexpr (Op == 0) accum[j] += a*b;
                    else { float d = a-b; accum[j] += d*d; }
                }
            }
        }
    }
    #pragma unroll
    for (int j=0; j<W; ++j) {
        int i = index[j];
        if (i >= m*n) continue;
        #ifdef ATLAS_HIT
        ATLAS_HIT(i);
        #endif
        if constexpr (Op == 0 || Op == 1) z[i] = accum[j];
        if constexpr (Op == 2) z[i] = 0.625f*x[i*s] + 0.375f*y[i*s];
        if constexpr (Op == 3) z[i] = x[(col[j]*m+row[j])*s];
        if constexpr (Op == 4) z[i] = fmaxf(0.0f, x[i*s]+y[col[j]*s]);
        if constexpr (Op == 5) {
            float a=x[i*s], e=expf(-fabsf(a));
            z[i] = a*(a>=0 ? 1.f : e)/(1.f+e)*y[i*s];
        }
    }
}

#ifdef __CUDACC__
extern "C" __global__ void atlas_generated(const float* x, const float* y, float* z,
                                            int m, int n, int k, int s) {
    atlas_lane<OP,BLOCK,WIDTH,STRIPED>(x,y,z,m,n,k,s,blockIdx.x,threadIdx.x);
}
#endif
