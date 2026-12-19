#define MODE 0
#define TILE_M 16
#define TILE_N 32
#define TILE_K 32
#define LANES_M 8
#define LANES_N 8
// Compile one specialization per translation unit. Rows and columns must
// follow the FP32 contract in kernels/README.md. Grid dimensions in tiles/README.md.
#ifdef __CUDACC__
#define TILE_FN __device__ __forceinline__
#else
#define TILE_FN inline
#endif
#ifndef WRITE_TILE
#define WRITE_TILE(i, v) z[i] = (v)
#endif

// Lane-local outer products. No shared memory, atomics, or synchronization.
template<int Mode, int TM, int TN, int TK, int RM, int RN>
TILE_FN void tile_lane(const float* __restrict x, const float* __restrict y,
                        float* __restrict z, int m, int n, int k, int s,
                        int group, int lane) {
    static_assert(Mode == 0 || Mode == 1, "unknown operator");
    static_assert(TM % RM == 0 && TN % RN == 0, "incomplete tile");
    constexpr int H = TM / RM, W = TN / RN;
    const int columns = (n + TN - 1) / TN;
    const int row = (group / columns) * TM + lane / RN;
    const int col = (group % columns) * TN + lane % RN;
    if (row >= m || col >= n) return;
    float accum[H][W] = {};
    for (int p0 = 0; p0 < k; p0 += TK) {
        const int stop = p0 + TK < k ? p0 + TK : k;
        #pragma unroll 1
        for (int p = p0; p < stop; ++p) {
            float a[H], b[W];
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                int r = row + RM * h;
                a[h] = r < m ? x[(r * k + p) * s] : 0.f;
            }
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                int c = col + RN * w;
                b[w] = c < n ? y[(p * n + c) * s] : 0.f;
            }
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    if constexpr (Mode == 0) {
                        accum[h][w] += a[h] * b[w];
                    } else {
                        const float d = a[h] - b[w];
                        accum[h][w] += d*d;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        int r = row + RM * h;
        if (r >= m) continue;
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            int c = col + RN * w;
            if (c < n) WRITE_TILE(r*n+c, accum[h][w]);
        }
    }
}

#ifdef __CUDACC__
extern "C" __global__ void atlas_register_tile(const float* x, const float* y, float* z,
                                              int m, int n, int k, int stride) {
    tile_lane<MODE, TILE_M, TILE_N, TILE_K, LANES_M, LANES_N>(
        x,y,z,m,n,k,stride,blockIdx.x,threadIdx.x);
}
#endif
