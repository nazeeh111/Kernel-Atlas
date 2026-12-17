// Full, serial, inference-only application for a functional CPU transfer.
// Includes the two standalone CUDA candidates in host-lane mode.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

constexpr int M = 512, N = 1024, K = 128, Cells = M * N;
using Buffer = std::vector<float>;
using Clock = std::chrono::steady_clock;

template<int B, int W, typename F>
inline void run_lanes(const float* x, const float* y, float* z, F entry) {
    for (int g = 0; g < (Cells + B * W - 1) / (B * W); ++g)
        for (int lane = 0; lane < B; ++lane)
            entry(x, y, z, M, N, 1, 1, g, lane);
}

namespace bias {
#include "bias_relu.cu"
void apply(const float* x, const float* y, float* z) {
    run_lanes<BLOCK, WIDTH>(x, y, z, atlas_lane<OP, BLOCK, WIDTH, STRIPED>);
}
#undef STRIPED
#undef WIDTH
#undef BLOCK
#undef OP
#undef ATLAS_FN
}
namespace gate {
#include "silu_gate.cu"
void apply(const float* x, const float* y, float* z) {
    run_lanes<BLOCK, WIDTH>(x, y, z, atlas_lane<OP, BLOCK, WIDTH, STRIPED>);
}
#undef STRIPED
#undef WIDTH
#undef BLOCK
#undef OP
#undef ATLAS_FN
}

#ifdef __APPLE__
constexpr std::array<const char*, 4> names{"compiled", "fused", "generated", "accelerate"};
#else
constexpr std::array<const char*, 3> names{"compiled", "fused", "generated"};
#endif

struct Inputs {
    Buffer x = Buffer(M * K), w = Buffer(K * N), residual = Buffer(Cells),
           bias = Buffer(N), scale = Buffer(Cells);
    explicit Inputs(std::mt19937& rng) {
        auto fill = [&](Buffer& target, float radius) {
            std::uniform_real_distribution<float> dist(-radius, radius);
            for (auto& v : target) v = dist(rng);
        };
        fill(x, .25f); fill(w, .25f); fill(residual, 1.f);
        fill(bias, 1.f); fill(scale, 1.f);
        // Include saturation, small values and exact zero outputs.
        bias[0] = 1000.f; bias[1] = -1000.f; bias[2] = 0x1p-24f;
        for (int i = 0; i < Cells; i += 2053) scale[i] = 0.f;
    }
    bool same(const Inputs& other) const {
        return x == other.x && w == other.w && residual == other.residual
            && bias == other.bias && scale == other.scale;
    }
};

struct Oracle {
    std::vector<double> y = std::vector<double>(Cells), bound = std::vector<double>(Cells);
    explicit Oracle(const Inputs& d) {
        // Accumulate products and their absolute sum independently in FP64.
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < K; ++k) {
                const double a = d.x[r * K + k];
                for (int c = 0; c < N; ++c) {
                    const double prod = a * d.w[k * N + c];
                    y[r * N + c] += prod;
                    bound[r * N + c] += std::abs(prod);
                }
            }
        }
        for (int i = 0; i < Cells; ++i) {
            double z = .625 * y[i] + .375 * d.residual[i] + d.bias[i % N];
            z = std::max(0., z);
            y[i] = (z / (1. + std::exp(-z))) * d.scale[i];
            // Propagate the GEMM tolerance through lerp, ReLU and SiLU.
            bound[i] = 2e-5 + 3e-5 * std::abs(y[i]) +
                1.11 * .625 * std::abs(d.scale[i]) * (K + 1) * 0x1p-23 * bound[i];
        }
    }
    double check(const Buffer& output) const {
        double largest = 0;
        for (int i = 0; i < Cells; ++i) {
            double e = std::abs(output[i] - y[i]) / bound[i];
            if (!std::isfinite(e) || e > 1.) throw std::runtime_error("FP64 oracle mismatch");
            largest = std::max(largest, e);
        }
        return largest;
    }
};

struct Block {
    // Preallocate every intermediate so that allocator costs cannot select a winner.
    Buffer linear = Buffer(Cells), residual = Buffer(Cells), relu = Buffer(Cells),
           out = Buffer(Cells), scratch = Buffer(Cells);
    void run(const Inputs& d, int variant) {
#ifdef __APPLE__
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                    1.f, d.x.data(), K, d.w.data(), N, 0.f, linear.data(), N);
#else
        std::fill(linear.begin(), linear.end(), 0.f);
        for (int i = 0; i < M; ++i)
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < N; ++j)
                    linear[i*N+j] += d.x[i*K+k] * d.w[k*N+j];
#endif
        if (variant == 1) {
            for (int i = 0; i < Cells; ++i) {
                float v = .625f * linear[i] + .375f * d.residual[i];
                float z = std::max(0.f, v + d.bias[i % N]);
                out[i] = (z / (1.f + std::exp(-z))) * d.scale[i];
            }
            return;
        }
#ifdef __APPLE__
        if (variant == 3) {
            float a = .625f, b = .375f, zero = 0;
            vDSP_vsmsma(linear.data(), 1, &a, d.residual.data(), 1, &b, residual.data(), 1, Cells);
            for (int row = 0; row < M; ++row)
                vDSP_vadd(residual.data() + row*N, 1, d.bias.data(), 1,
                          relu.data() + row*N, 1, N);
            vDSP_vthr(relu.data(), 1, &zero, relu.data(), 1, Cells);
            vDSP_vneg(relu.data(), 1, scratch.data(), 1, Cells);
            int count = Cells;
            vvexpf(residual.data(), scratch.data(), &count);
            for (int i = 0; i < Cells; ++i)
                out[i] = relu[i] / (1.f + residual[i]) * d.scale[i];
            return;
        }
#endif
        for (int i = 0; i < Cells; ++i)
            residual[i] = .625f * linear[i] + .375f * d.residual[i];
        if (variant == 2) {
            bias::apply(residual.data(), d.bias.data(), relu.data());
            gate::apply(relu.data(), d.scale.data(), out.data());
        } else {
            for (int i = 0; i < Cells; ++i)
                relu[i] = std::max(0.f, residual[i] + d.bias[i % N]);
            for (int i = 0; i < Cells; ++i)
                out[i] = relu[i] / (1.f + std::exp(-relu[i])) * d.scale[i];
        }
    }
};

volatile float sink;

int main(int argc, char** argv) try {
    if (argc != 3) return 1;
    auto seed = static_cast<uint32_t>(std::stoul(argv[1]));
    const int repetitions = std::stoi(argv[2]);
    if (repetitions < 0 || repetitions > 1000) return 2;
    std::mt19937 rng(seed);
    const Inputs data(rng), backup(data);
    Oracle oracle(data);
    Block block;
    std::array<int, names.size()> order{};
    std::array<double, names.size()> errors{};
    for (size_t i = 0; i < names.size(); ++i) {
        order[i] = static_cast<int>(i);
        std::fill(block.out.begin(), block.out.end(), std::numeric_limits<float>::quiet_NaN());
        block.run(data, order[i]);
        errors[i] = oracle.check(block.out);
    }
    std::cout << std::setprecision(15) << "{\"seed\":" << seed
              << ",\"cells\":" << Cells << ",\"error_over_bound\":{";
    for (size_t i = 0; i < names.size(); ++i) {
        std::cout << (i ? ",\"" : "\"") << names[i] << "\":" << errors[i];
    }
    std::cout << "},\"rounds\":[";
    if (repetitions > 0) {
        for (int j = 0; j < 5; ++j) for (int i : order) block.run(data, i);
    }
    for (int j = 0; j < repetitions; ++j) {
        std::shuffle(order.begin(), order.end(), rng);
        std::cout << (j ? ",[" : "[");
        for (size_t k = 0; k < names.size(); ++k) {
            const int i = order[k];
            auto begin = Clock::now();
            block.run(data, i);
            auto finish = Clock::now();
            double us = std::chrono::duration<double, std::micro>(finish - begin).count();
            sink = block.out[(j * 1619) % Cells];
            if (!(us > 0 && std::isfinite(us))) return 3;
            // Recheck all outputs outside of the timed region after every trial.
            oracle.check(block.out);
            std::cout << (k ? ",[\"" : "[\"") << names[i] << "\"," << us << "]";
        }
        std::cout << "]";
    }
    if (!data.same(backup)) throw std::runtime_error("input mutation");
    std::cout << "],\"inputs_intact\":true}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 4;
}
