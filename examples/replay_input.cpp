// Execute an allowlisted FP32 candidate on caller-supplied arrays under host sanitizers.
// The Python driver writes selected.cu only after regenerating the campaign.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

static std::vector<std::uint32_t> hits;
#define ATLAS_HIT(i) (++hits.at(i))
#include "selected.cu"

namespace {
using Floats = std::vector<float>;
constexpr int padding = 37;
constexpr float guard = -0x1.bce72ap+76f;
constexpr int m = INPUT_ROWS;
constexpr int n = INPUT_COLS;
constexpr int k = INPUT_INNER;
constexpr int s = INPUT_STRIDE;
constexpr int count = m * n;

bool read_array(Floats& storage, int length) {
    std::vector<float> data(length);
    if (!std::cin.read(reinterpret_cast<char*>(data.data()), length * sizeof(float)))
        return false;
    storage.assign(padding * 2 + (length - 1) * s + 1, guard);
    for (int j = 0; j < length; ++j) {
        if (!std::isfinite(data[j])) return false;
        storage[padding + j * s] = data[j];
    }
    return true;
}

double expected(const float* x, const float* y, int index, double& scale) {
    int i = index / n;
    int j = index % n;
    if constexpr (OP == 0 || OP == 1) {
        double result = 0.;
        for (int q = 0; q < k; ++q) {
            double a = x[s * (i * k + q)];
            double b = y[s * (q * n + j)];
            if constexpr (OP == 0) {
                result += a * b;
                scale += std::abs(a * b);
            } else {
                result += (a - b) * (a - b);
            }
        }
        return result;
    }
    if constexpr (OP == 3) return x[(j * m + i) * s];
    const double a = x[s * index];
    if constexpr (OP == 2) return .625 * a + .375 * y[s * index];
    if constexpr (OP == 4) return std::max(0., a + y[s * j]);
    return (a / (1. + std::exp(-a))) * y[s * index];
}
} // namespace

int main() {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    static_assert(OP >= 0 && OP < 6 && m > 0 && n > 0 && s > 0 && k > 0);
    constexpr int nx = OP < 2 ? m * k : count;
    constexpr int ny = OP < 2 ? k * n : (OP == 4 ? n : (OP == 3 ? 1 : count));
    Floats a, b;
    if (!read_array(a, nx) || !read_array(b, ny) || std::cin.peek() != EOF) return 2;
    const auto old_a = a;
    const auto old_b = b;
    Floats out(count + padding * 2, guard);
    const auto* x = a.data() + padding;
    const auto* y = b.data() + padding;
    auto* z = out.data() + padding;
    hits.assign(count, 0);
    constexpr int blocks = (count + BLOCK * WIDTH - 1) / (BLOCK * WIDTH);
    for (int g = 0; g < blocks; ++g)
        for (int l = 0; l < BLOCK; ++l)
            atlas_lane<OP, BLOCK, WIDTH, STRIPED>(x, y, z, m, n, k, s, g, l);
    if (std::memcmp(a.data(), old_a.data(), a.size() * sizeof(float)) ||
        std::memcmp(b.data(), old_b.data(), b.size() * sizeof(float))) return 3;
    for (int j = 0; j < padding; ++j)
        if (out[j] != guard || out[count + padding + j] != guard) return 4;
    double largest = 0.;
    for (int j = 0; j < count; ++j) {
        if (hits[j] != 1 || !std::isfinite(z[j])) return 5;
        double scale = 0.;
        const double ref = expected(x, y, j, scale);
        double bound = 2.e-5 + 3.e-5 * std::abs(ref);
        if constexpr (OP == 0) bound += scale * (k + 1) * 0x1p-23;
        double relative = std::abs(z[j] - ref) / bound;
        if (!std::isfinite(relative) || relative > 1.) return 6;
        largest = std::max(largest, relative);
    }
    const int identity = ((OP * 512 + BLOCK) * 16 + WIDTH) * 2 + STRIPED;
    std::cerr << std::setprecision(17) << identity << " " << blocks << " " << largest << "\n";
    std::cout.write(reinterpret_cast<const char*>(z), count * sizeof(float));
    return std::cout.good() ? 0 : 7;
}
