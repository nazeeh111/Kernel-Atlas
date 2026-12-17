// A second, exact oracle for representable FP32 boundary values.
// Link this file with the lane functions lowered from CUDA device IR.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include "prototypes.h"

using Fn = void (*)(const float*, const float*, float*, int, int, int, int);
struct Entry { int op; const char* name; Fn run; };
static int launched;
static Entry entries[] = {
#include "registry.inc"
};

using Buffer = std::vector<float>;
constexpr int M = 17, N = 127, Size = M*N, Pad = 53;
constexpr float Sentinel = -0x1.e71f6ap+58f;
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
constexpr float largest = std::numeric_limits<float>::max();
constexpr float small = std::numeric_limits<float>::denorm_min();

uint32_t bits(float v) {
    uint32_t result;
    std::memcpy(&result, &v, sizeof(v));
    return result;
}

float stimulus(int op, int i) {
    // Avoid accidental underflow in a product used for an exact comparison.
    constexpr float copy[] = {0.f,-0.f,small,-small,0x1p-126f,-0x1p-126f,
        0x1.fffffcp-127f,0x1.000002p+0f,0x1.fffffep-1f,1.f,-1.f,
        0x1p+127f,-0x1p+127f,largest,-largest};
    constexpr float square[] = {0.f,-0.f,0x1p-74f,-0x1p-74f,0x1p-63f,
        -0x1p-63f,0x1p-24f,0x1p+0f,-0x1p+0f,0x1p+62f,0x1p+63f,-0x1p+63f};
    constexpr float mix[] = {0.f,-0.f,0x1p-146f,-0x1p-146f,0x1p-126f,
        -0x1p-126f,-0x1p-32f,0x1p-3f,1.f,-1.f,0x1p+127f,-0x1p+127f};
    constexpr float gate[] = {0.f,-0.f,0x1p-148f,-0x1p-148f,0x1p-126f,-0x1p-126f,
        0x1p-52f,-0x1p-52f,128.f,-128.f,1024.f,-1024.f,largest,-largest};
    if (op == 1) return square[i % std::size(square)];
    if (op == 2) return mix[i % std::size(mix)];
    if (op == 5) return gate[i % std::size(gate)];
    return copy[i % std::size(copy)];
}

float exact(int op, int out, int stride, const Buffer& x, const Buffer& y) {
    int row = out / N, col = out % N;
    if (op == 3) return x[stride * (col * M + row)];
    double a = x[stride * (op < 2 ? row : out)];
    if (op == 0) return static_cast<float>(a * y[col*stride]);
    if (op == 1) return static_cast<float>(a * a);
    if (op == 2) return static_cast<float>(5.0 * a / 8.0);
    if (op == 4) return static_cast<float>(std::max(0.,a));
    // Only the small-signal and saturated limits are sampled for SiLU.
    const double z = a >= 128 ? a : a <= -128 ? 0. : 0.5 * a;
    return static_cast<float>(z * y[out*stride]);
}

void check(const Entry& e, int stride) {
    const int op=e.op;
    const int nx=op < 2 ? M : Size;
    const int ny=op < 2 || op == 4 ? N : op == 3 ? 1 : Size;
    const float hole = std::numeric_limits<float>::quiet_NaN();
    Buffer x((nx-1)*stride+1,hole), y((ny-1)*stride+1,hole), z(Size + 2*Pad,Sentinel);
    for (int i=0; i<nx; ++i) x[stride*i]=stimulus(op,i);
    for (int i=0; i<ny; ++i) y[stride*i]=(op==0 || op==5) ? (i%2?-1.f:1.f) : 0.f;
    const Buffer oldx=x, oldy=y;
    std::fill(z.begin()+Pad,z.end()-Pad,hole);
    launched=-1;
    e.run(x.data(),y.data(),z.data()+Pad,M,N,1,stride);
    if (std::memcmp(x.data(),oldx.data(),x.size()*sizeof(float)) ||
        std::memcmp(y.data(),oldy.data(),y.size()*sizeof(float)))
        throw std::runtime_error("input mutation");
    for (int i=0; i<Pad; ++i)
        if (z[i]!=Sentinel || z[Size+Pad+i]!=Sentinel) throw std::runtime_error("guard");
    int subnormal=0, high=0, zero=0;
    for (int i=0; i<Size; ++i) {
        float wanted=exact(op,i,stride,x,y), observed=z[Pad+i];
        if (!std::isfinite(wanted) || !std::isfinite(observed) ||
            (bits(wanted)!=bits(observed) && !(op!=3 && wanted==0.f && observed==0.f))) {
            std::cerr << op << " " << e.name << " stride=" << stride << " cell=" << i
                      << " wanted=" << std::hex << bits(wanted) << " got=" << bits(observed) << "\n";
            throw std::runtime_error("non-exact boundary comparison");
        }
        if (wanted==0.f) ++zero;
        else if (std::abs(wanted)<std::numeric_limits<float>::min()) ++subnormal;
        if (std::abs(wanted)>=0x1p+120f) ++high;
    }
    if (!subnormal || !zero || !high) throw std::runtime_error("missing numerical class");
    std::cout << "{\"operator\":" << op << ",\"code\":\"" << e.name << "\",\"dispatch\":"
              << launched << ",\"stride\":" << stride << ",\"cells\":" << Size
              << ",\"subnormal\":" << subnormal << ",\"zero\":" << zero
              << ",\"large\":" << high << ",\"guards\":true,\"inputs_intact\":true}\n";
}
int main() try {
    for (const auto& e: entries) for (int s=1; s<=3; ++s) check(e,s);
    return 0;
} catch(const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 3;
}
