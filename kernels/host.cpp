// Independent CPU harness. The registry is generated only from enumerated schedules.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <random>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
#ifdef ATLAS_AUDIT
static std::vector<unsigned> hits;
#define ATLAS_HIT(i) ++hits.at(i)
#endif
#include "lane.cuh"
using Floats = std::vector<float>;
using Clock = std::chrono::steady_clock;
using Fn = void(*)(const float*,const float*,float*,int,int,int,int);
static volatile double consume = 0;
static int launched = -1;

template<int Op, int B, int W, int S>
__attribute__((noinline)) void candidate(const float* x, const float* y, float* z,
                                         int m, int n, int k, int s) {
    launched = ((Op*512+B)*16+W)*2+S;
    for (int group=0; group<(m*n+B*W-1)/(B*W); ++group)
        for (int lane=0; lane<B; ++lane)
            atlas_lane<Op,B,W,S>(x,y,z,m,n,k,s,group,lane);
}

struct Entry { int op; const char* key; Fn run; };
static Entry table[] = {
#include "registry.inc"
};

// Separate implementation and indexing, also instantiated in FP64 for the oracle.
template<int O, typename T>
void baseline(const float* __restrict x, const float* __restrict y, T* __restrict z,
              int m,int n,int k,int s) {
    for (int r=0;r<m;++r) for (int c=0;c<n;++c) {
        int i=r*n+c;
        if constexpr (O==0 || O==1) {
            T v=0;
            for(int j=0;j<k;++j){
                T a=x[s*(r*k+j)], b=y[s*(j*n+c)];
                if constexpr(O==0) v+=a*b;
                else v+=(a-b)*(a-b);
            }
            z[i]=v;
        }
        if constexpr (O==2) z[i]=T(.625)*x[i*s]+T(.375)*y[i*s];
        if constexpr (O==3) z[i]=x[(c*m+r)*s];
        if constexpr (O==4) z[i]=std::max(T(0),T(x[i*s])+y[c*s]);
        if constexpr (O==5) {
            T a=x[i*s];
            z[i]=(a/(T(1)+std::exp(-a)))*y[i*s];
        }
    }
}
#define INST(T) {baseline<0,T>,baseline<1,T>,baseline<2,T>,baseline<3,T>,baseline<4,T>,baseline<5,T>}
static Fn compiled[] = INST(float);
using Ref = void(*)(const float*,const float*,double*,int,int,int,int);
static Ref oracle[] = INST(double);

Fn vendor(int op,int s) {
#ifdef __APPLE__
    if(s==1 && op==0) return [](const float* x,const float* y,float* z,int m,int n,int k,int){
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1.f,x,k,y,n,0.f,z,n);
    };
    if(op==2) return [](const float* x,const float* y,float* z,int m,int n,int,int step){
        float a=.625f,b=.375f;
        vDSP_vsmsma(x,step,&a,y,step,&b,z,1,m*n);
    };
    if(s==1 && op==3) return [](const float* x,const float*,float* z,int m,int n,int,int){
        vDSP_mtrans(x,1,z,1,m,n);
    };
    if(op==4) return [](const float* x,const float* y,float* z,int m,int n,int,int step){
        for (int r=0;r<m;++r) vDSP_vadd(x+r*n*step,step,y,step,z+r*n,1,n);
        float zero=0.f;
        vDSP_vthr(z,1,&zero,z,1,m*n);
    };
#endif
    return nullptr;
}

constexpr int pad=37;
constexpr float mark=-0x1.f3a8p+89f;

void print_array(const std::vector<double>& x) {
    std::cout << "[";
    for(size_t i=0;i<x.size();++i) std::cout << (i?",":"") << x[i];
    std::cout << "]";
}

int main() {
    int o,m,n,k,s,pattern,reps;
    unsigned seed;
    std::string key;
    std::cout<<std::setprecision(12);
    while(std::cin>>o>>key>>m>>n>>k>>s>>seed>>pattern>>reps) {
        if(o<0 || o>5 || m<1 || n<1 || k<1 || s<1 || m>65536 || n>65536 ||
           k>2048 || s>3 || std::max(1LL*m*n,1LL*std::max(m,n)*k)*s>(1LL<<26) ||
           pattern<0 || pattern>4 || reps<0 || reps>1000) return 2;
        Fn fn=nullptr;
        for(const Entry& e:table) if(e.op==o && key==e.key) fn=e.run;
        if(!fn) return 3;
        Fn impl[] = {compiled[o],fn,vendor(o,s)};
        int num=impl[2] ? 3 : 2;
        int size=m*n, nx=o<2?m*k:size, ny=o<2?k*n:(o==4?n:(o==3?1:size));
        Floats a(s*(nx-1)+1+2*pad,mark),b(s*(ny-1)+1+2*pad,mark),out(size+2*pad,mark);
        float *x=a.data()+pad,*y=b.data()+pad,*z=out.data()+pad;
        std::mt19937 rng(seed);
        auto fill=[&](float *buf,int count){
            for(int i=0;i<count;++i){
                float q=(int(rng()%8193)-4096)/1024.f;
                if(pattern==1) q=0;
                if(pattern==2) q=(i%2?-1.f:1.f)*((i%5)?64.f:0x1p-24f);
                if(pattern==3) q=(i%11==0 ? 1000.f : (i%3 ? -1000.f : 0.125f));
                if(pattern==4) q=std::ldexp(q,int(rng()%24)-18);
                buf[s*i]=q;
            }
        };
        fill(x,nx); fill(y,ny);
        auto before_a=a, before_b=b;
        std::vector<double> expected(size);
        oracle[o](x,y,expected.data(),m,n,k,s);
        bool safe=true, correct=true, owns=true;
        double max_error=0,max_rel_bound=0;
        launched=-1;
        for(int t=0;t<num;++t) {
            std::fill(out.begin(),out.end(),mark);
#ifdef ATLAS_AUDIT
            hits.assign(size,0);
#endif
            impl[t](x,y,z,m,n,k,s);
#ifdef ATLAS_AUDIT
            if(t==1) owns=std::all_of(hits.begin(),hits.end(),[](unsigned h){return h==1;});
#endif
            safe &= (a==before_a && b==before_b);
            for(int i=0;i<pad;i++) safe &= (out[i]==mark && out[size+pad+i]==mark);
            for(int i=0;i<size;i++) {
                double err=std::abs(expected[i]-z[i]);
                double bound=2.e-5+3.e-5*std::abs(expected[i]);
                // Magnitude-aware forward error for cancellations in FP32 dot products.
                if(o==0) {
                    double scale=0;
                    for(int p=0;p<k;p++) scale+=std::abs(double(x[((i/n)*k+p)*s])*y[(p*n+i%n)*s]);
                    bound+=scale*(k+1)*0x1p-23;
                }
                correct &= (std::isfinite(z[i]) && err<=bound && z[i]!=mark);
                max_error=std::max(max_error,err);
                max_rel_bound=std::max(max_rel_bound,err/bound);
            }
        }
        if(!correct || !safe || !owns || launched<0) {
            std::cerr<<"check failed: op="<<o<<", schedule="<<key<<", seed="<<seed
                     <<", pattern="<<pattern<<", error="<<max_error<<", safe="<<safe<<", owns="<<owns<<"\n";
            return 4;
        }
        std::vector<double> times[2][3];
        if(reps) {
            // A small application: operator followed by row-wise energy reduction.
            auto execute=[&](int t,int app) {
                impl[t](x,y,z,m,n,k,s);
                if(app) {
                    double total=0;
                    for(int r=0;r<m;++r) {
                        float sq=0;
                        for(int c=0;c<n;++c) {float v=z[r*n+c];sq+=v*v;}
                        total+=std::sqrt(sq/n+1.e-6f);
                    }
                    consume=total;
                }
                else consume=z[size/2];
            };
            std::array<int,3> order{0,1,2};
            for(int app=0;app<2;++app) {
                for(int warm=0;warm<6;++warm) for(int t=0;t<num;++t) execute(t,app);
                for(int it=0;it<reps;++it) {
                    std::shuffle(order.begin(),order.begin()+num,rng);
                    for(int pos=0;pos<num;++pos) {
                        int t=order[pos];
                        auto start=Clock::now();
                        execute(t,app);
                        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                        times[app][t].push_back(us);
                    }
                }
            }
        }
        std::cout<<"{\"dispatch\":"<<launched<<",\"max_abs\":"<<max_error
                 <<",\"error_over_bound\":"<<max_rel_bound<<",\"cells\":"<<size
                 <<",\"inputs_intact\":true,\"guards\":true,\"fp32\":true"
#ifdef ATLAS_AUDIT
                 <<",\"unique_writes\":true"
#endif
                 <<",\"timing_us\":{";
        const char* label[]={"compiled","generated","accelerate"};
        for(int app=0;app<2;++app) {
            std::cout<<(app?",\"pipeline\":{":"\"kernel\":{");
            for(int t=0;t<num;++t){
                std::cout<<(t?",\"":"\"")<<label[t]<<"\":";
                print_array(times[app][t]);
            }
            std::cout<<"}";
        }
        std::cout<<"}}\n"<<std::flush;
    }
    return std::cin.eof()?0:5;
}
