// CPU-only end-to-end transfer test. The generated source is included exactly.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
#include "distance.cu"
static_assert(MODE == 1);
namespace {
constexpr int M=127, N=193, K=64, pad=47;
constexpr float marker=-987654.0f;
#ifdef __APPLE__
constexpr int methods=4;
#else
constexpr int methods=3;
#endif
using Buffer=std::vector<float>;
using Clock=std::chrono::steady_clock;
using Neighbor=std::array<int,M>;
Buffer x(M*K), y(K*N), rows(N*K), ynorm(N);
std::array<int,N> labels;
Neighbor truth;
Buffer expected(M*N);

void read_and_check() {
    for(int a=0;a<N+M;++a){
        for(int p=0;p<K;++p) {
            int pixel=-1;
            if(!(std::cin>>pixel) || pixel<0 || pixel>16) throw 1;
            if(a<N) {
                y[p*N+a]=rows[a*K+p]=float(pixel);
                ynorm[a]+=float(pixel*pixel);
            } else x[(a-N)*K+p]=float(pixel);
        }
        int target=-1;
        if(!(std::cin>>target) || target<0 || target>9) throw 1;
        if(a<N) labels[a]=target; else truth[a-N]=target;
    }
    std::string extra;
    if(std::cin>>extra) throw 1;
    for(int i=0;i<M;i++) for(int j=0;j<N;j++) {
        int exact=0;
        for(int p=0;p<K;p++){
            int diff=int(x[i*K+p])-int(rows[j*K+p]);
            exact+=diff*diff;
        }
        expected[i*N+j]=float(exact);
    }
}

__attribute__((noinline)) void infer(int impl,float *out,Neighbor &ids,Neighbor &predictions) {
    if(impl==0) {
        for(int i=0;i<M;++i) for(int j=0;j<N;++j) {
            float sum=0;
            for(int p=0;p<K;++p){
                float d=x[i*K+p]-rows[j*K+p];
                sum+=d*d;
            }
            out[i*N+j]=sum;
        }
    } else if(impl==1) {
        // Keeping the candidate index contiguous exposes independent accumulators.
        std::fill_n(out,M*N,0.f);
        for(int i=0;i<M;++i) for(int p=0;p<K;++p) for(int j=0;j<N;++j) {
            float d=x[i*K+p]-y[p*N+j];
            out[i*N+j]+=d*d;
        }
    } else if(impl==2) {
        for(int g=0;g<((M+TILE_M-1)/TILE_M)*((N+TILE_N-1)/TILE_N);g++)
            for(int lane=0;lane<LANES_M*LANES_N;lane++)
                tile_lane<MODE,TILE_M,TILE_N,TILE_K,LANES_M,LANES_N>(
                    x.data(),y.data(),out,M,N,K,1,g,lane);
    }
#ifdef __APPLE__
    else if(impl==3) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,M,N,K,-2.f,
                    x.data(),K,y.data(),N,0.f,out,N);
        for(int i=0;i<M;i++){
            float norm=0;
            for(int p=0;p<K;p++) norm+=x[i*K+p]*x[i*K+p];
            for(int j=0;j<N;j++) out[i*N+j]+=norm+ynorm[j];
        }
    }
#endif
    else throw 2;
    for(int i=0;i<M;i++) {
        const float* first=out+i*N;
        int best=int(std::min_element(first,first+N)-first);
        ids[i]=best;
        predictions[i]=labels[best];
    }
}

int execute(int rounds,unsigned seed) {
    read_and_check();
    auto x0=x,y0=y,a0=rows,b0=ynorm;
    Buffer storage(M*N+2*pad,marker);
    float *out=storage.data()+pad;
    Neighbor ids{},predictions{};
    std::array<int,methods> order;
    std::iota(order.begin(),order.end(),0);
    std::mt19937 rand(seed);
    int correct=0;
    std::cout<<std::setprecision(13)<<"{\"rounds\":[";
    unsigned verified=0;
    for(int r=-6;r<rounds;r++) {
        std::shuffle(order.begin(),order.end(),rand);
        if(r>=0) std::cout<<(r?",[":"[");
        for(int idx=0;idx<methods;idx++){
            int impl=order[idx];
            std::fill_n(out,M*N,marker);
            ids.fill(-1); predictions.fill(-1);
            auto a=Clock::now();
            infer(impl,out,ids,predictions);
            auto b=Clock::now();
            double us=std::chrono::duration<double,std::micro>(b-a).count();
            if(!std::equal(expected.begin(),expected.end(),out) || x!=x0 || y!=y0 || rows!=a0 || ynorm!=b0) throw 3;
            for(int j=0;j<pad;j++) if(storage[j]!=marker || out[M*N+j]!=marker) throw 4;
            correct=0;
            for(int i=0;i<M;i++) {
                auto first=expected.begin()+i*N;
                int best=int(std::min_element(first,first+N)-first);
                if(ids[i]!=best || predictions[i]!=labels[best]) throw 5;
                correct+=predictions[i]==truth[i];
            }
            ++verified;
            if(r>=0) std::cout<<(idx?",[":"[")<<impl<<","<<us<<"]";
        }
        if(r>=0) std::cout<<"]";
    }
    std::cout<<"],\"verified_calls\":"<<verified<<",\"correct_labels\":"<<correct<<",\"neighbors\":[";
    for(int j=0;j<M;j++) std::cout<<(j?",":"")<<ids[j];
    std::cout<<"]}\n";
    return 0;
}
}
int main(int argc,char** argv) {
    try {
        if(argc!=3) return 8;
        int n=std::stoi(argv[1]);
        if(n!=0 && n!=41) return 9;
        return execute(n,unsigned(std::stoul(argv[2])));
    } catch(int code){std::cerr<<"failed digit check "<<code<<"\n";return code;}
}
