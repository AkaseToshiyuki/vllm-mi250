#include <hip/hip_runtime.h>
using P=short __attribute__((ext_vector_type(2)));
using F=float __attribute__((ext_vector_type(4)));
using V=unsigned __attribute__((ext_vector_type(4)));
using U=unsigned;
template<int D,int TILE,int SW>
__global__ __launch_bounds__(64)
void route51(const V* x,const V* w,float* y,int m,int n){
    U lane=threadIdx.x, col=blockIdx.x*TILE+lane%TILE;
    U start=blockIdx.y*(256/TILE)+lane/TILE*4;
    U row=min(start+lane%4,(U)m-1);
    const V* xx=x+row*640;
    const V* ww=w+(col/16)*16*640+(col%16);
    F acc={};
    struct Packet{ V a[D], b[D]; };
    auto load=[&](Packet& p,int i){
        #pragma unroll
        for(int j=0;j<D;j++){
            p.a[j]=xx[i+j];p.b[j]=ww[(i+j)*16];
        }
    };
    auto use=[&](Packet& p){
        #pragma unroll
        for(int j=0;j<D;j++){
            #pragma unroll
            for(int k=0;k<4;k++){
                U a=p.a[j][k], b=p.b[j][k];
                acc=__builtin_amdgcn_mfma_f32_4x4x2bf16(__builtin_bit_cast(P,a),__builtin_bit_cast(P,b),acc,0,0,0);
            }
        }
    };
    static_assert(640%(2*D)==0);
    Packet a,b;load(a,0);
    #pragma unroll 1
    for(int i=D;i<640-D;i+=D*2){
        load(b,i);
        if constexpr(SW)__builtin_amdgcn_sched_barrier(0);
        use(a);load(a,i+D);
        if constexpr(SW)__builtin_amdgcn_sched_barrier(0);
        use(b);
    }
    load(b,640-D);use(a);use(b);
    #pragma unroll
    for(int j=0;j<4;j++)if(start+j<m)y[(start+j)*n+col]=acc[j];
}

extern "C" int mi250_gate_v2(const V*x,const V*w,float*y,int m,int n,hipStream_t st){
    if(m<1 || m>32 || (n!=128 && n!=384 && n!=1024))return -1;
    route51<10,16,1><<<dim3(n/16,(m+15)/16),64,0,st>>>(x,w,y,m,n);
    return int(hipGetLastError());
}
