// SPDX-License-Identifier: Apache-2.0
// gfx90a BF16 x BF16, exactly ordered FP32 accumulation and one BF16 write.
#include <hip/hip_runtime.h>
using u=unsigned;
using h=unsigned short;
using S4=short __attribute__((ext_vector_type(4)));
using F4=float __attribute__((ext_vector_type(4)));
using U2=u __attribute__((ext_vector_type(2)));
using U4=u __attribute__((ext_vector_type(4)));
#define ID __device__ __forceinline__
#define mf __builtin_amdgcn_mfma_f32_16x16x16bf16_1k
struct Pair { S4 a,b; };
ID Pair get8(const h* p) {return __builtin_bit_cast(Pair,*reinterpret_cast<const U4*>(p));}
ID S4 get4(const h* p) {return __builtin_bit_cast(S4,*reinterpret_cast<const U2*>(p));}
ID h bf(float f) {
  u x=__builtin_bit_cast(u,f);
  return ((x & 0x7fffffffu)>0x7f800000u)?0x7fc0:((x+0x7fffu+((x>>16)&1u))>>16);
}
template<int K,int N,int MT,int NT,int PACK,int UN,int PIPE=0>
ID
void project(const h* __restrict__ X,const h* __restrict__ W,h* __restrict__ O,u bid,u M,u smask,u period,const u* phase=nullptr) {
    u lane=threadIdx.x%64, r=lane%16,g=lane/16;
    u nt=(bid*blockDim.x+threadIdx.x)/64;
    if(nt>=N/(NT*16))return;
    if(phase) O += (128*5120 + 16*5120 + (*phase)*48*5120);
    u y=blockIdx.y*16*MT;
    constexpr int steps=K/32-(K%64!=0);
    const u start=PIPE==3?0:((y/period)&smask)*4;
    F4 v[MT][NT]={};
    const h* xr[MT];
    #pragma unroll
    for(int m=0;m<MT;m++) xr[m]=X+((y+16*m+r<M)?y+16*m+r:0)*K;
    struct Batch { Pair x[UN][MT],w[UN][NT]; };
    auto load=[&](Batch& pack,int k){
        auto& w=pack.w;
        auto& x=pack.x;

        #pragma unroll
        for(int z=0;z<UN;z++){
            u t=k+z+start;
            if(t>=steps)t-=steps;
            #pragma unroll
            for(int n=0;n<NT;n++){
                u nb=nt*NT+n;
                if constexpr(PACK) w[z][n]=get8(W+nb*16*K+t*512+lane*8);
                else w[z][n]=get8(W+(nb*16+r)*K+t*32+g*8);
            }
            #pragma unroll
            for(int m=0;m<MT;m++)x[z][m]=get8(xr[m]+t*32+g*8);
        }
    };
    auto apply=[&](const Batch& pack){
        auto& w=pack.w;
        auto& x=pack.x;
        #pragma unroll
        for(int z=0;z<UN;z++){
            #pragma unroll
            for(int m=0;m<MT;m++){
                #pragma unroll
                for(int n=0;n<NT;n++){
                    v[m][n]=mf(x[z][m].a,w[z][n].a,v[m][n],0,0,0);
                    v[m][n]=mf(x[z][m].b,w[z][n].b,v[m][n],0,0,0);
                }
            }
        }
    };
    if constexpr(PIPE==1||PIPE==3){
        static_assert(steps%(2*UN)==0);
        Batch a,b;
        load(a,0);
        #pragma unroll 1
        for(int k=UN;k<steps-UN;k+=2*UN){
            load(b,k); apply(a);
            load(a,k+UN);apply(b);
        }
        load(b,steps-UN);apply(a);apply(b);
    }else{
        #pragma unroll 1
        for(int k=0;k<steps;k+=UN){
            Batch a;load(a,k);apply(a);
        }
    }
    if constexpr(K%64){
        #pragma unroll
        for(int j=0;j<2;j++){
            #pragma unroll
            for(int n=0;n<NT;n++){
                u nb=nt*NT+n;
                auto w=PACK?get4(W+nb*16*K+steps*512+j*256+lane*4):get4(W+(nb*16+r)*K+steps*32+j*16+g*4);
                #pragma unroll
                for(int m=0;m<MT;m++)
                  v[m][n]=mf(get4(xr[m]+steps*32+j*16+g*4),w,v[m][n],0,0,0);
            }
        }
    }
    #pragma unroll
    for(int m=0;m<MT;m++){
        #pragma unroll
        for(int j=0;j<4;j++){
            u row=y+m*16+g*4+j;
            if(row<M){
                #pragma unroll
                for(int n=0;n<NT;n++)
                    O[row*N+(nt*NT+n)*16+r]=bf(v[m][n][j]);
            }
        }
    }
}


#include <hip/hip_runtime.h>
using P=short __attribute__((ext_vector_type(2)));
using F=float __attribute__((ext_vector_type(4)));
using V=unsigned __attribute__((ext_vector_type(4)));
using U=unsigned;
template<int D,int TILE,int SW>
ID
void route51(const V* x,const V* w,float* y,int m,int n,U bid){
    U lane=threadIdx.x, col=bid*TILE+lane%TILE;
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


// Disjoint waves consume the SAME row on one stream, preserving the original
// dot-product orders, FP32 router output and one RNE conversion in the MLP.
template<int N,int DEPTH,int UN,bool R,bool ALT>
__global__ __launch_bounds__(64) void joint(const h* x,const h* w,const V* g,h* up,float* route,u m,u n) {
    u bid=blockIdx.x;
    u nr=n/16;
    u np=N/16;
    if constexpr(ALT){
        u paired=2*min(np,nr);
        if (bid<paired)bid=bid%2?nr+bid/2:bid/2;
        else if(nr>np)bid-=np;
    }
    if constexpr(R)bid=(bid+nr)%(np+nr);
    if(bid<nr){
        route51<DEPTH,16,1>(reinterpret_cast<const V*>(x),g,route,m,n,bid);
    }else{
        project<5120,N,1,1,1,UN,3>(x,w,up,bid-nr,m,0,16,nullptr);
    }
}
extern "C" int dual(hipStream_t stream,const h*x,const h*w,const V*g,h*up,float*route,u m,u n,u width,u cfg){
    if(!m||m>16||!(n==128||n==384||n==1024)||!(width==576||width==1792))return -1;
    dim3 grid((width+n)/16,1);
    #define CALL(ID,D,U,R,A) if(cfg==ID){if(width==576){joint<576,D,U,R,A><<<grid,64,0,stream>>>(x,w,g,up,route,m,n);}else{joint<1792,D,U,R,A><<<grid,64,0,stream>>>(x,w,g,up,route,m,n);}return int(hipGetLastError());}
    CALL(0,10,16,false,false)
    CALL(1,10,16,true,false)
    CALL(2,10,16,false,true)
    CALL(3,10,8,false,false)
    CALL(4,10,8,true,false)
    CALL(5,10,8,false,true)
    CALL(6,8,8,false,false)
    CALL(7,8,10,false,true)
    CALL(8,10,10,false,false)
    return -2;
}
