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
template<int K,int N,int MT,int NT,int PACK,int UN>
__global__ __launch_bounds__(256)
void narrow(const h* __restrict__ X,const h* __restrict__ W,h* __restrict__ O,u M,u smask,u period) {
    u lane=threadIdx.x%64, r=lane%16,g=lane/16;
    u nt=(blockIdx.x*blockDim.x+threadIdx.x)/64;
    if(nt>=N/(NT*16))return;
    u y=blockIdx.y*16*MT;
    constexpr int steps=K/32-(K%64!=0);
    const u start=((y/period)&smask)*4;
    F4 v[MT][NT]={};
    const h* xr[MT];
    #pragma unroll
    for(int m=0;m<MT;m++) xr[m]=X+((y+16*m+r<M)?y+16*m+r:0)*K;
    #pragma unroll
    for(int k=0;k<steps;k+=UN){
        Pair x[UN][MT],w[UN][NT];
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
template<int K,int N,int MT,int NT,int PACK,int UN,int PIPE=0>
__global__ __launch_bounds__(256)
void project(const h* __restrict__ X,const h* __restrict__ W,h* __restrict__ O,u M,u smask,u period,const u* phase=nullptr) {
    u lane=threadIdx.x%64, r=lane%16,g=lane/16;
    u nt=(blockIdx.x*blockDim.x+threadIdx.x)/64;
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


extern "C" int bfop(hipStream_t st,const h* x,const h* w,h* o,u M,u N,u K,u mask,u step,u cfg,u waves,const u* ph) {
    if(!M||M>96||!waves||waves>4||!step||mask>3||(ph&&(N!=5120||(M!=7&&M!=8)||K!=1024)))return -1;
#define GRID(n,nt) dim3((n/(nt*16)+waves-1)/waves,(M+15)/16),waves*64,0,st
#define DOWN(id,nt,un) if(K==288&&N==5120&&cfg==id) {narrow<288,5120,1,nt,1,un><<<GRID(5120,nt)>>>(x,w,o,M,mask,step);return int(hipGetLastError());}
#define WIDE(id,k,n,un,pip) if(K==k&&N==n&&cfg==id) {project<k,n,1,1,1,un,pip><<<GRID(n,1)>>>(x,w,o,M,mask,step,ph);return int(hipGetLastError());}
    DOWN(1,1,4)
    DOWN(7,1,8)
    DOWN(5,2,4)
    WIDE(9,5120,1792,8,3)
    WIDE(7,5120,1792,8,1)
    WIDE(13,5120,576,16,3)
    WIDE(7,5120,576,8,1)
    WIDE(5,1280,4096,4,3)
    WIDE(5,1024,5120,4,3)
    return -3;
}
