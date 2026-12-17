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

// MXFP8 dequant to BF16 has 3 fraction bits. Only pack weights verified
// losslessly representable with the low four bits of each BF16 zero.
struct Triple {u x,y,z;};
__global__ void compress55(const U4* src, u* dst, u len, u layout) {
    u i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=len)return;
    U4 a=src[i];
    constexpr u low=0x000f000fu;
    u x=a[0]|((a[3]>>4)&low), y=a[1]|((a[3]>>8)&low), z=a[2]|((a[3]>>12)&low);
    if(layout==0){
        reinterpret_cast<Triple*>(dst)[i]={x,y,z};
    } else if(layout==1){
        dst[i]=x;dst[i+len]=y;dst[i+len*2]=z;
    } else {
        u base=(i/64)*192+(i%64);
        dst[base]=x;dst[base+64]=y;dst[base+128]=z;
    }
}
extern "C" int encode55(hipStream_t st,const U4* src,u* dst,u len,u layout) {
    compress55<<<(len+255)/256,256,0,st>>>(src,dst,len,layout); return int(hipGetLastError());
}
template<int L,int LEN>
ID Pair get12(const h* base, u i) {
    const u* w=reinterpret_cast<const u*>(base);
    u x,y,z;
    if constexpr(L==0){auto t=reinterpret_cast<const Triple*>(w)[i];x=t.x;y=t.y;z=t.z;}
    else if constexpr(L==1){x=w[i];y=w[i+LEN];z=w[i+2*LEN];}
    else {u a=(i/64)*192+(i%64);x=w[a];y=w[a+64];z=w[a+128];}
    constexpr u m=0xfff0fff0u;
    u t=((x&~m)<<4)|((y&~m)<<8)|((z&~m)<<12);
    return __builtin_bit_cast(Pair,U4{x&m,y&m,z&m,t});
}
template<int K,int N,int MT,int NT,int PACK,int UN,int PIPE,int L>
__global__ __launch_bounds__(256)
void tiny55(const h* __restrict__ X,const h* __restrict__ W,h* __restrict__ O,u M,u smask,u period,const u* phase=nullptr) {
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
                if constexpr(PACK) w[z][n]=get12<L,N*K/8>(W,nb*(2*K)+t*64+lane);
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



// One shared X tile per group of N waves, 32-row MFMA strips.
template<int K,int N,int MT,int UN,int NW,bool CP>
__global__ __launch_bounds__(NW*64)
void lds50(const h* X,const h* W,h* O,u M,u smask,u period) {
    constexpr int steps=K/32, count=MT*UN*64;
    __shared__ U4 panel[2][count];
    u tid=threadIdx.x,lane=tid%64,r=lane%16,g=lane/16,nb=blockIdx.x*NW+tid/64, y=blockIdx.y*16*MT;
    const u offset=((y/period)&smask)*4;
    F4 v[MT]={};
    struct Tile {U4 a[count/(64*NW)],b[UN];};
    auto fetch=[&](Tile& t, u start){
        u kk=start+offset;
        if(kk>=steps) kk-=steps;
        #pragma unroll
        for(u i=0;i<UN;i++){
            if constexpr (CP) t.b[i]=__builtin_bit_cast(U4,get12<0,N*K/8>(W,nb*(K*2)+(kk+i)*64+lane));
            else t.b[i]=reinterpret_cast<const U4*>(W)[nb*(K*2)+(kk+i)*64+lane];
        }
        #pragma unroll
        for(u i=0;i<count/(64*NW);i++){
            u pos=i*NW*64+tid;
            u row=y+pos/(UN*4);
            t.a[i]=reinterpret_cast<const U4*>(X)[(row<M?row:0)*(K/8)+kk*4+pos%(UN*4)];
        }
    };
    auto deposit=[&](Tile& t,int p){
        #pragma unroll
        for(u i=0;i<count/(64*NW);i++){
            u pos=i*NW*64+tid;
            u row=pos/(UN*4);
            panel[p][(row/16)*UN*64+(pos%(UN*4))*16+row%16]=t.a[i];
        }
    };
    auto consume=[&](Tile& t,int p){
        #pragma unroll
        for(int i=0;i<UN;i++){
            auto b=__builtin_bit_cast(Pair,t.b[i]);
            #pragma unroll
            for(int m=0;m<MT;m++){
                auto a=__builtin_bit_cast(Pair,panel[p][(m*UN+i)*64+lane]);
                v[m]=mf(a.a,b.a,v[m],0,0,0);
                v[m]=mf(a.b,b.b,v[m],0,0,0);
            }
        }
    };
    Tile a,b;
    fetch(a,0);deposit(a,0);__syncthreads();
    #pragma unroll 1
    for(int t=UN;t<steps-UN;t+=2*UN){
        fetch(b,t);consume(a,0);deposit(b,1);__syncthreads();
        fetch(a,t+UN);consume(b,1);deposit(a,0);__syncthreads();
    }
    fetch(b,steps-UN);consume(a,0);deposit(b,1);__syncthreads();consume(b,1);
    #pragma unroll
    for(int m=0;m<MT;m++)
        #pragma unroll
        for(int j=0;j<4;j++){
            u row=y+m*16+g*4+j;
            if(row<M) O[row*N+nb*16+r]=bf(v[m][j]);
        }
}

template<int K,int N,bool COMP>
int go(hipStream_t st,const h*x,const h*w,h*o,u M,u mask,u step,u cfg,const u* phase) {
#define L(id,mt,nw) case id: lds50<K,N,mt,4,nw,COMP><<<dim3(N/(16*nw),(M+mt*16-1)/(mt*16)),nw*64,0,st>>>(x,w,o,M,mask,step);break
    switch(cfg){
        L(20,2,2);L(21,2,4);L(22,1,2);L(23,1,4);
        case 1:tiny55<K,N,1,1,1,4,3,0><<<dim3(N/16,(M+15)/16),64,0,st>>>(x,w,o,M,mask,step,phase);break;
        default:return -3;
    }
    return int(hipGetLastError());
}
extern "C" int large56(hipStream_t st,const h* x,const h* w,h* o,u M,u N,u K,u mask,u step,u cfg,u comp,const u* ph) {
    if(!M||M>128||!step||mask>3||(ph&&(N!=5120||(M!=7&&M!=8)||K!=1024||cfg!=1)))return -1;
#define KN(k,n) if(K==k && N==n)return comp?go<k,n,true>(st,x,w,o,M,mask,step,cfg,ph):go<k,n,false>(st,x,w,o,M,mask,step,cfg,ph)
    KN(1024,5120); KN(1280,4096); KN(5120,1792); KN(5120,576);
    return -1;
}
