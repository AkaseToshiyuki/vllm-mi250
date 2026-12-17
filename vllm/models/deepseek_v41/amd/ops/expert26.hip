#define ADDR45 1
#define SCHED45 1
#define SMALL45 1
#define SCALAR45 0
#define TABLE45 1
#define SINGLE45 0
// MI250 / gfx90a. Input E2M1/E8M0. No FP16 or FP8 intermediate.
#include <hip/hip_runtime.h>
using u=unsigned;
using b=unsigned char;
using h=unsigned short;
using U4=u __attribute__((ext_vector_type(4)));
using U2=u __attribute__((ext_vector_type(2)));
using S4=short __attribute__((ext_vector_type(4)));
using F4=float __attribute__((ext_vector_type(4)));
#define ID __device__ __forceinline__
ID u spread(u v) {
    v=(v|(v<<8))&0x00ff00ffu;
    return (v|(v<<4))&0x0f0f0f0fu;
}
template<int K,int N>
__global__ void repack(const h* __restrict__ in,const b* __restrict__ scales,
                       U4* __restrict__ packed,u* __restrict__ sx) {
    u i=blockIdx.x*blockDim.x+threadIdx.x;
    u lane=i%64, col=(i/(64*(K/128)))*16+lane%16;
    u e=col/N, k=(i/64)%(K/128);
    auto p=in+col*(K/4)+k*32+lane/16;
    U4 w;
    #pragma unroll
    for(int g=0;g<4;g++) w[g]=spread(p[g*8])|(spread(p[g*8+4])<<4);
    packed[i]=w;
    if(lane<16) {
        u s=0;
        #pragma unroll
        for(int g=0;g<4;g++) s|=u(scales[(e*(K/32)+k*4+g)*N+col%N])<<(8*g);
        sx[i/64*16+lane]=s;
    }
}
#define perm __builtin_amdgcn_perm
// BF16 high/low bytes from (scale parity, magnitude). Exact for 2..252.
struct Table {
    u h1,h0,l1,l0;
    ID Table(u s) {
        s&=255;
        u base=(s>>1)*0x01010101u;
        h0=(base&0xffffff00u)-(s&1?0:0x100);
        h1=base+(s&1?0x01010101u:0x01010000u);
        l0=s&1?0xc0800000u:0x40008000u;
        l1=s&1?0xc0804000u:0x4000c080u;
    }
    ID S4 decode(u v) const {
        u sel=v&0x07070707;
        u hi=perm(h1,h0,sel)|((v<<4)&0x80808080u);
        u lo=perm(l1,l0,sel);
        U2 tmp={perm(hi,lo,0x05010400),perm(hi,lo,0x07030602)};
        return __builtin_bit_cast(S4,tmp);
    }
};
ID h round_bf(float f) {
    u x=__builtin_bit_cast(u,f);
    if ((x & 0x7fffffffu)>0x7f800000u) return 0x7fc0;
    return (x+0x7fffu+((x>>16)&1u))>>16;
}
// Each scale dword holds 4 E8M0 exponents in [2,252]. Evaluate the four
// byte vectors once per dword. No byte can carry or borrow in these sums.
// Selector 0x0c gives +0, including when the signed-zero bit is added later.
struct Table45:Table {
    ID Table45(u s, int g):Table(2) {
        const u floor=(s>>1)&0x7f7f7f7fu;
        const u ceil=floor+(s&0x01010101u);
        h0=perm(floor,ceil-0x01010101u,0x0404000cu+g*0x01010100u);
        h1=perm(floor+0x01010101u,ceil,0x04040000u+g*0x01010101u);
        const bool odd=(s>>(8*g))&1u;
        l0=odd?0xc0800000u:0x40008000u;
        l1=odd?0xc0804000u:0x4000c080u;
    }
};
#define mf __builtin_amdgcn_mfma_f32_16x16x16bf16_1k
template<int K,int N,bool UP,int MT,bool TILED,int NT,bool TAIL=false>
__global__ __launch_bounds__(128)
void gem(const S4* __restrict__ x,const U4* __restrict__ w,const u* __restrict__ scale,
         const int* __restrict__ tok,const float* __restrict__ gate,const u* __restrict__ meta,
         h* __restrict__ y,u cap) {

    u wi=(blockIdx.x*blockDim.x+threadIdx.x)/64;
    constexpr bool fast=(UP || !TILED) && MT==1 && !TAIL && (TILED || SMALL45);
#if SCALAR45 || SMALL45
    if constexpr (fast && (SCALAR45 || !TILED)) wi=__builtin_amdgcn_readfirstlane(wi);
#endif
    u waves=(gridDim.x*blockDim.x)/64;
    u ntiles=meta[0],first=0;
    if constexpr(TAIL){
        first=meta[cap+1];
        ntiles-=first;
    }else if constexpr(MT==2){
        ntiles=meta[cap+1];
    }
    for(;wi<ntiles*(N/(16*NT));wi+=waves){
    u tile=first+wi/(N/(16*NT)),col=wi%(N/(16*NT))*NT;

    u desc=meta[1+tile],base=desc>>16, count=desc&255, exp=(desc>>8)&255;
#if SCALAR45 || SMALL45
    if constexpr (fast && (SCALAR45 || !TILED)) exp=__builtin_amdgcn_readfirstlane(exp);
#endif
    u r=threadIdx.x%16, part=threadIdx.x%64/16;
    const S4* ap[MT];
    if constexpr (!TILED) {
    #pragma unroll
    for(int m=0;m<MT;m++){
        u row=base+(r+m*16<count?r+m*16:0);
        u src=UP?tok[row]:row;
        ap[m]=x+src*(K/4)+part;
    }
    }
    const U4* a=nullptr;
    if constexpr (TILED) a=(const U4*)x+tile*(TAIL?2:MT)*16*(K/8)+threadIdx.x%64;
    if constexpr (fast && TILED) {
        // arrange_x stores an exact copy of row zero in every padded lane.
        // Aliasing back to that row keeps MFMA fragments bitwise identical
        // while reducing the read footprint for lightly routed tiles.
        u lane=(threadIdx.x&48u) | (r<count ? r : 0u);
        a=(const U4*)x+tile*16*(K/8)+lane;
    }
    u index=(exp*(N/16)+col)*(K/128);
    auto wp=w+index*64+threadIdx.x%64;
    auto sp=scale+index*16+r;
    F4 acc[MT][NT]={};
    struct Packet {
        U4 q[NT];u sc[NT];
        S4 in[MT][8];
    };
    auto read=[&](Packet &v,int pass) {
        using KI=std::conditional_t<fast && TILED && ADDR45,long long,int>;
        KI k=pass;
        #pragma unroll
        for(int n=0;n<NT;n++) {
            v.q[n]=wp[(n*(K/128)+k)*64];
            v.sc[n]=sp[(n*(K/128)+k)*16];
        }
        #pragma unroll
        for(int m=0;m<MT;m++){
            #pragma unroll
            for(int g=0;g<4;g++){
                if constexpr(TILED){
                    U4 ax=a[(m*(K/32)+k*4+g)*64];
                    U2 v0={ax[0],ax[1]},v1={ax[2],ax[3]};
                    v.in[m][g*2]=__builtin_bit_cast(S4,v0);
                    v.in[m][g*2+1]=__builtin_bit_cast(S4,v1);
                }else{
                    v.in[m][g*2]=ap[m][k*32+g*8];
                    v.in[m][g*2+1]=ap[m][k*32+g*8+4];
                }
            }
        }
    };
    auto consume=[&](const Packet& v) {
        if constexpr(fast && TILED && SCHED45==1) __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(int g=0;g<4;g++){
            #pragma unroll
            for(int n=0;n<NT;n++){
                Table tab=(fast && TABLE45)?static_cast<Table>(Table45(v.sc[n],g)):Table(v.sc[n]>>(8*g));
                u z=v.q[n][g];
                S4 b0=tab.decode(z),b1=tab.decode(z>>4);
                #pragma unroll
                for(int m=0;m<MT;m++){
                    acc[m][n]=mf(v.in[m][g*2],b0,acc[m][n],0,0,0);
                    acc[m][n]=mf(v.in[m][g*2+1],b1,acc[m][n],0,0,0);
                }
            }
        }
    };
    Packet p0,p1;
    read(p0,0);
    if constexpr(fast && SINGLE45) {
        #pragma unroll 1
        for(int k=1;k<K/128;k++) {
            read(p1,k);
            consume(p0);
            p0=p1;
        }
        consume(p0);
    }else{
    #pragma unroll 1
    for(int k=1;k<K/128-1;k+=2) {
        read(p1,k);
        if constexpr(fast && TILED && SCHED45==2) __builtin_amdgcn_sched_barrier(0);
        consume(p0);
        read(p0,k+1);
        consume(p1);
    }
    read(p1,K/128-1);
    consume(p0);
    consume(p1);
    }
    #pragma unroll
    for(int m=0;m<MT;m++){
        #pragma unroll
        for(int j=0;j<4;j++) {
            u i=m*16+part*4+j;
            if(i<count) {
                float f=UP?1.f:gate[base+i];
                #pragma unroll
                for(int n=0;n<NT;n++)
                    y[(base+i)*N+(col+n)*16+r]=round_bf(acc[m][n][j]*f);
            }
        }
    }
    if constexpr (fast) return;
    }
}
extern "C" void pack(hipStream_t st,const h* raw,const b* s,U4* out,u* sc,int e,int up){
    if(up) repack<5120,4608><<<e*4608/16*40/4,256,0,st>>>(raw,s,out,sc);
    else repack<2304,5120><<<e*5120/16*18/4,256,0,st>>>(raw,s,out,sc);
}
extern "C" void run(hipStream_t st,const S4* x,const U4* w,const u* s,const int* tok,const float* gate,const u* meta,h* y,int cap,int up,int nt){

#define LAUNCH(K,N,B,M,T) gem<K,N,B,M,T,2><<<((B && M==1 && (T || SMALL45))?cap*(N/32)/2:std::min(cap*(N/32)/2,20480)),128,0,st>>>(x,w,s,tok,gate,meta,y,cap)
#define PAIR(M,T) if(up) { LAUNCH(5120,4608,true,M,T); }else{ LAUNCH(2304,5120,false,M,T); }
    switch(nt){
        case 0:
            if(up)gem<5120,4608,true,1,false,2><<<cap*144,64,0,st>>>(x,w,s,tok,gate,meta,y,cap);
            else gem<2304,5120,false,1,false,2><<<cap*160,64,0,st>>>(x,w,s,tok,gate,meta,y,cap);
            break;
        case 1: PAIR(1,true);break;
        case 2: {
            PAIR(2,true);
            // Every expert has at most one half-full tail.
            if(up)gem<5120,4608,true,1,true,2,true><<<48*72,128,0,st>>>(x,w,s,tok,gate,meta,y,cap);
            else gem<2304,5120,false,1,true,2,true><<<48*80,128,0,st>>>(x,w,s,tok,gate,meta,y,cap);
            break;
        }
        default: __builtin_trap();
    }
}
// Each 16-row tile is gathered once. Threads write one packed pair per lane.
template<int K, bool UP>
__global__ void arrange(const S4* __restrict__ x,const int* __restrict__ tok,
                        const u* __restrict__ meta,U4* __restrict__ dst,int mt) {
    constexpr int SPLIT=8;
    int block=blockIdx.x/SPLIT, tile=block/mt;
    if(tile>=meta[0]) return;
    int sub=block%mt;
    u d=meta[1+tile],base=d>>16,count=d&255;
    if(sub && count<=16) return;
    int r=threadIdx.x%16, p=threadIdx.x%64/16;
    u j=sub*16+r,ix=base+(j<count?j:0);
    auto ap=x+(UP?tok[ix]:ix)*(K/4)+p;
    for(int g=threadIdx.x/64+4*(blockIdx.x%SPLIT);g<K/32;g+=4*SPLIT) {
        U2 lo=__builtin_bit_cast(U2,ap[g*8]);
        U2 hi=__builtin_bit_cast(U2,ap[g*8+4]);
        U4 v={lo[0],lo[1],hi[0],hi[1]};
        dst[block*16*(K/8)+g*64+p*16+r]=v;
    }
}
extern "C" void arrange_x(hipStream_t st,const S4* x,const int* tok,const u* meta,U4* dst,int cap,int up,int mt){
    if(up) arrange<5120,true><<<cap*mt*8,256,0,st>>>(x,tok,meta,dst,mt);
    else arrange<2304,false><<<cap*mt*8,256,0,st>>>(x,tok,meta,dst,mt);
}
