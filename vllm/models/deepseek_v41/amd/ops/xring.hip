// EP8 BF16. Keep RCCL as the synchronization primitive. Two-slot scratch.
#include <hip/hip_runtime.h>
#include <cstdint>
using U4=unsigned __attribute__((ext_vector_type(4)));
using H8=unsigned short __attribute__((ext_vector_type(8)));
using U=unsigned;
constexpr U stride=128*5120/8;
struct Mem { U4* p[8]; };
extern "C" int allocate(void** ptr,hipIpcMemHandle_t* h) {
    auto rc=hipExtMallocWithFlags(ptr,3ull*stride*sizeof(U4)+4096,hipDeviceMallocUncached);
    if(rc!=hipSuccess) return int(rc);
    rc=hipMemset((char*)*ptr+3ull*stride*sizeof(U4),0,4096);
    if(rc!=hipSuccess){hipFree(*ptr);return int(rc);}
    rc=hipDeviceSynchronize();
    if(rc!=hipSuccess){hipFree(*ptr);return int(rc);}
    return int(hipIpcGetMemHandle(h,*ptr));
}
extern "C" int attach(void** out,hipIpcMemHandle_t* h) {
    return int(hipIpcOpenMemHandle(out,*h,hipIpcMemLazyEnablePeerAccess));
}
extern "C" int release(void* ptr,int mine) {
    return int(mine?hipFree(ptr):hipIpcCloseMemHandle(ptr));
}
// Each RCCL fence follows a write to one non-overlapping UC region.
// The next deposit can overlap a previous gather but never a previous reduce.
__global__ void deposit(Mem peers,U rank,const U4* __restrict__ src,U sz) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=sz)return;
    peers.p[rank][i]=src[i];
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
}
__device__ __forceinline__ U4 add(U4 a,U4 b) {
    H8 x=__builtin_bit_cast(H8,a), y=__builtin_bit_cast(H8,b), z;
    #pragma unroll
    for(int i=0;i<8;i++){
        float f=__builtin_bit_cast(float,U(x[i])<<16);
        float g=__builtin_bit_cast(float,U(y[i])<<16);
        U v=__builtin_bit_cast(U,f+g);
        z[i]=(v+0x7fffu+((v>>16)&1))>>16;
    }
    return __builtin_bit_cast(U4,z);
}
// Tree paths confirmed against this communicator in the Python calibration.
__global__ void reduce8(Mem peers,U rank,U sz,const unsigned char* table) {
    U pos=blockIdx.x*blockDim.x+threadIdx.x;
    if(pos>=sz/8)return;
    U i=pos+rank*(sz/8);
    U4 parts[8];
    #pragma unroll
    for(int j=0;j<8;j++)parts[j]=peers.p[j][i];
    U4 v=add(parts[4],parts[5]);
    if(!table[i/16]){
        v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);
    }else{
        v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);
    }
    v=add(v,parts[3]);v=add(v,parts[2]);
    peers.p[rank][stride+pos]=v;
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
}
__global__ void gather(Mem peers,U4* __restrict__ dst,U sz) {
    U pos=blockIdx.x*blockDim.x+threadIdx.x;
    if(pos>=sz/8)return;
    U from=blockIdx.y;
    dst[from*(sz/8)+pos]=peers.p[from][stride+pos];
}
// Alternative ring schedules with validated per-128-scalar accumulation order.
__global__ void rotate(Mem peers,U rank,U sz,const unsigned char* table) {
    U pos=blockIdx.x*blockDim.x+threadIdx.x;
    if(pos>=sz/8)return;
    U i=pos+rank*(sz/8);
    U4 parts[8];
    #pragma unroll
    for(int j=0;j<8;j++)parts[j]=peers.p[j][i];
    U4 v={};
    U mask=table[i/16];
    switch(mask) {
      case 0: v=parts[4];v=add(v,parts[5]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[3]);v=add(v,parts[2]);break;
      case 1: v=parts[4];v=add(v,parts[5]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[3]);v=add(v,parts[2]);break;
      case 2: v=parts[4];v=add(v,parts[5]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);break;
      case 3: v=parts[1];v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);break;
      case 4: v=parts[2];v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);break;
      case 5: v=parts[0];v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);break;
      case 6: v=parts[0];v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);break;
      case 7: v=parts[0];v=add(v,parts[1]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);break;
      case 8: v=parts[4];v=add(v,parts[5]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);break;
      case 9: v=parts[2];v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);break;
      case 10: v=parts[0];v=add(v,parts[6]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);break;
      case 11: v=parts[2];v=add(v,parts[4]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);break;
      case 12: v=parts[1];v=add(v,parts[3]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);break;
      case 13: v=parts[6];v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);break;
      case 14: v=parts[2];v=add(v,parts[4]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);break;
      case 15: v=parts[3];v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);break;
      case 16: v=parts[5];v=add(v,parts[7]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);break;
      case 17: v=parts[6];v=add(v,parts[7]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);break;
    }
    peers.p[rank][stride+pos]=v;
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
}
extern "C" int op(hipStream_t st, Mem* ptr,U rank,U4* buf,U sz,const unsigned char* table,int stage) {
    if(!sz||sz>stride||(sz%8)||rank>=8)return -1;
    if(stage==0)deposit<<<(sz+127)/128,128,0,st>>>(*ptr,rank,buf,sz);
    else if(stage==3)rotate<<<(sz/8+127)/128,128,0,st>>>(*ptr,rank,sz,table);
    else if(stage==1)reduce8<<<(sz/8+127)/128,128,0,st>>>(*ptr,rank,sz,table);
    else gather<<<dim3((sz/8+127)/128,8),128,0,st>>>(*ptr,buf,sz);
    return int(hipGetLastError());
}


// UC layout in U4: [0,stride) legacy input, [stride,9*stride/8) legacy shard.
// Two full snapshots, disjoint from both. Only the local phase is consulted.
// On a single ordered communicator, crossing barrier N+1 implies all readers
// of N have finished before the first writer may reuse slot N at step N+2.
constexpr U small_cap=48*5120/8;
constexpr U small_begin=stride+stride/8;
static_assert(small_begin+2*small_cap <= 2*stride);
__global__ void snapshot(Mem peers,U rank,const U4 * __restrict__ src,U size,const U* phase) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size)peers.p[rank][small_begin+(*phase)*small_cap+i]=src[i];
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
}
template<bool R>
__global__ void direct8(Mem peers,U4* __restrict__ out,U size,const unsigned char* table,const U* phase) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    U base=small_begin+(*phase)*small_cap;
    U4 parts[8];
    #pragma unroll
    for(int j=0;j<8;j++)parts[j]=peers.p[j][base+i];
    if constexpr(R) {
    U4 v={};
    U mask=table[i/16];
    switch(mask) {
      case 0: v=parts[4];v=add(v,parts[5]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[3]);v=add(v,parts[2]);break;
      case 1: v=parts[4];v=add(v,parts[5]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[3]);v=add(v,parts[2]);break;
      case 2: v=parts[4];v=add(v,parts[5]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);break;
      case 3: v=parts[1];v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);break;
      case 4: v=parts[2];v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);break;
      case 5: v=parts[0];v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);break;
      case 6: v=parts[0];v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);break;
      case 7: v=parts[0];v=add(v,parts[1]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);break;
      case 8: v=parts[4];v=add(v,parts[5]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);break;
      case 9: v=parts[2];v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);break;
      case 10: v=parts[0];v=add(v,parts[6]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);break;
      case 11: v=parts[2];v=add(v,parts[4]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);break;
      case 12: v=parts[1];v=add(v,parts[3]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);break;
      case 13: v=parts[6];v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);break;
      case 14: v=parts[2];v=add(v,parts[4]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);break;
      case 15: v=parts[3];v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);break;
      case 16: v=parts[5];v=add(v,parts[7]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);break;
      case 17: v=parts[6];v=add(v,parts[7]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);break;
    }

    out[i]=v;
    } else {
    U4 v=add(parts[4],parts[5]);
    if(!table[i/16]){
        v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);
    }else{
        v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);
    }
    v=add(v,parts[3]);v=add(v,parts[2]);

    out[i]=v;
    }
}
__global__ void advance(U* phase){if(!threadIdx.x)*phase^=1u;}
extern "C" int smallop(hipStream_t st,Mem* buf,U rank,U4* p,U n,const unsigned char* tab,U stage,U* phase) {
    if(!n||n>small_cap||rank>=8)return -1;
    if(stage==0)snapshot<<<(n+127)/128,128,0,st>>>(*buf,rank,p,n,phase);
    else {
        if(stage==1)direct8<false><<<(n+63)/64,64,0,st>>>(*buf,p,n,tab,phase);
        else direct8<true><<<(n+63)/64,64,0,st>>>(*buf,p,n,tab,phase);
        auto e=hipGetLastError();if(e!=hipSuccess)return int(e);
        advance<<<1,64,0,st>>>(phase);
    }
    return int(hipGetLastError());
}

template<bool PUSH,bool FAN> __global__ void shard53(Mem peers,U rank,U sz,const unsigned char* table) {
    U pos=blockIdx.x*blockDim.x+threadIdx.x;
    if(pos>=sz/8)return;
    U i=pos+rank*(sz/8);
    U4 parts[8];
    #pragma unroll
    for(int j=0;j<8;j++)parts[j]=PUSH?peers.p[rank][pos+j*(sz/8)]:peers.p[j][i];
    U4 v={};
    U mask=table[i/16];
    switch(mask) {
      case 0: v=parts[4];v=add(v,parts[5]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[3]);v=add(v,parts[2]);break;
      case 1: v=parts[4];v=add(v,parts[5]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[3]);v=add(v,parts[2]);break;
      case 2: v=parts[4];v=add(v,parts[5]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);break;
      case 3: v=parts[1];v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);break;
      case 4: v=parts[2];v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);break;
      case 5: v=parts[0];v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);break;
      case 6: v=parts[0];v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);break;
      case 7: v=parts[0];v=add(v,parts[1]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);break;
      case 8: v=parts[4];v=add(v,parts[5]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);break;
      case 9: v=parts[2];v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);break;
      case 10: v=parts[0];v=add(v,parts[6]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[7]);break;
      case 11: v=parts[2];v=add(v,parts[4]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);break;
      case 12: v=parts[1];v=add(v,parts[3]);v=add(v,parts[0]);v=add(v,parts[6]);v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);break;
      case 13: v=parts[6];v=add(v,parts[7]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);break;
      case 14: v=parts[2];v=add(v,parts[4]);v=add(v,parts[3]);v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);break;
      case 15: v=parts[3];v=add(v,parts[7]);v=add(v,parts[6]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);break;
      case 16: v=parts[5];v=add(v,parts[7]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);v=add(v,parts[1]);v=add(v,parts[0]);v=add(v,parts[6]);break;
      case 17: v=parts[6];v=add(v,parts[7]);v=add(v,parts[0]);v=add(v,parts[1]);v=add(v,parts[5]);v=add(v,parts[4]);v=add(v,parts[2]);v=add(v,parts[3]);break;
    }
    if constexpr(FAN){
        #pragma unroll
        for(int j=0;j<8;j++)peers.p[j][2*stride+i]=v;
    }else peers.p[rank][2*stride+pos]=v;
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
}

__global__ void local53(Mem peers,U rank,U4* dst,U sz){
    U pos=blockIdx.x*blockDim.x+threadIdx.x;
    if(pos<sz)dst[pos]=peers.p[rank][2*stride+pos];
}

extern "C" int fan53(hipStream_t st,Mem* ptr,U rank,U4* buf,U sz,const unsigned char* table,int stage) {
    if(!sz||sz>stride||sz%8||rank>=8)return -1;
    if(stage==1)
        shard53<false,true><<<(sz/8+127)/128,128,0,st>>>(*ptr,rank,sz,table);
    else if(stage==2)
        local53<<<(sz+127)/128,128,0,st>>>(*ptr,rank,buf,sz);
    else return -2;
    return int(hipGetLastError());
}

// Per-rank point-to-point ready counters in disjoint fine-grained IPC memory.
// One ordered TP communicator. Double mailbox generations make it impossible
// to overwrite an unread signal: to advance by two a peer must have observed
// the next generation from *every* rank. Never poll on a remote allocation.
using Epoch = unsigned long long;
__device__ __forceinline__ Epoch* mailbox78(Mem peers,U r) {
    return reinterpret_cast<Epoch*>(peers.p[r]+3*stride);
}
__global__ void arrive78(Mem peers,U rank){
    const U lane=threadIdx.x;
    if(lane>=8)return;
    auto mine=mailbox78(peers,rank);
    const Epoch next=__hip_atomic_load(mine+256,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)+1;
    const U slot=128*(next&1u);
    // All producer stores are from a completed predecessor on this stream.
    auto dest=mailbox78(peers,lane)+slot+rank*16;
    __hip_atomic_store(dest,next,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    asm volatile("s_waitcnt vmcnt(0)":::"memory");
    const auto begun=clock64();
    U tries=0;
    while(__hip_atomic_load(mine+slot+lane*16,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)!=next){
        // Do not publish partial results after peer failure. Bound the wait.
        if((++tries&4095u)==0 && clock64()-begun>48000000000ull) __builtin_trap();
    }
    // No divergent wave may update the local generation before other lanes
    // have consumed the previous value. All active lanes form a single wave.
    if(!lane)__hip_atomic_store(mine+256,next,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
}
extern "C" int arrive(hipStream_t st, Mem* ptr, U rank){
    if(rank>=8)return -1;
    arrive78<<<1,64,0,st>>>(*ptr,rank);
    return int(hipGetLastError());
}
