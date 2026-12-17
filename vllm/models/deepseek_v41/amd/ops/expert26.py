# SPDX-License-Identifier: Apache-2.0
"""One storage layout, two projections. DeepSeek V4.1 Flash, EP=8, gfx90a only."""
import ctypes as C
from pathlib import Path
import torch
import triton
from vllm.models.deepseek_v41.amd.ops import mxfp4_gfx90a as mx

lib=C.CDLL(str(Path(__file__).with_name("libexpert26.so")))
P,I=C.c_void_p,C.c_int
lib.pack.argtypes=[P]*5+[I]*2
lib.run.argtypes=[P]*8+[I]*3
lib.arrange_x.argtypes=[P]*5+[I]*3
lib.pack.restype=lib.run.restype=lib.arrange_x.restype=None

def args(*ts):
    return (torch.cuda.current_stream().cuda_stream,*(t.data_ptr() for t in ts))

@torch.no_grad()
def prepare(w1,w2,q):
    from vllm.platforms.rocm import on_gfx90a
    if not on_gfx90a() or q is None or q.gemm1_clamp_limit!=10.:
        return None
    if q.w1_bias is not None or q.w2_bias is not None:
        return None
    up,dn=mx._storage(w1),mx._storage(w2)
    s1=mx._storage(getattr(q.w1_precision,"b_mx_scale",None))
    s2=mx._storage(getattr(q.w2_precision,"b_mx_scale",None))
    if not all(isinstance(z,torch.Tensor) and z.dtype==torch.uint8 and z.is_cuda
               and z.device==up.device and z.data_ptr()%16==0 for z in (up,dn,s1,s2)):
        return None
    e=up.size(0)
    if not (e in (16,48) and up.shape==(e,2560,4608) and dn.shape==(e,1152,5120)
            and s1.shape==(e,160,4608) and s2.shape==(e,72,5120) and s1.is_contiguous()
            and s2.is_contiguous() and up.transpose(1,2).is_contiguous() and dn.transpose(1,2).is_contiguous()):
        return None
    # Validate both scales before touching either projection. Never reinterpret a packed
    # layer in the strided path. Repacking is performed during load only.
    bounds=torch.stack([s1.amin(),s1.amax(),s2.amin(),s2.amax()]).tolist()
    if min(bounds)<2 or max(bounds)>252:
        return None
    for raw,s,is_up in ((up,s1,1),(dn,s2,0)):
        p,z=torch.empty_like(raw),torch.empty_like(s)
        lib.pack(*args(raw,s,p,z),e,is_up)
        raw.copy_(p)
        s.copy_(z)
        del p,z
    # TP group already exists at the first model post-load hook.
    from vllm.distributed.parallel_state import get_tp_group
    comm=get_tp_group().device_communicator
    comm.enable_mi250_reduce()
    return (up,dn,s1,s2)

import triton.language as tl
@triton.jit
def _tiles(C,M,E:tl.constexpr,B:tl.constexpr,T:tl.constexpr,A:tl.constexpr):
    pid=tl.program_id(0)
    j=tl.arange(0,B)
    c=tl.load(C+j,j<E,0)
    prefix=tl.sum(tl.where(j<pid,c,0),0)
    offs=tl.sum(tl.where(j<pid,(c+T-1)//T,0),0)
    if pid<E:
        n=tl.load(C+pid)
        i=tl.arange(0,A)
        desc=(prefix+i*T)*65536+pid*256+tl.minimum(T,n-i*T)
        tl.store(M+1+offs+i,desc,i*T<n)
    else:
        tl.store(M,offs)
        tl.store(M+1+E*A,prefix)


@triton.jit
def _mixed(C,M,cap,E:tl.constexpr,B:tl.constexpr,A:tl.constexpr):
    # Dense 32-row panels share the weight decode across two accumulators.
    # Move 1..16-row remainders behind them, preserving the token scatter.
    pid=tl.program_id(0)
    j=tl.arange(0,B)
    c=tl.load(C+j,j<E,0)
    prefix=tl.sum(tl.where(j<pid,c,0),0)
    full=(c+15)//32
    tail=(c+31)//32-full
    dense=tl.sum(full,0)
    off=tl.sum(tl.where(j<pid,full,0),0)
    rest=tl.sum(tl.where(j<pid,tail,0),0)
    if pid<E:
        n=tl.load(C+pid)
        i=tl.arange(0,A)
        start=i*32
        desc=(prefix+start)*65536+pid*256+tl.minimum(32,n-start)
        dest=tl.where(n-start<=16,dense+rest,off+i)
        tl.store(M+1+dest,desc,start<n)
    else:
        tl.store(M,dense+rest)
        tl.store(M+cap+1,dense)
        tl.store(M+2+E*A,prefix)


# Fused local clipped SwiGLU -> packed layout used by MFMA down projection.
from triton.language.extra import libdevice
@triton.jit
def _packed_act39(X, Y, Meta, MT:tl.constexpr, GROUPS:tl.constexpr):
    task=tl.program_id(0)
    tile=task//MT
    sub=task%MT
    if tile<tl.load(Meta):
        word=tl.load(Meta+1+tile)
        n=word&255
        first=(word>>16)+sub*16
        if sub*16<n:
            # 4-element fragments at k and k+16 occupy one 16-byte vector.
            j=tl.arange(0,GROUPS*512)
            r=(j//32)%16
            k=(tl.program_id(1)*GROUPS+j//512)*32+j%32
            valid=r+sub*16<n
            ptr=X+(first+r)*4608+k
            g=tl.load(ptr,valid,0.).to(tl.float32)
            u=tl.load(ptr+2304,valid,0.).to(tl.float32)
            g=tl.minimum(g,10.,tl.PropagateNan.ALL)
            u=tl.maximum(u,-10.,tl.PropagateNan.ALL)
            u=tl.minimum(u,10.,tl.PropagateNan.ALL)
            z=(g/(libdevice.exp(-g)+1.))*u
            offset=(k//32)*512+((k//4)%4)*128+r*8+(k%32//16)*4+k%4
            tl.store(Y+task*(16*2304)+offset,z)



def compute(out,x,packed,w,ids):
    up,dn,s1,s2=packed
    e=up.size(0)
    m=x.size(0)
    top=6 if e==48 else 3
    if not (x.shape==(m,5120) and x.dtype==out.dtype==torch.bfloat16 and out.shape==x.shape
            and x.device==up.device==out.device==ids.device==w.device and out.is_contiguous()
            and ids.shape==w.shape==(m,top) and ids.dtype in (torch.int32,torch.int64)
            and w.dtype in (torch.float32,torch.bfloat16) and 0<=m<=2048):
        raise RuntimeError("Out-of-contract MXFP4 batch for MI250 TP8")
    if not m:
        return
    x=x.contiguous()
    c,t,g,inv=mx.pack_routes(ids.contiguous(),w.contiguous(),e)
    n=ids.numel()
    mode=0 if m<=24 or (e==16 and m<=128) else (1 if m<1024 else 2)
    rows=16 if mode!=2 else 32
    cap=min(n,e+(n-1)//rows)
    # Bound covers even repeated IDs in a single top-k row.
    blocks=triton.next_power_of_2(triton.cdiv(n,rows))
    # local_activation always reads the last word, regardless of scheduler.
    meta=c.new_empty(e*blocks+(3 if mode==2 else 2))
    if mode==2:
        _mixed[(e+1,)](c,meta,cap,e,triton.next_power_of_2(e),blocks,num_warps=1)
    else:
        _tiles[(e+1,)](c,meta,e,triton.next_power_of_2(e),rows,blocks,num_warps=1)
    inter=x.new_empty((n,4608))
    packed_act = mode == 2 and e == 48
    mid = None if packed_act else x.new_empty((n,2304))
    buf=x.new_empty((cap*rows,5120)) if mode else None
    if mode:
        lib.arrange_x(*args(x,t,meta,buf),cap,1,mode)
    lib.run(*args(buf if mode else x,up,s1,t,g,meta,inter),cap,1,mode)
    if packed_act:
        _packed_act39[(cap*mode,18)](inter,buf,meta,mode,4,num_warps=4)
    else:
        mx.local_activation(inter,mid,meta)
    del inter
    down=x.new_empty((n,5120))
    if mode and not packed_act:
        lib.arrange_x(*args(mid,t,meta,buf),cap,0,mode)
    lib.run(*args(buf if mode else mid,dn,s2,t,g,meta,down),cap,0,mode)
    mx.combine_local_routes(down,inv,out,top)
