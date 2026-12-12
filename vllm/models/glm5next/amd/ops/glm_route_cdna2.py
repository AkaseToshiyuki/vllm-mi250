# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

@triton.jit
def _route(X,Bias,Mask,W,IDs,ROW:tl.constexpr,EXPERTS:tl.constexpr,K:tl.constexpr,
           WIDTH:tl.constexpr,RENORM:tl.constexpr,SCALE:tl.constexpr,PAD:tl.constexpr):
    t=tl.program_id(0)
    e=tl.arange(0,WIDTH)
    raw=tl.load(X+t*ROW+e,e<EXPERTS,0.)
    score=tl.sigmoid(raw)
    corrected=score+tl.load(Bias+e,e<EXPERTS,0.)
    bits=tl.where(e<EXPERTS,corrected,-float('inf')).to(tl.uint32,bitcast=True)
    ordered=tl.where((bits>>31)!=0,~bits,bits^0x80000000).to(tl.uint64)
    packed=(ordered<<32)|(WIDTH-1-e).to(tl.uint64)
    top=tl.topk(packed,K)
    ix=WIDTH-1-(top & 0xffffffff).to(tl.int32)
    w=tl.sigmoid(tl.load(X+t*ROW+ix))
    if RENORM:
        w=w/tl.sum(w,0)
    w=w*SCALE
    if PAD:
        pad=tl.load(Mask+t)
        ix=tl.where(pad,-1,ix)
        w=tl.where(pad,0.,w)
    col=tl.arange(0,K)
    tl.store(W+t*K+col,w)
    tl.store(IDs+t*K+col,ix)

def route(x,bias,pad,renorm,scale):
    t,e=x.shape
    weights=torch.empty((t,8),device=x.device,dtype=torch.float32)
    ids=torch.empty_like(weights,dtype=torch.int32)
    if t:
        _route[(t,)](x,bias,pad if pad is not None else ids,weights,ids,x.stride(0),e,8,triton.next_power_of_2(e),renorm,scale,pad is not None,num_warps=4)
    return weights,ids
