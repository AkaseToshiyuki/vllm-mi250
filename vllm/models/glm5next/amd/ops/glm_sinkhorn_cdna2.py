# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

@triton.jit
def _normalize(X,Y,N:tl.constexpr,EPS:tl.constexpr,ITERS:tl.constexpr):
    t=tl.program_id(0)*8+tl.arange(0,8)
    i=tl.arange(0,4)
    offs=t[:,None,None]*16+i[None,:,None]*4+i[None,None,:]
    a=tl.load(X+offs,t[:,None,None]<N,0)
    a=tl.exp(a-tl.max(a,2)[:,:,None])
    a=a/tl.sum(a,2)[:,:,None]+EPS
    a=a/(tl.sum(a,1)[:,None,:]+EPS)
    for _ in range(ITERS-1):
        a=a/(tl.sum(a,2)[:,:,None]+EPS)
        a=a/(tl.sum(a,1)[:,None,:]+EPS)
    tl.store(Y+offs,a,t[:,None,None]<N)

def normalize(logits,eps,repeat):
    x=logits.contiguous()
    y=torch.empty_like(x)
    _normalize[(triton.cdiv(x.shape[0],8),)](x,y,x.shape[0],eps,repeat,num_warps=1)
    return y
