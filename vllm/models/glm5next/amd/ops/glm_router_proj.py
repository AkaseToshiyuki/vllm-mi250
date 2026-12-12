# SPDX-License-Identifier: Apache-2.0
"""Split-K BF16-input, FP32-output gate projection for GLM decode."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(X,W,P,T:tl.constexpr,BK:tl.constexpr,BN:tl.constexpr):
    t=tl.program_id(0)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    k=tl.program_id(2)*BK+tl.arange(0,BK)
    x=tl.load(X+t*4096+k).to(tl.float32)
    w=tl.load(W+n[:,None]*4096+k[None,:]).to(tl.float32)
    tl.store(P+(t*288+n)*(4096//BK)+tl.program_id(2),tl.sum(x[None,:]*w,1))

@triton.jit
def _merge(P,Y,S:tl.constexpr):
    n=tl.program_id(0)*16+tl.arange(0,16)
    s=tl.arange(0,S)
    tl.store(Y+n,tl.sum(tl.load(P+n[:,None]*S+s[None,:]),1))

def project(x,w,bk=512,bn=4):
    t=x.shape[0]
    p=torch.empty((t,288,4096//bk),device=x.device,dtype=torch.float32)
    y=torch.empty((t,288),device=x.device,dtype=torch.float32)
    _partial[(t,288//bn,4096//bk)](x,w,p,t,bk,bn,num_warps=4)
    _merge[(t*288//16,)](p,y,4096//bk,num_warps=4)
    return y
