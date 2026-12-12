# SPDX-License-Identifier: Apache-2.0
"""Bulk four-stream mHC pre-mix on CDNA2; preserve FP32 projection with two BF16 terms."""
import torch
import triton
import triton.language as tl
from vllm.models.glm5next.amd.ops.glm_mhc_fused import _gate, _mix

@triton.jit
def _bulk_project(R,F,A,T:tl.constexpr,NS:tl.constexpr,BK:tl.constexpr):
    t=tl.program_id(0)*16+tl.arange(0,16)
    n=tl.arange(0,32)
    sk=tl.program_id(1)
    k=sk*(16384//NS)+tl.arange(0,BK)
    acc=tl.full((16,32),0,tl.float32)
    low=tl.full((16,32),0,tl.float32)
    norm=tl.full((16,BK),0,tl.float32)
    for j in range(16384//NS//BK):
        x=tl.load(R+t[:,None]*16384+k[None,:]+j*BK,t[:,None]<T,0)
        w=tl.load(F+n[:,None]*16384+k[None,:]+j*BK,n[:,None]<24,0)
        hi=w.to(tl.bfloat16)
        lo=(w-hi.to(tl.float32)).to(tl.bfloat16)
        acc=tl.dot(x,tl.trans(hi),acc)
        low=tl.dot(x,tl.trans(lo),low)
        xf=x.to(tl.float32)
        norm+=xf*xf
    tl.store(A+(t[:,None]*25+n[None,:])*NS+sk,acc+low,(t[:,None]<T)&(n[None,:]<24))
    tl.store(A+(t*25+24)*NS+sk,tl.sum(norm,1),t<T)

def bulk_pre(r,f,s,b,rms,eps_pre,eps,pm,repeat):
    t=r.shape[0]
    ns=16
    a=torch.empty((t,25,ns),device=r.device,dtype=torch.float32)
    _bulk_project[(triton.cdiv(t,16),ns)](r,f,a,t,ns,64,num_warps=4)
    p=torch.empty((t,4,1),device=r.device,dtype=torch.float32)
    c=torch.empty((t,4,4),device=r.device,dtype=torch.float32)
    pr=torch.empty((t,4),device=r.device,dtype=torch.float32)
    y=torch.empty((t,4096),device=r.device,dtype=r.dtype)
    _gate[(t,)](a,s,b,p,c,pr,4096,ns,rms,eps_pre,eps,pm,repeat,num_warps=4)
    _mix[(t,16)](r,pr,y,4096,256,num_warps=4)
    return p,c,y
