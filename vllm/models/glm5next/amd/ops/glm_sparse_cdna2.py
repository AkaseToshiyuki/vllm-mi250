# SPDX-License-Identifier: Apache-2.0
"""BF16 paged sparse MLA for the 8-head local GLM-5.3-Flash TP8 partition."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(Q,K,I,R,P,O,L, qs0:tl.constexpr, qs1:tl.constexpr,
             is0:tl.constexpr, is1:tl.constexpr, ps0:tl.constexpr, ps1:tl.constexpr,
             rs:tl.constexpr, physical:tl.constexpr, page:tl.constexpr,
             H:tl.constexpr,D:tl.constexpr,S:tl.constexpr,N:tl.constexpr,
             CHUNK:tl.constexpr, B:tl.constexpr, scale:tl.constexpr):
    token = tl.program_id(0)
    split = tl.program_id(1)
    heads = tl.arange(0,16)
    dims = tl.arange(0,D)
    query = tl.load(Q + token*qs0 + heads[:,None]*qs1 + dims[None,:], heads[:,None]<H, 0)
    req = tl.load(R + token*rs)
    maximum = tl.full((16,), -float('inf'), tl.float32)
    denom = tl.full((16,), 0, tl.float32)
    accum = tl.full((16,D), 0, tl.float32)
    for step in range(CHUNK//B):
        cols = split*CHUNK + step*B + tl.arange(0,B)
        idx = tl.load(I + token*is0 + cols*is1, cols<N, -1)
        valid = idx>=0
        if tl.sum(valid.to(tl.int32),0)>0:
            pg = tl.load(P+req*ps0+(idx//page)*ps1,valid,0)
            offset = pg.to(tl.int64)*physical + idx%page
            key = tl.load(K+offset[:,None]*D+dims[None,:],valid[:,None],0)
            score = tl.dot(query,tl.trans(key))*scale
            score = tl.where(valid[None,:], score, -float('inf'))
            new_max = tl.maximum(maximum,tl.max(score,1))
            factor = tl.exp(maximum-new_max)
            weight = tl.exp(score-new_max[:,None])
            accum = accum*factor[:,None]+tl.dot(weight.to(tl.bfloat16),key)
            denom = denom*factor+tl.sum(weight,1)
            maximum = new_max
    dest = (token*S + split)*H + heads
    tl.store(O + dest[:,None]*D + dims[None,:], accum/tl.maximum(denom[:,None],1.), heads[:,None]<H)
    tl.store(L + dest,maximum+tl.log(tl.maximum(denom,1.)),heads<H)

@triton.jit
def _merge(O,L,Y,H:tl.constexpr,D:tl.constexpr,S:tl.constexpr,BS:tl.constexpr):
    t=tl.program_id(0)
    h=tl.program_id(1)
    d=tl.program_id(2)*32+tl.arange(0,32)
    s=tl.arange(0,BS)
    row=(t*S+s)*H+h
    l=tl.load(L+row,s<S,-float('inf'))
    m=tl.max(l,0)
    w=tl.exp(l-tl.where(m==-float('inf'),0.,m))
    partial=tl.load(O+row[:,None]*D+d[None,:],s[:,None]<S,0.)
    y=tl.sum(partial*w[:,None],0)/tl.maximum(tl.sum(w,0),1.)
    tl.store(Y+(t*H+h)*D+d,y)

def attention(q, rows, idx, meta, physical, scale):
    t,h,d = q.shape
    n=idx.shape[1]
    if t >= 512 and (h,d,n) == (8,512,2048) and q.dtype == rows.dtype == torch.bfloat16:
        from vllm.models.glm5next.amd.ops.glm_fused_sparse_merge import _two
        output=torch.empty_like(q,memory_format=torch.contiguous_format)
        req,pages=meta.req_id_per_token,meta.block_table
        _two[(t,1)](q,rows,idx,req,pages,output,output,*q.stride()[:2],*idx.stride(),
                    *pages.stride(),req.stride(0),physical,meta.block_size,h,d,2,n,
                    1024,32,float(scale),num_warps=4)
        return output
    chunk=64 if t<16 else 256
    # Larger prefill batches provide enough independent queries for two splits.
    if t >= 512 and n == 2048:
        chunk = 1024
    splits=triton.cdiv(n,chunk)
    partial=torch.empty((t,splits,h,d),device=q.device,dtype=torch.float32)
    logz=torch.empty((t,splits,h),device=q.device,dtype=torch.float32)
    output=torch.empty_like(q,memory_format=torch.contiguous_format)
    req, pages=meta.req_id_per_token,meta.block_table
    _partial[(t,splits)](q,rows,idx,req,pages,partial,logz,*q.stride()[:2],*idx.stride(),*pages.stride(),
                         req.stride(0),physical,meta.block_size,h,d,splits,n,chunk,32,float(scale),num_warps=4)
    _merge[(t,h,d//32)](partial,logz,output,h,d,splits,triton.next_power_of_2(splits),num_warps=4)
    return output
