# SPDX-License-Identifier: Apache-2.0
"""BF16 paged sparse MLA for the 8-head local GLM-5.3-Flash TP8 partition."""
import torch
import triton
import triton.language as tl

@triton.jit
def _two(Q,K,I,R,P,O,L, qs0:tl.constexpr, qs1:tl.constexpr,
             is0:tl.constexpr, is1:tl.constexpr, ps0:tl.constexpr, ps1:tl.constexpr,
             rs:tl.constexpr, physical:tl.constexpr, page:tl.constexpr,
             H:tl.constexpr,D:tl.constexpr,S:tl.constexpr,N:tl.constexpr,
             CHUNK:tl.constexpr, B:tl.constexpr, scale:tl.constexpr):
    token = tl.program_id(0)
    heads = tl.arange(0,16)
    dims = tl.arange(0,D)
    query = tl.load(Q + token*qs0 + heads[:,None]*qs1 + dims[None,:], heads[:,None]<H, 0)
    req = tl.load(R + token*rs)
    last_max=tl.full((16,),-float('inf'),tl.float32)
    last_y=tl.full((16,D),0,tl.float32)
    for group in tl.static_range(2):
        maximum = tl.full((16,), -float('inf'), tl.float32)
        denom = tl.full((16,), 0, tl.float32)
        accum = tl.full((16,D), 0, tl.float32)
        for step in range(CHUNK//B):
            cols = group*CHUNK + step*B + tl.arange(0,B)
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
        norm=tl.maximum(denom,1.)
        y=accum/norm[:,None]
        l=maximum+tl.log(norm)
        y=tl.inline_asm_elementwise("v_mov_b32 $0, $1", "=v,v", [y],dtype=tl.float32,is_pure=True,pack=1)
        l=tl.inline_asm_elementwise("v_mov_b32 $0, $1", "=v,v", [l],dtype=tl.float32,is_pure=True,pack=1)
        if group==0:
            last_max=l
            last_y=y
        else:
            mx=tl.maximum(last_max,l)
            safe=tl.where(mx==-float('inf'),0.,mx)
            w0=tl.exp(last_max-safe)
            w1=tl.exp(l-safe)
            # The gfx90a merge rounds the second product before the first FMA.
            result=tl.fma(last_y,w0[:,None],y*w1[:,None])
            val=result/tl.maximum(w0+w1,1.)[:,None]
            dest=token*H+heads
            tl.store(O+dest[:,None]*D+dims[None,:],val,heads[:,None]<H)
