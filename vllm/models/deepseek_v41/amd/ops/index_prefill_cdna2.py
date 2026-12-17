# SPDX-License-Identifier: Apache-2.0
"""Prefill index logits without allocating a [heads, queries, keys] tensor."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _logits(
    Q,
    K,
    S,
    W,
    A,
    Z,
    Y,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    K0: tl.constexpr,
    S0: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    A0: tl.constexpr,
    Z0: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    Candidates=None,
    COMPACT: tl.constexpr = False,
):
    m = tl.program_id(0)
    kcol = tl.program_id(1) * BK + tl.arange(0, BK)
    start = tl.load(A + m * A0)
    end = tl.load(Z + m * Z0)
    if Candidates is None:
        n = kcol
        valid = (n >= start) & (n < end) & (n < N)
    else:
        # The original mask uses request-local block IDs and clips any
        # out-of-width candidate to the final packed column.
        ids = tl.load(Candidates + m * 2048 + kcol // 8)
        base = start + ids * 8
        edge = base >= N
        n = tl.where(edge, N - 1, base + kcol % 8)
        valid = (ids >= 0) & (n >= start) & (n < end) & (n < N)
        valid &= ~edge | (kcol % 8 == 0)
    h = tl.arange(0, BH)
    d = tl.arange(0, D)
    result = tl.full((BK,), -float("inf"), tl.float32)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        q = tl.load(Q + m * Q0 + h[:, None] * Q1 + d[None, :], h[:, None] < H, 0).to(
            tl.bfloat16
        )
        k = tl.load(K + n[:, None] * K0 + d[None, :], valid[:, None], 0).to(tl.bfloat16)
        weight = tl.load(W + m * W0 + h * W1, h < H, 0).to(tl.float32)
        scale = tl.load(S + n * S0, valid, 0).to(tl.float32)
        dot = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
        score = tl.sum(tl.maximum(dot * scale[None, :], 0.0) * weight[:, None], 0)
        result = tl.where(valid, score, -float("inf"))
    if COMPACT:
        tl.store(Y + m * 16384 + kcol, result)
    else:
        tl.store(Y + m * N + n, result, n < N if Candidates is None else valid)


@triton.jit(do_not_specialize=["N"])
def _panel40(Q,K,S,W,A,Z,Y,N,M:tl.constexpr,Q0:tl.constexpr,Q1:tl.constexpr,K0:tl.constexpr,S0:tl.constexpr,W0:tl.constexpr,W1:tl.constexpr,A0:tl.constexpr,Z0:tl.constexpr, B:tl.constexpr, R:tl.constexpr):
    i=tl.program_id(0)*R
    lo=tl.program_id(1)*B
    n=lo+tl.arange(0,B)
    h=tl.arange(0,32)
    d=tl.arange(0,128)
    # K and S are valid over the full aligned panel. No input pointer is
    # extrapolated at gaps between requests or at the final tile.
    enabled=(n<N)
    k=tl.load(K+n[:,None]*K0+d[None,:],enabled[:,None],0.).to(tl.bfloat16)
    s=tl.load(S+n*S0,enabled,0.).to(tl.float32)
    for j in tl.static_range(R):
        m=i+j
        start=tl.load(A+m*A0)
        end=tl.load(Z+m*Z0)
        valid=(n>=start)&(n<end)&(n<N)
        result=tl.full((B,),-float("inf"),tl.float32)
        if tl.sum(valid.to(tl.int32),0)>0:
            q=tl.load(Q+m*Q0+h[:,None]*Q1+d[None,:],h[:,None]<32,0).to(tl.bfloat16)
            w=tl.load(W+m*W0+h*W1,h<32,0).to(tl.float32)
            dot=tl.dot(q,tl.trans(k)).to(tl.bfloat16).to(tl.float32)
            score=tl.sum(tl.maximum(dot*s[None,:],0.)*w[:,None],0)
            result=tl.where(valid,score,-float("inf"))
        tl.store(Y+m*N+n,result,n<N)
def _score_panel40(q,k,s,w,a,z,y,b=128,r=4,warps=4):
    m=q.size(0);n=k.size(0)
    assert m%r==n%b==0 and q.shape[1:]==(32,128) and q.dtype==k.dtype==torch.bfloat16
    _panel40[(m//r,n//b)](q,k,s,w,a,z,y,n,m,*q.stride()[:2],k.stride(0),s.stride(0),*w.stride(),a.stride(0),z.stride(0),b,r,num_warps=warps,enable_fp_fusion=False)
    return y


@triton.jit(do_not_specialize=["N"])
def _panel54(Q,K,S,W,A,Z,Y,N,B:tl.constexpr,R:tl.constexpr,REV:tl.constexpr,SW:tl.constexpr):
    i=tl.program_id(0 if SW else 1)*R
    lo=tl.program_id(1 if SW else 0)*B
    n=lo+tl.arange(0,B)
    d=tl.arange(0,128)
    h=tl.arange(0,32)
    k=tl.load(K+n[:,None]*128+d[None,:])
    s=tl.load(S+n)
    for j in tl.static_range(R):
        m=i+j
        start=tl.load(A+m)
        end=tl.load(Z+m)
        valid=(n>=start)&(n<end)
        result=tl.full((B,),-float("inf"),tl.float32)
        if (lo+B>start)&(lo<end):
            q=tl.load(Q+m*4096+h[:,None]*128+d[None,:])
            w=tl.load(W+m*32+h)
            if REV:
                dot=tl.dot(k,tl.trans(q)).to(tl.bfloat16).to(tl.float32)
                score=tl.sum(tl.maximum(dot*s[:,None],0.)*w[None,:],1)
            else:
                dot=tl.dot(q,tl.trans(k)).to(tl.bfloat16).to(tl.float32)
                score=tl.sum(tl.maximum(dot*s[None,:],0.)*w[:,None],0)
            result=tl.where(valid,score,-float("inf"))
        tl.store(Y+m*N+n,result)
def panel54(q,k,s,w,a,z,y,b,r,rev,sw,warps):
    m=q.size(0);n=k.size(0)
    assert m%r==n%b==0 and q.shape[1:]==(32,128)
    grid=(m//r,n//b)if sw else(n//b,m//r)
    _panel54[grid](q,k,s,w,a,z,y,n,b,r,rev,sw,num_warps=warps,enable_fp_fusion=False)
    return y

def logits(q, kv, w, a, z, candidates=None):
    # Preserve the exact reference reduction order for irregular last tiles.
    if kv[0].shape[0] % 128 or kv[0].shape[0] < 2048 or q.shape[1:] != (32,128):
        assert candidates is None
        return _reference_logits(q, kv, w, a, z)
    k, scales = kv
    q = q.to(torch.bfloat16)
    k = k.to(torch.bfloat16)
    m, h, d = q.shape
    n = k.shape[0]
    out = torch.empty((m, n), device=q.device, dtype=torch.float32)
    if m and n:
        scales = scales.reshape(-1)
        if (candidates is None and m >= 64 and m % 4 == 0 and n >= 8192
                and n % 128 == 0 and (h, d) == (32, 128)
                and q.is_contiguous() and k.is_contiguous() and w.is_contiguous()
                and w.dtype == scales.dtype == torch.float32
                and a.dtype == z.dtype == torch.int32 and scales.is_contiguous()
                and a.is_contiguous() and z.is_contiguous()):
            if m%8==0 and n>=16384:
                return panel54(q,k,scales,w,a,z,out,128,8,False,False,4)
            return _score_panel40(q, k, scales, w, a, z, out)
        tile = 128 if h == 32 and d == 128 and n >= 2048 else 64
        count = n
        if candidates is not None:
            assert candidates.shape == (m, 2048)
            assert candidates.dtype == torch.int32 and candidates.is_contiguous()
            out.fill_(-float("inf"))
            count = 2048 * 8
        _logits[(m, triton.cdiv(count, tile))](
            q,
            k,
            scales,
            w,
            a,
            z,
            out,
            n,
            h,
            d,
            *q.stride()[:2],
            k.stride(0),
            scales.stride(0),
            *w.stride(),
            a.stride(0),
            z.stride(0),
            max(16, triton.next_power_of_2(h)),
            tile,
            Candidates=candidates,
            num_warps=4,
        )
    return out


@triton.jit
def _reference_kernel(
    Q,
    K,
    S,
    W,
    A,
    Z,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    K0: tl.constexpr,
    S0: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    A0: tl.constexpr,
    Z0: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0)
    n = tl.program_id(1) * BK + tl.arange(0, BK)
    h = tl.arange(0, BH)
    d = tl.arange(0, D)
    valid = (n >= tl.load(A + m * A0)) & (n < tl.load(Z + m * Z0)) & (n < N)
    result = tl.full((BK,), -float("inf"), tl.float32)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        q = tl.load(Q + m * Q0 + h[:, None] * Q1 + d[None, :], h[:, None] < H, 0).to(
            tl.bfloat16
        )
        k = tl.load(K + n[:, None] * K0 + d[None, :], valid[:, None], 0).to(tl.bfloat16)
        weight = tl.load(W + m * W0 + h * W1, h < H, 0).to(tl.float32)
        scale = tl.load(S + n * S0, valid, 0).to(tl.float32)
        dot = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
        score = tl.sum(tl.maximum(dot * scale[None, :], 0.0) * weight[:, None], 0)
        result = tl.where(valid, score, -float("inf"))
    tl.store(Y + m * N + n, result, n < N)


def _reference_logits(q, kv, w, a, z):
    k, scales = kv
    q = q.to(torch.bfloat16)
    k = k.to(torch.bfloat16)
    m, h, d = q.shape
    n = k.shape[0]
    out = torch.empty((m, n), device=q.device, dtype=torch.float32)
    if m and n:
        scales = scales.reshape(-1)
        tile = 128 if h == 32 and d == 128 and n >= 2048 else 64
        _reference_kernel[(m, triton.cdiv(n, tile))](
            q,
            k,
            scales,
            w,
            a,
            z,
            out,
            n,
            h,
            d,
            *q.stride()[:2],
            k.stride(0),
            scales.stride(0),
            *w.stride(),
            a.stride(0),
            z.stride(0),
            max(16, triton.next_power_of_2(h)),
            tile,
            num_warps=4,
        )
    return out

@triton.jit
def _check_map(Scores, Indices, Candidates, Dest, Retry,
               STRIDE: tl.constexpr):
    # Candidate IDs come from top-k over distinct request-local blocks.
    # If rank 512 ties an excluded token, request the original selection.
    row = tl.program_id(0)
    i = tl.arange(0, 512)
    idx = tl.load(Indices + row * 512 + i)
    ok = (idx >= 0) & (idx < 16384)
    y = Scores + row * 16384
    values = tl.load(y + idx, ok, -float("inf"))
    cutoff = tl.min(values, 0)
    j = tl.arange(0, 16384)
    scores = tl.load(y + j)
    bad = tl.sum((scores >= cutoff).to(tl.int32), 0)
    nonfinite = tl.sum(((scores != scores) | (scores == float("inf"))).to(tl.int32), 0)
    retry = (nonfinite > 0) | (bad != 512) | (cutoff == -float("inf")) | (cutoff != cutoff)
    tl.store(Retry + row, retry.to(tl.int32))
    block = tl.load(Candidates + row * 2048 + idx // 8, ok, -1)
    tl.store(Dest + row * STRIDE + i, tl.where(ok, block * 8 + idx % 8, -1))


def compact_topk(q, kv, w, a, z, candidates, dest):
    """Eager single-request prefill only. Return False for a full retry."""
    m = q.shape[0]
    if (not m or q.shape[1:] != (32, 128) or dest.stride(1) != 1
            or torch.cuda.is_current_stream_capturing()):
        return False
    k, scales = kv
    scales = scales.reshape(-1)
    k, q = k.to(torch.bfloat16), q.to(torch.bfloat16)
    scores = torch.empty((m, 16384), device=q.device, dtype=torch.float32)
    _logits[(m, 128)](
        q, k, scales, w, a, z, scores, k.shape[0], 32, 128,
        *q.stride()[:2], k.stride(0), scales.stride(0), *w.stride(),
        a.stride(0), z.stride(0), 32, 128,
        Candidates=candidates, COMPACT=True, num_warps=4,
    )
    idx = torch.empty((m, 512), device=q.device, dtype=torch.int32)
    starts = idx.new_zeros(m)
    ends = idx.new_full((m,), 16384)
    torch.ops._C.top_k_per_row_prefill(
        scores, starts, ends, idx, m, 16384, 1, 512
    )
    retry = idx.new_empty(m)
    _check_map[(m,)](scores, idx, candidates, dest, retry, dest.stride(0),
                     num_warps=4)
    # A host decision is only allowed for large, eager prefill chunks.
    return not retry.any().item()
