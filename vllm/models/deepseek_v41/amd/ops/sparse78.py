# SPDX-License-Identifier: Apache-2.0
"""Stable sparse page selection and index-preserving CDNA2 attention."""
from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _compact(ID, LEN, OUT, COUNTS, CA, WA, CP, WP, SEQ, TAKE, cap,
             M, N, cs, ws, ct, wt, maxc, maxw, nc, nw, width,
             BS: tl.constexpr, BW: tl.constexpr, B: tl.constexpr, PAGED: tl.constexpr):
    # Retain holes-as-deletions semantics of the original ragged conversion.
    row = tl.program_id(0)
    j = tl.arange(0, B)
    n = tl.minimum(tl.load(LEN + row), width)
    x = tl.load(ID + row * width + j, j < n, -1)
    valid = (x >= 0) & (x < cap)
    offs = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.store(COUNTS + row, tl.sum(valid.to(tl.int32), 0))
    if PAGED:
        req = tl.where(valid, x // M, 0)
        p = x - req * M
        hist = valid & (p < N)
        swa = valid & (p >= N)
        seq = tl.load(SEQ + req, valid, 0)
        take = tl.load(TAKE + req, valid, 0)
        pos = tl.where(swa, seq - take + p - N, 0)
        ci = tl.load(CP + req * ct + p // BS, hist & (p // BS < maxc), 0)
        wi = tl.load(WP + req * wt + pos // BW, swa & (pos >= 0) & (pos // BW < maxw), 0)
        # Never turn a sentinel page into a physical pointer.
        available = tl.where(hist, (ci >= 0) & (ci < nc) & (p // BS < maxc),
                             (wi >= 0) & (wi < nw) & (pos >= 0) & (pos // BW < maxw))
        # Addresses, not offsets relative to a potentially unrelated allocation.
        c = CA.to(tl.int64) + ci.to(tl.int64) * cs
        w = WA.to(tl.int64) + wi.to(tl.int64) * ws
        data = tl.where(hist, c + (p % BS)*576, w + (pos % BW)*576)
        scales = tl.where(hist, c + BS*576 + (p % BS)*8, w + BW*576 + (pos % BW)*8)
        base = OUT + row * width * 2 + offs
        tl.store(base, tl.where(available, data, 0), valid)
        tl.store(base + width, tl.where(available, scales, 0), valid)
    else:
        tl.store(OUT + row * width + offs, x, valid)


@triton.jit
def _read_pages(ADDR, offs, mask, width):
    ptr = tl.load(ADDR + offs, mask, 0)
    mask = mask & (ptr != 0)
    data = ptr.to(tl.pointer_type(tl.uint8))
    scales = tl.load(ADDR + width + offs, mask, 0).to(tl.pointer_type(tl.uint8))
    d = tl.arange(0, 512)
    raw = tl.load(data[:,None]+d[None,:], mask[:,None], 0)
    sc = tl.load(scales[:,None]+tl.arange(0,8)[None,:], mask[:,None], 127)
    v = tl.reshape(raw.to(tl.float8e4nv, bitcast=True).to(tl.float32), (16,8,64))
    amp = tl.exp2(sc.to(tl.float32)-127.)
    x = tl.reshape(v*amp[:,:,None], (16,512)).to(tl.bfloat16)
    rp = (data+448).to(tl.pointer_type(tl.bfloat16))
    rope = tl.load(rp[:,None]+(d[None,:]-448),mask[:,None] & (d[None,:]>=448),0.)
    return tl.where(d[None,:]<448,x,rope).to(tl.bfloat16)


@triton.jit
def _sparse78(
    q_ptr,
    kv_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    attn_sink_ptr,
    out_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    kv_stride_n,
    kv_stride_d,
    out_stride_t,
    out_stride_h,
    out_stride_d,
    num_heads,
    head_dim,
    num_kv,
    scale,
    width, PAGED: tl.constexpr, ALIGNED: tl.constexpr,
    HAS_ATTN_SINK: tl.constexpr,
    OUT_DV: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_idx = tl.program_id(0)
    pid_h = tl.program_id(1)

    head_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    dim_offsets = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < num_heads
    dim_mask = dim_offsets < head_dim

    q = tl.load(
        q_ptr
        + query_idx * q_stride_t
        + head_offsets[:, None] * q_stride_h
        + dim_offsets[None, :] * q_stride_d,
        mask=head_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    kv_start = query_idx * width
    kv_len = tl.load(kv_indptr_ptr + query_idx)
    k_offsets = tl.arange(0, BLOCK_K)
    for k_start in tl.range(0, kv_len, BLOCK_K):
        k_pos = k_start + k_offsets
        valid = k_pos < kv_len
        if PAGED:
            kv = _read_pages(kv_indices_ptr, 2*kv_start+k_pos, valid, width)
        else:
            if ALIGNED:
                idx = kv_start + k_pos
            else:
                idx = tl.load(kv_indices_ptr + kv_start + k_pos, valid, 0)
            kv = tl.load(kv_ptr + idx.to(tl.int64)[:,None] * kv_stride_n
                         + dim_offsets[None,:] * kv_stride_d,
                         valid[:,None] & dim_mask[None,:], 0.)

        scores = tl.dot(q, tl.trans(kv)) * scale
        scores = tl.where(head_mask[:, None] & valid[None, :], scores, neg_large)

        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(head_mask[:, None] & valid[None, :], p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new
        l_i = l_new

    if HAS_ATTN_SINK:
        sink = tl.load(
            attn_sink_ptr + head_offsets, mask=head_mask, other=neg_large
        ).to(tl.float32)
        m_final = tl.maximum(m_i, sink)
        alpha = tl.exp(m_i - m_final)
        l_final = l_i * alpha + tl.exp(sink - m_final)
        denom = tl.maximum(l_final, 1.0e-30)
        out = tl.where(
            l_final[:, None] > 0.0,
            (acc * alpha[:, None]) / denom[:, None],
            0.0,
        )
    else:
        denom = tl.maximum(l_i, 1.0e-30)
        out = tl.where(l_i[:, None] > 0.0, acc / denom[:, None], 0.0)

    tl.store(
        out_ptr
        + query_idx * out_stride_t
        + head_offsets[:, None] * out_stride_h
        + dim_offsets[None, :] * out_stride_d,
        out,
        mask=head_mask[:, None] & (dim_offsets[None, :] < OUT_DV),
    )


@triton.jit
def _selected(Addr, Counts, Kv, width):
    row = tl.program_id(0)
    i = 16*tl.program_id(1) + tl.arange(0,16)
    n = tl.load(Counts+row)
    if 16*tl.program_id(1)<n:
        v = _read_pages(Addr, 2*width*row+i, i<n, width)
        tl.store(Kv + (row*width+i)[:,None]*512 + tl.arange(0,512)[None,:],
                 v, (i<n)[:,None])


def run(q, out, sink, scale, ids, lens, kv, C, W, cp, wp, seq, take, bc, bw, M, N, mode):
    r = q.shape[0]
    _path(mode)
    ids = ids.reshape(r, -1)
    width = ids.shape[1]
    pg = mode != 0
    counts = torch.empty(r,dtype=torch.int32,device=q.device)
    loc = torch.empty((r, width * (2 if pg else 1)),
                      device=q.device, dtype=torch.int64 if pg else torch.int32)
    _compact[(r,)](ids,lens,loc,counts,C,W,cp,wp,seq,take,seq.numel()*M,
                   M,N,C.stride(0),W.stride(0),cp.stride(0),wp.stride(0),
                   cp.size(1),wp.size(1),C.size(0),W.size(0),width,bc,bw,triton.next_power_of_2(width),pg,
                   num_warps=4)
    if mode >= 2:
        # Reuse a prefix of the caller-provided BF16 workspace. The size
        # guard runs on CPU metadata before either gather is issued.
        packed = kv.view(-1,512)[:r*width]
        assert packed.shape[0] == r*width
        _selected[(r,triton.cdiv(width,16))](loc,counts,packed,width,num_warps=4)

        kv = packed
    _sparse78[(r,1)](q,kv,loc,counts,sink,out,*q.stride(),512,1,*out.stride(),8,
                       512,seq.numel()*M,float(scale),width,mode==1,mode>=2,sink is not None,
                       out.size(-1),16,512,16,num_warps=2 if r>=24 else 4,
                       **({"num_stages":1} if r>=24 else {}))
    return out



@lru_cache(maxsize=3)
def _path(mode):
    print(f"MI250 prefill78 path={mode}", flush=True)


def _pages(t, bs):
    return (
        t.dtype == torch.uint8 and t.ndim == 3 and t.shape[1:] == (bs, 584)
        and t.stride(0) >= bs * 584 and t.stride(0) % 2 == 0
        and t.stride(1) == 584 and t.stride(2) == 1
    )


def choose(q, out, sink, idx, c, w, cp, wp, seq, take, bc, bw, m, n):
    # No device reduction or D2H sync. q and n are the CPU chunk plan.
    r, batch = q.shape[0], seq.numel()
    if not (
        0 < r <= 2048 and 0 < batch <= 12 and 0 < n < m
        and q.shape[1:] == (8, 512) and out.shape == q.shape
        and q.dtype == out.dtype == torch.bfloat16 and q.is_cuda
        and out.stride(-1) == q.stride(-1) == 1
        and idx.shape == (r, 512) and idx.dtype == torch.int32
        and bc in (32, 64) and 0 < bw <= 512
        and _pages(c, bc) and _pages(w, bw)
        and seq.shape == take.shape == (batch,)
        and seq.is_contiguous() and take.is_contiguous()
        and cp.ndim == wp.ndim == 2 and cp.size(0) == wp.size(0) == batch
        and cp.stride(-1) == wp.stride(-1) == 1
        and cp.dtype == wp.dtype == seq.dtype == take.dtype == torch.int32
        and all(t.device == q.device for t in (out, idx, c, w, cp, wp, seq, take))
        and (sink is None or (sink.is_contiguous() and sink.numel() >= 8
                              and sink.device == q.device))
    ):
        return -1
    # Use 16-key streaming for large pages with moderate demand and
    # enough concurrency to hide dequantization. For short extensions,
    # stage only selected rows. For bulk prefill reuse the dense gather.
    area = batch * n
    if area >= 65536 and 640*r <= batch*m:
        if r <= 128 and area >= r * 1500:
            return 2
        if 192 <= r <= 512 and area >= r * 2000:
            return 1
    return 0
