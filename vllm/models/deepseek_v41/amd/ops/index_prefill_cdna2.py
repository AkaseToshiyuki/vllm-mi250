# SPDX-License-Identifier: Apache-2.0
"""Prefill index logits without allocating a [heads, queries, keys] tensor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _logits(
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


def logits(q, kv, w, a, z):
    k, scales = kv
    q = q.to(torch.bfloat16)
    k = k.to(torch.bfloat16)
    m, h, d = q.shape
    n = k.shape[0]
    out = torch.empty((m, n), device=q.device, dtype=torch.float32)
    if m and n:
        scales = scales.reshape(-1)
        tile = 128 if h == 32 and d == 128 and n >= 2048 else 64
        _logits[(m, triton.cdiv(n, tile))](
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
