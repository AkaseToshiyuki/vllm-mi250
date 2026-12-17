# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 delayed mHC gates. One wave per four tokens on CDNA2."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gates(M, Scale, Base, Pre, Post, Comb, n, pre_eps, eps, post_mult):
    t = tl.program_id(0) * 4 + tl.arange(0, 4)
    i = tl.arange(0, 4)
    mask = t[:, None] < n
    off = t[:, None] * 24 + i[None, :]
    out = t[:, None] * 4 + i[None, :]
    pre = tl.load(M + off, mask, 0.0) * tl.load(Scale) + tl.load(Base + i)[None, :]
    post = tl.load(M + off + 4, mask, 0.0) * tl.load(Scale + 1)
    post += tl.load(Base + 4 + i)[None, :]
    tl.store(Pre + out, tl.sigmoid(pre) + pre_eps, mask)
    tl.store(Post + out, tl.sigmoid(post) * post_mult, mask)

    # Keep the 4x4 matrix in registers across all 20 Sinkhorn iterations.
    ij = 4 * i[:, None] + i[None, :]
    live = t[:, None, None] < n
    a = tl.load(M + 24 * t[:, None, None] + 8 + ij[None, :, :], live, 0.0)
    a = a * tl.load(Scale + 2) + tl.load(Base + 8 + ij)[None, :, :]
    a = tl.exp(a - tl.max(a, 2)[:, :, None])
    a = a / tl.sum(a, 2)[:, :, None] + eps
    a = a / (tl.sum(a, 1)[:, None, :] + eps)
    for _ in range(19):
        a = a / (tl.sum(a, 2)[:, :, None] + eps)
        a = a / (tl.sum(a, 1)[:, None, :] + eps)
    tl.store(Comb + 16 * t[:, None, None] + ij[None, :, :], a, live)


def gates(mixes, scale, base, pre_eps, eps, post_mult):
    n = mixes.shape[0]
    pre = mixes.new_empty((n, 4))
    post = torch.empty_like(pre)
    comb = mixes.new_empty((n, 4, 4))
    with torch.cuda.device(mixes.device):
        _gates[(triton.cdiv(n, 4),)](
            mixes,
            scale,
            base,
            pre,
            post,
            comb,
            n,
            pre_eps,
            eps,
            post_mult,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return pre, post, comb


@triton.jit
def _collapse(Residual, Carry, Out, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for h in tl.static_range(4):
        src = tl.load(Residual + (4 * row + h) * 5120 + i).to(tl.float32)
        acc += src * tl.load(Carry + 4 * row + h)
    tl.store(Out + row * 5120 + i, acc)


def collapse(residual, carry):
    """Avoid two full [tokens, 4, 5120] FP32 temporaries in delayed mHC."""
    out = residual.new_empty((residual.shape[0], 5120))
    with torch.cuda.device(residual.device):
        _collapse[(20, residual.shape[0])](
            residual, carry, out, 256, num_warps=2, enable_fp_fusion=False
        )
    return out


@triton.jit
def _post4(X, R, P, C, Y, B: tl.constexpr):
    # [tokens,4,5120]. Keep the four-term FP32 inner product in order,
    # then add the separately rounded post product before BF16 conversion.
    t = tl.program_id(1)
    i = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.arange(0, 4)
    x = tl.load(X + t * 5120 + i).to(tl.float32)
    p = tl.load(P + 4 * t + h)
    post = x[None, :] * p[:, None]
    acc = tl.full((4, B), 0., tl.float32)
    for j in tl.static_range(4):
        coeff = tl.load(C + t * 16 + 4 * j + h)
        r = tl.load(R + (4 * t + j) * 5120 + i).to(tl.float32)
        acc = tl.fma(r[None, :], coeff[:, None], acc)
    tl.store(Y + (4 * t + h[:, None]) * 5120 + i[None, :], acc + post)


def post4(x, residual, post_layer_mix, comb_res_mix, block=256):
    result = torch.empty_like(residual)
    with torch.cuda.device(x.device):
        _post4[(5120 // block, residual.size(0))](
            x, residual, post_layer_mix, comb_res_mix, result, block,
            num_warps=2, enable_fp_fusion=False,
        )
    return result
