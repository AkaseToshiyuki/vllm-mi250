# SPDX-License-Identifier: Apache-2.0
"""Direct routed MXFP4 GEMV for small DSV4.1 decoding batches on CDNA2."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from vllm.platforms.rocm import on_gfx90a


@triton.jit
def _e2m1(bits):
    # 0, 0.5, 1, 1.5, 2, 3, 4, 6. The low nibble comes first.
    mag = bits & 7
    normal = ((mag + 252) << 22).to(tl.float32, bitcast=True)
    value = tl.where(mag < 2, mag * 0.5, normal)
    return tl.where((bits & 8) != 0, -value, value)


@triton.jit
def _routed_gemv(
    X,
    W,
    S,
    Ids,
    Gamma,
    Y,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    DOWN: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(Ids + slot).to(tl.int32)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    dst = Y + slot * N + cols
    if (expert < 0) | (expert >= E):
        tl.store(dst, tl.full((BN,), 0.0, tl.float32))
        return
    # StridedLayout(-2) for values, StridedLayout() for scales in tk 3.8.
    w = W + (expert * N + cols[:, None]) * (K // 2)
    s = S + expert * (K // 32) * N + cols[:, None]
    x = X + (slot if DOWN else slot // TOP) * K
    k = tl.arange(0, BK // 2)
    acc = tl.full((BN, BK // 2), 0.0, tl.float32)
    for start in range(0, K, BK):
        byte = tl.load(w + start // 2 + k[None, :]).to(tl.int32)
        ex = tl.load(s + (start // 32 + k[None, :] // 16) * N).to(tl.int32)
        scale = (ex << 23).to(tl.float32, bitcast=True)
        scale = tl.where(ex == 0, 5.877471754111438e-39, scale)
        scale = tl.where(ex == 255, float("nan"), scale)
        even = tl.load(x + start + 2 * k).to(tl.float32)
        odd = tl.load(x + start + 2 * k + 1).to(tl.float32)
        acc += (_e2m1(byte) * even[None, :] + _e2m1(byte >> 4) * odd[None, :]) * scale
    out = tl.sum(acc, 1)
    if DOWN:
        out *= tl.load(Gamma + slot).to(tl.float32)
    tl.store(dst, out)


@triton.jit
def _reduce_slots(Down, Out, K: tl.constexpr, TOP: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(1)
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(TOP):
        acc += tl.load(Down + (t * TOP + j) * K + i).to(tl.float32)
    tl.store(Out + t * K + i, acc)


@triton.jit
def _invert_permutation(Order, Keys, Inverse, Size, Experts, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Order + i, mask=i < Size, other=0)
    key = tl.load(Keys + i, mask=i < Size, other=Experts)
    tl.store(Inverse + slot, tl.where(key < Experts, i, -1), mask=i < Size)


@triton.jit
def _pack_routes(Ids, Weights, Counts, Tokens, Gates, Inverse,
                 E: tl.constexpr, TOP: tl.constexpr,
                 SIZE: tl.constexpr, BLOCK: tl.constexpr):
    # One workgroup for each local expert, plus one for non-local slots.
    # Pack in the same stable token order as sort. Do not dispatch the
    # non-local tail through expert zero. Keep static buffers for graphs.
    expert = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    raw = tl.load(Ids + i, mask=i < SIZE, other=-1).to(tl.int32)
    key = tl.where((raw >= 0) & (raw < E), raw, E)
    owned = (key == expert) & (i < SIZE)
    first = tl.sum((key < expert).to(tl.int32), axis=0)
    dest = first + tl.cumsum(owned.to(tl.int32), axis=0) - 1
    if expert < E:
        tl.store(Counts + expert, tl.sum(owned.to(tl.int32), axis=0))
    gate = tl.load(Weights + i, mask=owned, other=0.0).to(tl.float32)
    tl.store(Gates + dest, tl.where(expert < E, gate, 0.0), mask=owned)
    tl.store(Tokens + dest, i // TOP, mask=owned)
    tl.store(Inverse + i, tl.where(expert < E, dest, -1), mask=owned)


def pack_routes(ids, weights, experts=48):
    n = ids.numel()
    counts = torch.empty(experts, device=ids.device, dtype=torch.int32)
    tokens = torch.empty(n, device=ids.device, dtype=torch.int32)
    gates = torch.empty(n, device=ids.device, dtype=torch.float32)
    inverse = torch.empty_like(tokens)
    _pack_routes[(experts + 1,)](
        ids, weights, counts, tokens, gates, inverse, experts, ids.shape[1],
        n, triton.next_power_of_2(n), num_warps=1 if n <= 128 else 4
    )
    return counts, tokens, gates, inverse


def group_local_routes(ids, experts):
    """Keep the ragged allocation static while excluding nonlocal rows."""
    flat = ids.flatten()
    keys, order = torch.sort(torch.where(flat >= 0, flat, experts), stable=True)
    bounds = torch.arange(experts + 1, dtype=keys.dtype, device=keys.device)
    edges = torch.searchsorted(keys, bounds, out_int32=True)
    inverse = torch.empty_like(keys, dtype=torch.int32)
    _invert_permutation[(triton.cdiv(flat.numel(), 256),)](
        order, keys, inverse, flat.numel(), experts, 256
    )
    return edges[1:] - edges[:-1], order, inverse


@triton.jit
def _combine_ragged(
    Down, Inverse, Out, Stride, ColStride, K: tl.constexpr, TOP: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(1)
    cols = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(TOP):
        idx = tl.load(Inverse + row * TOP + j)
        acc += tl.load(
            Down + idx * Stride + cols * ColStride, mask=idx >= 0, other=0
        ).to(tl.float32)
    tl.store(Out + row * K + cols, acc)


def combine_local_routes(down, inverse, output, topk=6):
    """Skip the undefined tail of the grouped GEMM, including all-remote rows."""
    _combine_ragged[(5120 // 256, output.shape[0])](
        down, inverse, output, down.stride(0), down.stride(1), 5120, topk, 256, num_warps=1
    )


def _storage(tensor):
    return getattr(getattr(tensor, "storage", None), "data", None)


def try_routed_gemv(output, x, w13, w2, weights, ids, quant, activate, activation):
    m, hidden = x.shape
    if not (
        0 < m <= 6
        and hidden == 5120
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and on_gfx90a()
        and x.is_contiguous()
        and output.dtype == x.dtype
        and output.shape == x.shape
        and output.is_contiguous()
        and ids.shape == (m, 6)
        and weights.shape == ids.shape
        and ids.is_contiguous()
        and weights.dtype in (torch.float32, torch.bfloat16)
        and ids.dtype in (torch.int32, torch.int64)
        and x.device == output.device == weights.device == ids.device
        and weights.is_contiguous()
        and quant.gemm1_clamp_limit == 10.0
        and quant.w1_bias is None
        and quant.w2_bias is None
    ):
        return False
    p1 = getattr(quant, "w1_precision", None)
    p2 = getattr(quant, "w2_precision", None)
    if any(getattr(p, "b_microblock_size", None) != 32 for p in (p1, p2)):
        return False
    up, down = _storage(w13), _storage(w2)
    s1, s2 = _storage(p1.b_mx_scale), _storage(p2.b_mx_scale)
    if any(
        a is None or a.dtype != torch.uint8 or a.device != x.device
        for a in (up, down, s1, s2)
    ):
        return False
    experts = up.shape[0]
    if not (
        experts == 48
        and up.shape == (experts, 2560, 4608)
        and down.shape == (experts, 1152, 5120)
        and up.transpose(1, 2).is_contiguous()
        and down.transpose(1, 2).is_contiguous()
        and s1.shape == (experts, 160, 4608)
        and s2.shape == (experts, 72, 5120)
        and s1.is_contiguous()
        and s2.is_contiguous()
    ):
        return False
    slots = m * 6
    with torch.cuda.device(x.device):
        inter = x.new_empty((slots, 4608))
        mid = x.new_empty((slots, 2304))
        result = x.new_empty((slots, 5120))
        _routed_gemv[(4608 // 4, slots)](
            x,
            up,
            s1,
            ids,
            weights,
            inter,
            experts,
            4608,
            5120,
            6,
            False,
            4,
            128,
            num_warps=1,
        )
        activate(activation, mid, inter)
        _routed_gemv[(5120 // 4, slots)](
            mid,
            down,
            s2,
            ids,
            weights,
            result,
            experts,
            5120,
            2304,
            6,
            True,
            4,
            128,
            num_warps=1,
        )
        _reduce_slots[(5120 // 256, m)](result, output, 5120, 6, 256, num_warps=1)
    return True

@triton.jit
def _local_act(X, Y, Last, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row < tl.load(Last):
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        ptr = X + row * (2 * H) + col
        g = tl.load(ptr, col < H, 0)
        u = tl.load(ptr + H, col < H, 0).to(tl.float32)
        g = tl.minimum(g.to(tl.float32), 10., tl.PropagateNan.ALL)
        u = tl.maximum(u, -10., tl.PropagateNan.ALL)
        u = tl.minimum(u, 10., tl.PropagateNan.ALL)
        z = (g / (libdevice.exp(-g) + 1.)) * u
        tl.store(Y + row * H + col, z, col < H)


def local_activation(inter, output, offsets):
    # Only the contiguous local prefix enters the second ragged GEMM.
    h = output.shape[1]
    _local_act[(output.shape[0], triton.cdiv(h, 1024))](
        inter, output, offsets[-1:], h, 1024,
        num_warps=4,
    )
