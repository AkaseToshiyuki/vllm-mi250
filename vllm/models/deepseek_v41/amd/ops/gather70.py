# SPDX-License-Identifier: Apache-2.0
"""Bounded FP8 page gathers for 1214 prefill on MI250."""
from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["offset", "out_stride", "max_blocks"])
def _rows(
    out, cache, lens, pages, take, out_stride, max_blocks, offset,
    block_bytes: tl.constexpr, bs: tl.constexpr, record: tl.constexpr,
    fnuz: tl.constexpr, rows: tl.constexpr,
):
    b = tl.program_id(1)
    seq = tl.load(lens + b)
    if take is None:
        count = seq
    else:
        count = tl.load(take + b)
    first = seq - count
    d = tl.arange(0, 512)
    # A worker owns complete output rows. Use int64 for physical addresses
    # because the page pool can be larger than 2 GiB on one GCD.
    base = tl.program_id(0) * rows
    i = base + tl.arange(0, rows)
    valid = i < count
    pos = first + i
    block = tl.load(pages + b * max_blocks + pos // bs, valid, 0)
    pool = cache + block.to(tl.int64) * block_bytes
    dst = out + b.to(tl.int64) * out_stride + (offset + i).to(tl.int64) * 512
    if record == 528:
        data = pool + pos % bs * 528
        scales = data + 512
        groups: tl.constexpr = 16
    else:
        tl.static_assert(record == 584)
        data = pool + pos % bs * 576
        scales = pool + bs * 576 + pos % bs * 8
        groups: tl.constexpr = 8
    q = tl.load(data[:, None] + d[None, :], valid[:, None], 0)
    sc = tl.load(
        scales[:, None] + tl.arange(0, groups)[None, :], valid[:, None], 127
    )
    if record == 584:
        tail = tl.arange(0, 64)
        rope = tl.load(
            (data + 448).to(tl.pointer_type(tl.bfloat16))[:, None] + tail[None, :],
            valid[:, None], 0.0,
        )
    if fnuz:
        fp = q.to(tl.float8e4b8, bitcast=True)
    else:
        fp = q.to(tl.float8e4nv, bitcast=True)
    values = tl.reshape(fp.to(tl.float32), (rows, groups, 512 // groups))
    scale = tl.exp2(sc.to(tl.float32) - 127.0)
    result = tl.reshape(values * scale[:, :, None], (rows, 512))
    if record == 584:
        tl.store(dst[:, None] + d[None, :], result.to(tl.bfloat16),
                 valid[:, None] & (d[None, :] < 448))
        tl.store(dst[:, None] + 448 + tail[None, :], rope, valid[:, None])
    else:
        tl.store(dst[:, None] + d[None, :], result.to(tl.bfloat16), valid[:, None])


@lru_cache(maxsize=32)
def _note(size, bs, window):
    print(f"MI250 gather70 size={size} bs={bs} window={int(window)}", flush=True)


def gather(out, cache, lens, take, pages, bs, offset, fnuz):
    if cache.ndim == 2 and cache.shape[1] == bs * 584 and cache.stride(1) == 1:
        cache = cache.view(cache.shape[0], bs, 584)
    if not (
        out.ndim == 3 and out.shape[2] == 512 and out.dtype == torch.bfloat16
        and out.stride(1) == 512 and out.stride(2) == 1
        and 0 <= offset < out.shape[1] and 0 < out.shape[0] <= 64
        and bs > 0 and cache.dtype == torch.uint8 and cache.ndim == 3
        and cache.shape[1] == bs and cache.shape[2] in (528, 584)
        and cache.stride(0) >= bs * cache.shape[2]
        and cache.stride(0) % 2 == 0 and cache.stride(2) == 1
        and cache.stride(1) == cache.shape[2]
        and lens.shape == (out.shape[0],) and lens.is_contiguous()
        and pages.ndim == 2 and pages.shape[0] == out.shape[0]
        and pages.stride(0) == pages.shape[1] and pages.stride(1) == 1
        and lens.dtype == pages.dtype == torch.int32
        and lens.device == pages.device == cache.device == out.device
        and (take is None or (take.shape == lens.shape and take.device == out.device
             and take.dtype == torch.int32 and take.is_contiguous()))
    ):
        return False
    if out.shape[0] * (out.shape[1] - offset) < 8192:
        return False
    size = cache.shape[2]
    _note(size, bs, take is not None)
    workers = triton.cdiv(out.shape[1] - offset, 8)
    _rows[(workers, out.shape[0])](
        out, cache, lens, pages, take, out.stride(0), pages.stride(0), offset,
        cache.stride(0), bs, size, fnuz, 8, num_warps=4,
    )
    return True
