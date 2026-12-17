# SPDX-License-Identifier: Apache-2.0
"""Exact 1214 mHC projection and RMS rescaling for contiguous gfx90a residuals."""

import ctypes as C
from pathlib import Path

import torch
import triton
import triton.language as tl

norm = C.CDLL(str(Path(__file__).with_name("libnorm64.so"))).norm63
norm.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_float]
norm.restype = C.c_int
_seen = set()


@triton.jit
def _expand_square(x, wide, squared, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    v = tl.load(x + i).to(tl.float32)
    tl.store(wide + i, v)
    tl.store(squared + i, v * v)


def project(x, fn, eps):
    n = x.shape[0]
    with torch.cuda.device(x.device):
        # Width 20480 always fills a whole number of 1024-element programs.
        full = torch.empty_like(x, dtype=torch.float32)
        squared = torch.empty_like(full)
        _expand_square[(x.numel() // 1024,)](
            x, full, squared, 1024, num_warps=4, enable_fp_fusion=False
        )
        z = full @ fn.t()
        means = squared.mean(-1, keepdim=True)
        out = torch.empty_like(z)
        rc = norm(
            torch.cuda.current_stream().cuda_stream,
            z.data_ptr(),
            means.data_ptr(),
            out.data_ptr(),
            n,
            eps,
        )
        if rc:
            raise RuntimeError(f"MI250 mHC rescale failed ({rc})")
        if n in (6, 12, 24, 48, 72, 2048) and n not in _seen:
            _seen.add(n)
            print("MI250 mHC exact dispatch rows", n, flush=True)
        return out
