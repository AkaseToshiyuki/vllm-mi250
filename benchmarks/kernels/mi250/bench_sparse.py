# SPDX-License-Identifier: Apache-2.0
"""Check the 1214 MI250 sparse prefill dispatch against the unfused implementation.

Use one visible gfx90a device with the prepared vLLM package. No weights
are needed. This runs in a standalone process. The reference bypasses
the gather fast path only while recording its own graph. For a quick
correctness check, use --smoke. Output timings are in microseconds.
"""

import json
import statistics as st
import sys
from contextlib import nullcontext
from unittest.mock import patch

import torch
import triton
from vllm.models.deepseek_v41.amd.ops import gather70
from vllm.models.deepseek_v41.amd.ops import sparse78 as att78
from vllm.models.deepseek_v41.common.ops.cache_utils import (
    dequantize_and_gather_k_cache_triton as gather,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _rocm_sparse_attn_prefill_triton as attn,
)

device = "cuda"


def pool(b, n, bs):
    pages = triton.cdiv(n, bs)
    t = torch.randint(
        0, 256, (b * pages, bs * 584 + 64), dtype=torch.uint8, device=device
    )
    p = t[:, : bs * 576].view(-1, bs, 576)
    p[:, :, :448].random_(0, 127)
    p[:, ::2, :448].bitwise_or_(128)
    p[:, :, 448:] = torch.randn(
        (b * pages, bs, 64), device=device, dtype=torch.bfloat16
    ).view(torch.uint8)
    t[:, bs * 576 : bs * 584].random_(117, 123)
    return t[:, : bs * 584].view(-1, bs, 584), torch.randperm(
        b * pages, dtype=torch.int32, device=device
    ).reshape(b, -1)


def case(r, n, b, bc):
    N = n + 13
    W = 128 + triton.cdiv(r, b)
    M = N + W + 4
    c, ct = pool(b, n, bc)
    w, wt = pool(b, n + 27, 64)
    s = torch.full((b,), n + 17, device=device, dtype=torch.int32)
    t = torch.full_like(s, W)
    s -= torch.arange(b, device=device, dtype=torch.int32)
    h = torch.full_like(s, n) - torch.arange(b, device=device, dtype=torch.int32)
    kv = torch.empty((b, M, 512), dtype=torch.bfloat16, device=device)
    q = torch.randn((r, 8, 512), dtype=kv.dtype, device=device)
    sk = torch.randn((8,), device=device)
    ref = torch.empty_like(q)
    out = torch.empty_like(q)
    ids = torch.empty((r, 640), dtype=torch.int32, device=device)
    req = torch.arange(r, device=device, dtype=torch.int32) % b
    ids[:, :512] = torch.randint(0, n - b, (r, 512), dtype=torch.int32, device=device)
    ids[:, 512:] = (
        N
        + torch.arange(128, device=device)[None, :]
        + (torch.arange(r, device=device) // b)[:, None]
    )
    ids += M * req[:, None]
    lens = torch.full((r,), 640, dtype=torch.int32, device=device)

    def actual(k):
        if k < 2:
            gather(kv, c, h, None, ct, bc, 0, False, n)
            gather(kv, w, s, t, wt, 64, N)
        if k == 0:
            attn(q, kv.view(-1, 512), ids, 512**-0.5, sk, 448, 64, lens, ref)
        else:
            att78.run(
                q,
                out,
                sk,
                512**-0.5,
                ids,
                lens,
                kv,
                c,
                w,
                ct,
                wt,
                s,
                t,
                bc,
                64,
                M,
                N,
                k - 1,
            )

    branch = att78.choose(q, out, sk, ids[:, :512], c, w, ct, wt, s, t, bc, 64, M, N)
    assert 0 <= branch <= 2
    ks = [0, 1 + branch]
    graphs = {}
    for k in ks:
        with (
            patch.object(gather70, "gather", return_value=False)
            if k == 0
            else nullcontext()
        ):
            actual(k)
            actual(k)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                actual(k)
            graphs[k] = g
    dif = [0] * 4
    full = ids.clone()
    for j in range(4):
        if j == 1:
            ids[:, 1::5] = -1
            lens[0] = 0
        if j == 2:
            ids.copy_(full)
            lens.random_(1, 641)
            ids[:, 0] = M * b
        if j == 3:
            ids.copy_(full)
            lens.fill_(640)
        q.normal_()
        sk.normal_()
        for k in ks:
            graphs[k].replay()
            if not k:
                assert ref.isfinite().all()
            else:
                dif[k] += int((out.view(torch.int16) != ref.view(torch.int16)).sum())
    assert sum(dif) == 0, (r, n, b, bc, branch, dif)
    times = {k: [] for k in ks}
    for j in range(7):
        for i in range(len(ks)):
            k = ks[(i + j) % len(ks)]
            g = graphs[k]
            g.replay()
            p, u = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            loops = 5 if r < 256 else 2
            p.record()
            for it in range(loops):
                g.replay()
            u.record()
            u.synchronize()
            times[k].append(round(p.elapsed_time(u) * 1000 / loops, 3))
    print(
        json.dumps(
            dict(
                q=r,
                n=n,
                b=b,
                bs=bc,
                diff=dif,
                checked=r * 8 * 512 * 4,
                branch=branch,
                us=[st.median(times[k]) for k in ks],
                times=times,
            )
        ),
        flush=True,
    )


def main():
    smoke = sys.argv[1:] == ["--smoke"]
    if not smoke and sys.argv[1:]:
        raise SystemExit("Only --smoke is supported")
    assert torch.cuda.device_count() == 1
    assert "gfx90a" in torch.cuda.get_device_properties(0).gcnArchName
    assert torch.cuda.mem_get_info()[0] > 2.5 * 2**30
    torch.cuda.set_per_process_memory_fraction(0.022 if smoke else 0.033)
    torch.manual_seed(784)
    cases = [
        (6, 102400, 1, 32),
        (24, 204800, 1, 64),
        (64, 102400, 1, 32),
        (128, 204800, 1, 64),
        (256, 102400, 1, 32),
        (256, 204800, 1, 64),
        (512, 204800, 1, 64),
        (1024, 102400, 1, 32),
        (2048, 204800, 1, 64),
        (32, 65536, 4, 32),
        (96, 204751, 4, 64),
        (128, 8192, 1, 64),
        (512, 16384, 4, 32),
        (1, 480017, 1, 64),
        (48, 204800, 3, 64),
        (384, 204800, 4, 32),
        (640, 204800, 4, 64),
        (128, 66000, 2, 32),
        (48, 16000, 2, 64),
        (32, 20804, 1, 32),
        (18, 8800, 3, 32),
        (96, 32760, 2, 32),
        (384, 480005, 1, 64),
        (48, 4096, 3, 32),
    ]
    if smoke:
        cases = [(6, 102400, 1, 32), (192, 385000, 1, 64), (128, 8192, 1, 64)]
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for x in cases:
            case(*x)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
