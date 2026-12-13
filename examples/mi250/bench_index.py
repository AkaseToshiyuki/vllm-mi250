# SPDX-License-Identifier: Apache-2.0
"""Compare CDNA2 index scoring with vLLM PyTorch references on one GCD."""

import statistics

import torch

from vllm.platforms.rocm import on_gfx90a
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops
from vllm.v1.worker.workspace import init_workspace_manager


def measure(fn):
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 100)
    return statistics.median(times)


def check(label, ref, fast, end):
    a, b = ref()[:, :end], fast()[:, :end]
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    finite = torch.isfinite(a)
    error = (a[finite] - b[finite]).abs().max().item()
    overlap = []
    for x, y in zip(a, b):
        k = min(int(torch.isfinite(x).sum()), 512)
        left, right = x.topk(k).indices, y.topk(k).indices
        overlap.append(torch.isin(left, right).float().mean().item())
    base, fused = measure(ref), measure(fast)
    print(
        label,
        "max_abs",
        error,
        "min_top512_overlap",
        min(overlap),
        "torch_us",
        base,
        "triton_us",
        fused,
        "ratio",
        base / fused,
        flush=True,
    )


def check_verification(q, k, w, scale, cache, table, page):
    # Verify both layouts accepted by the speculative decoding caller. Only
    # the in-range prefix of the output workspace is defined by this op.
    table = torch.cat((table, table.flip(1)))
    n = k.shape[0]
    indices = (
        table.long()[:, :, None] * page + torch.arange(page, device="cuda")
    ).reshape(2, n)
    query = q[:12].view(2, 6, 32, 128)
    for per_row in (True, False):
        lengths = torch.tensor(
            [[0, 1, 15, 16, 31, 32], [63, 64, 127, 512, n - 1, n]]
            if per_row
            else [4, n],
            device="cuda",
            dtype=torch.int32,
        )
        logits = ops.rocm_fp8_paged_mqa_logits(
            query, cache, w[:12], lengths, table, None, n, compress_ratio=2
        )
        for row in range(12):
            b, t = divmod(row, 6)
            end = int(lengths[b, t]) if per_row else max(int(lengths[b]) - 5 + t, 0)
            if not end:
                continue
            ids = indices[b, :end]
            expected = ((k.float()[ids] @ q[row].float().T).relu() * w[row]).sum(
                1
            ) * scale[ids, 0]
            torch.testing.assert_close(
                logits[row, :end], expected, rtol=1e-4, atol=1e-4
            )
    print("verification page", page, "per-row and per-sequence PASS", flush=True)


@torch.inference_mode()
def main():
    assert on_gfx90a()
    torch.manual_seed(1017)
    init_workspace_manager(torch.device("cuda:0"))
    fp8 = torch.float8_e4m3fn
    m, n, h, d = 128, 4096, 32, 128
    q = torch.randn(m, h, d, device="cuda").to(fp8)
    k = torch.randn(n, d, device="cuda").to(fp8)
    w = torch.randn(m, h, device="cuda") / h
    scale = torch.rand(n, 1, device="cuda")
    lo = torch.arange(m, dtype=torch.int32, device="cuda") % 3
    hi = n - lo
    args = q, (k, scale), w, lo, hi
    check(
        "prefill",
        lambda: ops.fp8_mqa_logits_torch(*args),
        lambda: ops.rocm_fp8_mqa_logits(*args),
        n,
    )
    for page in (32, 64):
        p = n // page
        cache = torch.empty(p, page * (d + 4), dtype=torch.uint8, device="cuda")
        cache[:, : page * d] = (
            k.view(torch.uint8)
            .reshape(p, page // 16, 16, d // 16, 16)
            .transpose(2, 3)
            .reshape(p, -1)
        )
        cache[:, page * d :] = scale.view(torch.uint8).reshape(p, -1)
        table = torch.randperm(p, dtype=torch.int32, device="cuda")[None, :]
        length = torch.tensor([[n - 7]], device="cuda", dtype=torch.int32)
        dec = (q[:1, None], cache.view(p, page, 1, -1), w[:1], length, table)
        check_verification(q, k, w, scale, dec[1], table, page)
        check(
            f"decode page={page}",
            lambda dec=dec: ops.fp8_paged_mqa_logits_torch(*dec, n, shuffled=True),
            lambda dec=dec: ops.rocm_fp8_paged_mqa_logits(*dec, None, n),
            n - 7,
        )


if __name__ == "__main__":
    main()
