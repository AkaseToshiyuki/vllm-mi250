# SPDX-License-Identifier: Apache-2.0
"""Compare CDNA2 index scoring with vLLM PyTorch references on one GCD."""

import statistics
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.config import CUDAGraphMode
from vllm.platforms.rocm import on_gfx90a
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)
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


def check_workspace(q, w):
    width, rows = 563200, 72
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=12),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    ctx = SimpleNamespace(attn_metadata=None, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    out = torch.empty((len(q), 512), device="cuda", dtype=torch.int32)
    manager = ops.current_workspace_manager()
    with (
        patch.object(ops, "get_forward_context", return_value=ctx),
        patch.object(ops, "get_current_vllm_config", return_value=config),
        patch.object(ops.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1),
        patch.object(manager, "get_simultaneous") as request,
    ):
        for heads in (16, 32):
            ops.rocm_aiter_sparse_attn_indexer(
                q,
                "index",
                torch.empty(0),
                q[:, :heads],
                None,
                w[:, :heads],
                128,
                "ue8m0",
                512,
                128,
                width,
                width,
                out,
                skip_k_cache_insert=True,
            )
            shape = (rows, width) if heads == 32 else (heads, rows, width)
            request.assert_called_with((shape, torch.float32))
    manager.get_simultaneous(((rows, width), torch.float32))
    manager.lock()
    print("workspace PASS native=72x563200 fallback=16x72x563200 locked", flush=True)


def check_candidates(page, width, lengths, next_n=1):
    """Check both paths through the actual indexer, including native top-512."""
    rows = len(lengths)
    batch = rows // next_n
    pages = width // page
    cache = torch.empty(pages, page * 132, device="cuda", dtype=torch.uint8)
    cache[:, : page * 128] = (
        torch.randn(pages, page * 128, device="cuda")
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    cache[:, page * 128 :] = torch.rand(pages, page, device="cuda").view(torch.uint8)
    cache = cache.view(pages, page, 132)
    q = torch.randn(rows, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn(rows, 32, device="cuda") / 32
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    table = torch.randperm(pages, dtype=torch.int32, device="cuda").repeat(batch, 1)
    candidates = torch.full((rows, 2048), -1, dtype=torch.int32, device="cuda")
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        select_candidate_blocks,
    )

    # The real layer-20 selector runs once outside the measured consumer.
    select_candidate_blocks(
        torch.randn(rows, width, device="cuda"), None, lens, 2048, 8, candidates
    )
    for i, length in enumerate(lengths):
        valid = candidates[i][candidates[i] >= 0]
        assert len(valid.unique()) == len(valid) == min((length + 7) // 8, 2048)
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=table,
        seq_lens=lens.view(batch, next_n),
        decode_lens=torch.full_like(lens[:batch], next_n),
        requires_padding=False,
        schedule_metadata=torch.empty_like(lens),
    )
    metadata = DeepseekV32IndexerMetadata(
        lens[next_n - 1 :: next_n], width, lens.long(), batch, rows, 0, 0, decode=decode
    )
    context = SimpleNamespace(
        attn_metadata={"index": metadata}, cudagraph_runtime_mode=CUDAGraphMode.FULL
    )
    results = []
    scores = []
    graphs = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        patch.object(ops, "get_forward_context", return_value=context),
    ):

        def run(out):
            ops.rocm_aiter_sparse_attn_indexer(
                q,
                "index",
                cache,
                q,
                None,
                w,
                128,
                "ue8m0",
                512,
                128,
                width,
                width,
                out,
                skip_k_cache_insert=True,
                candidate_blocks=candidates,
                candidate_block_size=8,
            )

        for direct in (False, True):
            out = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
            results.append(out)
            with patch.object(ops, "_CDNA2_CANDIDATES", direct):
                with patch.object(
                    ops,
                    "rocm_fp8_paged_mqa_logits_triton",
                    wraps=ops.rocm_fp8_paged_mqa_logits_triton,
                ) as score:
                    run(out)
                    assert ("candidates" in score.call_args.kwargs) == direct
                (buf,) = ops.current_workspace_manager().get_simultaneous(
                    ((rows, width), torch.float32)
                )
                scores.append(buf.clone())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run(out)
                graphs.append(graph)
        for i, length in enumerate(lengths):
            assert torch.equal(scores[0][i, :length], scores[1][i, :length])

        def same_indices():
            # The native top-k writes in parallel, without a sorted order.
            return torch.equal(*(r.sort(dim=-1).values for r in results))

        assert same_indices()
        samples = [[], []]
        for rep in range(5):
            for i in (rep % 2, 1 - rep % 2):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(4):
                    graphs[i].replay()
                end.record()
                end.synchronize()
                samples[i].append(start.elapsed_time(end) * 250)
            assert same_indices()
        # Reuse the same graph with new device-side lengths and candidate IDs.
        for length in (0, 7, 511, 513, 16383, 16384, 16385, width - 3):
            lens.fill_(length)
            candidates.fill_(-1)
            k = min((length + 7) // 8, 2048)
            candidates[:, :k] = torch.arange(k, device="cuda").flip(0)
            for graph in graphs:
                graph.replay()
            assert same_indices(), length
        # Missing blocks, internal holes and a final single candidate.
        lens.fill_(4096)
        candidates.fill_(-1)
        candidates[:, :100] = torch.arange(100, device="cuda")
        candidates[:, -1] = 511
        for graph in graphs:
            graph.replay()
        assert same_indices()
    stream.synchronize()
    old, new = map(statistics.median, samples)
    print(
        "scores exact and top512 set equal",
        page,
        f"batch={batch} next_n={next_n}",
        lengths if rows <= 6 else f"{rows}x{lengths[0]}..{lengths[-1]}",
        "us",
        round(old, 1),
        round(new, 1),
        "speedup",
        round(old / new, 3),
        flush=True,
    )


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
    check_workspace(q, w)
    for page in (32, 64, 128):
        for lengths in (
            [4096],
            [131072],
            [563200],
            [563200, 32761, 512, 0, 127, 131071],
        ):
            check_candidates(page, 563200, lengths)
    check_candidates(128, 563200, [563200 - i for i in range(72)])
    check_candidates(128, 563200, list(range(563195, 563201)) * 12, next_n=6)


if __name__ == "__main__":
    main()
