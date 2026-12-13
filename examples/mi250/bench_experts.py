# SPDX-License-Identifier: Apache-2.0
"""Replay one local EP shard of real DSV4.1 experts with controlled routing."""

import argparse
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import (
    gpt_oss_triton_kernels_moe as moe,
)
from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (
    UnfusedOAITritonExperts,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    _swizzle_mxfp4,
    mx_scale_kwargs,
)
from vllm.models.deepseek_v41.amd.ops.mxfp4_gfx90a import try_routed_gemv


def load_shard(root, layer, rank):
    from triton_kernels.matmul import FlexCtx, PrecisionConfig

    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = f"layers.{layer}.ffn.experts."
    path = root / index[prefix + "0.w1.weight"]
    with safe_open(path, framework="pt", device="cpu") as f:

        def read(parts, suffix):
            def expert(i):
                return torch.cat(
                    [
                        f.get_tensor(f"{prefix}{i}.w{part}.{suffix}").view(torch.uint8)
                        for part in parts
                    ]
                )

            return torch.stack(
                [expert(i) for i in range(48 * rank, 48 * (rank + 1))]
            ).cuda()

        def pack(parts):
            w, flex, scale = _swizzle_mxfp4(read(parts, "weight"), read(parts, "scale"))
            return w, PrecisionConfig(
                **mx_scale_kwargs(scale), flex_ctx=FlexCtx(rhs_data=flex)
            )

        w1, p1 = pack([1, 3])
        w2, p2 = pack([2])
    quant = SimpleNamespace(
        gemm1_clamp_limit=10.0,
        w1_precision=p1,
        w2_precision=p2,
        w1_bias=None,
        w2_bias=None,
    )
    expert = object.__new__(UnfusedOAITritonExperts)
    expert.quant_config = quant
    expert._lora_context = None
    return expert, w1, w2


def compare(expert, w1, w2, x, ids, weights):
    ref, test = torch.empty_like(x), torch.empty_like(x)
    act = MoEActivation.SILU

    def baseline(out=ref):
        expert.apply(
            out,
            x,
            w1,
            w2,
            weights,
            ids,
            act,
            384,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
        )

    def candidate():
        if len(x) > 6:
            with patch.object(moe, "_USE_DSV41_GROUPED", True):
                baseline(test)
            return
        assert try_routed_gemv(
            test, x, w1, w2, weights, ids, expert.quant_config, expert.activation, act
        )

    baseline()
    if len(x) > 6:
        from vllm.models.deepseek_v41.amd.ops import mxfp4_gfx90a as kernel

        with patch.object(
            kernel, "combine_local_routes", wraps=kernel.combine_local_routes
        ) as combine:
            candidate()
            combine.assert_called_once()
        torch.testing.assert_close(ref, test, rtol=0, atol=0)
    else:
        candidate()
    delta = (ref.float() - test.float()).abs()
    rel = (delta.norm() / ref.float().norm().clamp(min=1e-12)).item()
    print(
        "m",
        len(x),
        "routes",
        int((ids >= 0).sum()),
        "max_abs",
        delta.max().item(),
        "relative_l2",
        rel,
        "equal",
        (ref == test).float().mean().item(),
        flush=True,
    )
    assert (
        torch.isfinite(test).all()
        and rel < 0.005
        and not test[(ids < 0).all(1)].count_nonzero()
    )
    # Compare graph replay as well as Python/eager dispatch. This is the
    # relevant measurement for FULL_DECODE_ONLY on ROCm.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    with torch.cuda.stream(stream):
        for fn in (baseline, candidate):
            fn()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn()
            graphs.append(graph)
    torch.cuda.current_stream().wait_stream(stream)
    if len(x) <= 6:
        time_pair((baseline, candidate), "eager", 20)
    time_pair([graph.replay for graph in graphs], "graph", 4 if len(x) > 6 else 20)
    torch.testing.assert_close(ref, test, rtol=0.02, atol=0.01)
    if len(x) > 6:
        for value in (-1, 0, 47):
            ids.fill_(value)
            for g in graphs:
                g.replay()
            torch.testing.assert_close(ref, test, rtol=0, atol=0)
            if value == -1:
                assert not test.count_nonzero()


def time_pair(pair, mode, repeats):
    samples = [[], []]
    for i in range(5):
        for idx in (i % 2, 1 - i % 2):
            fn = pair[idx]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            samples[idx].append(start.elapsed_time(end) * 1000 / repeats)
    fn_times = list(map(statistics.median, samples))
    print(
        mode,
        f"unfused_us {fn_times[0]:.1f} candidate_us {fn_times[1]:.1f} "
        f"ratio {fn_times[0] / fn_times[1]:.3f}",
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grouped", action="store_true")
    args = parser.parse_args()
    if moe._USE_DSV41_GEMV or moe._USE_DSV41_GROUPED:
        raise RuntimeError("Unset the MI250 expert flags for an independent baseline")
    torch.manual_seed(1017)
    expert, w1, w2 = load_shard(Path(os.environ["D"]), 6, 0)
    cases = [(1, 0), (1, 1), (1, 2), (1, 6), (6, 5), (6, 12)]
    if args.grouped:
        cases = [(m, None) for m in (64, 72, 256, 1024)]
    for m, count in cases:
        if count is None:
            # Six distinct global experts per token, with rank 0 owning [0, 48).
            ids = torch.rand(m, 384, device="cuda").topk(6).indices.int()
            ids.masked_fill_(ids >= 48, -1)
        else:
            ids = torch.full((m * 6,), -1, dtype=torch.int32, device="cuda")
            picks = torch.randperm(48, device="cuda", dtype=torch.int32)[:count]
            ids[torch.randperm(m * 6)[:count]] = picks
        x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand((m, 6), device="cuda").softmax(1) * 1.5
        compare(expert, w1, w2, x, ids.view(m, 6), weights)


if __name__ == "__main__":
    main()
