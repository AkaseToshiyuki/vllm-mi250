# SPDX-License-Identifier: Apache-2.0
"""Replay one local EP shard of real DSV4.1 experts with controlled routing."""

import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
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

    def baseline():
        expert.apply(
            ref,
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
        assert try_routed_gemv(
            test, x, w1, w2, weights, ids, expert.quant_config, expert.activation, act
        )

    baseline()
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
    for pair, mode in [
        ((baseline, candidate), "eager"),
        ([graph.replay for graph in graphs], "graph"),
    ]:
        time_pair(pair, mode)
    torch.testing.assert_close(ref, test, rtol=0.02, atol=0.01)


def time_pair(pair, mode):
    fn_times = []
    for fn in pair:
        times = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 50)
        fn_times.append(statistics.median(times))
    print(
        mode,
        f"unfused_us {fn_times[0]:.1f} direct_us {fn_times[1]:.1f} "
        f"ratio {fn_times[0] / fn_times[1]:.3f}",
        flush=True,
    )


@torch.inference_mode()
def main():
    if os.getenv("MI250_DSV41_W4A16") == "1":
        raise RuntimeError("Unset MI250_DSV41_W4A16 to keep the baseline independent")
    torch.manual_seed(1017)
    expert, w1, w2 = load_shard(Path(os.environ["D"]), 6, 0)
    for m, count in [(1, 0), (1, 1), (1, 2), (1, 6), (6, 5), (6, 12)]:
        ids = torch.full((m * 6,), -1, dtype=torch.int32, device="cuda")
        ids[torch.randperm(m * 6)[:count]] = torch.randperm(
            48, device="cuda", dtype=torch.int32
        )[:count]
        x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand((m, 6), device="cuda").softmax(1) * 1.5
        compare(expert, w1, w2, x, ids.view(m, 6), weights)


if __name__ == "__main__":
    main()
