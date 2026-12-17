# SPDX-License-Identifier: Apache-2.0
"""Compare mHC projection, normalization and gates at 80 weight addresses."""

import argparse
import ctypes as C
import gc
import importlib.util
import json
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open


@triton.jit
def _expand_square(x, wide, squared, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    v = tl.load(x + i).to(tl.float32)
    tl.store(wide + i, v)
    tl.store(squared + i, v * v)


def project(x, w, eps, fn):
    if fn is None:
        full = x.float()
        return (full @ w.T) * torch.rsqrt(full.square().mean(-1, keepdim=True) + eps)
    if not (
        x.is_contiguous()
        and x.shape[1] == 20480
        and x.dtype == torch.bfloat16
        and w.shape == (24, 20480)
        and w.dtype == torch.float32
    ):
        raise ValueError("Expected contiguous BF16 rows and 24 FP32 projection vectors")
    full = torch.empty_like(x, dtype=torch.float32)
    sq = torch.empty_like(full)
    _expand_square[(x.numel() // 1024,)](
        x, full, sq, 1024, num_warps=4, enable_fp_fusion=False
    )
    z = full @ w.T
    means = sq.mean(-1, keepdim=True)
    out = torch.empty_like(z)
    rc = fn(
        torch.cuda.current_stream().cuda_stream,
        z.data_ptr(),
        means.data_ptr(),
        out.data_ptr(),
        x.shape[0],
        eps,
    )
    if rc:
        raise RuntimeError(f"HIP normalization failed ({rc})")
    return out


def compare(a, b):
    if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
        raise ValueError("FP32 result mismatch")
    if not torch.isfinite(a).all().item():
        raise ValueError("Nonfinite reference")


def rotation(m, weights, eps, fn, gates):
    x = torch.empty((m, 20480), dtype=torch.bfloat16, device="cuda")

    def mix(z, scale, base):
        return gates(z, scale, base, 1.0e-6, 1.0e-6, 2.0)

    for j, (w, scale, base) in enumerate(weights):
        x.normal_().mul_(2.0 ** (j % 13 - 7))
        if j % 13 == 4:
            x[:, ::6] = 0.0
        a, b = [project(x, w, eps, f) for f in (None, fn)]
        compare(a, b)
        for y, z in zip(mix(a, scale, base), mix(b, scale, base), strict=True):
            compare(y, z)

    def cycle(f):
        for w, scale, base in weights:
            mix(project(x, w, eps, f), scale, base)

    graphs = []
    for f in (None, fn):
        cycle(f)
        cycle(f)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            cycle(f)
        graphs.append(graph)
    timings = [[], []]
    for r in range(9):
        for i in (r % 2, 1 - r % 2):
            g = graphs[i]
            for _ in range(3):
                g.replay()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            timings[i].append(start.elapsed_time(end))
    t = [statistics.median(seq) for seq in timings]
    return dict(
        rows=m,
        elements_per_stage=len(weights) * m * 24,
        projection_and_gates_exact=True,
        ms=t,
        decrease_pct=100 * (1 - t[1] / t[0]),
        pairs_won=sum(b < a for a, b in zip(*timings, strict=True)),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument(
        "--rows", type=int, nargs="+", default=[6, 8, 16, 32, 56, 64, 96, 512, 2048]
    )
    args = cli.parse_args()
    if not all(0 < m <= 2048 for m in args.rows):
        cli.error("Rows must be 1–2048")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.023, 0)
    if torch.cuda.mem_get_info()[0] < 2.45 * 1024**3:
        raise MemoryError("Insufficient free memory")
    if "gfx90a" not in torch.cuda.get_device_properties(0).gcnArchName:
        raise RuntimeError("Requires gfx90a")
    torch.manual_seed(994363)
    spec = importlib.util.spec_from_file_location(
        "baseline", args.runtime / "vllm/models/deepseek_v41/amd/ops/mhc_gfx90a.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = C.CDLL(str(args.library.resolve())).norm63
    fn.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_float]
    fn.restype = C.c_int
    cfg = json.loads((args.model / "config.json").read_text())["text_config"]
    if cfg["rms_norm_eps"] != 1e-20 or cfg["hc_sinkhorn_iters"] != 20:
        raise ValueError("Unexpected checkpoint")
    idx = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(k):
        with safe_open(args.model / idx[k], framework="pt", device="cpu") as f:
            return f.get_tensor(k).contiguous().cuda()

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        weights = [
            [
                load(f"layers.{layer}.hc_{component}_{name}")
                for name in ("fn", "scale", "base")
            ]
            for layer in range(40)
            for component in ("attn", "ffn")
        ]
        for m in args.rows:
            print(
                json.dumps(rotation(m, weights, cfg["rms_norm_eps"], fn, module.gates)),
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
