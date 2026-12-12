# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark the delayed mHC pre operation on gfx90a with local tensors."""

import json
import statistics
import struct
import sys
from pathlib import Path

import torch

from vllm.model_executor.kernels.mhc import torch as ref
from vllm.platforms.rocm import on_gfx90a


def read_params(path, prefix):
    # Only read complete FP32 tensor slices, never mmap a partial shard.
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if size > 100_000_000:
            raise ValueError("invalid header")
        header = json.loads(stream.read(size))
        for suffix, shape in (("fn", [24, 20480]), ("scale", [3]), ("base", [24])):
            meta = header[prefix + suffix]
            start, end = meta["data_offsets"]
            if meta["shape"] != shape or meta["dtype"] != "F32":
                raise ValueError(meta)
            if start < 0 or end - start != 4 * torch.Size(shape).numel():
                raise ValueError(meta)
            stream.seek(size + 8 + start)
            data = bytearray(stream.read(end - start))
            if len(data) != end - start:
                raise EOFError(path)
            yield torch.frombuffer(data, dtype=torch.float32).view(shape).cuda()


def time_us(func):
    times = []
    for _ in range(5):
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        begin.record()
        for _ in range(20):
            func()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end) * 1000 / 20)
    return statistics.median(times)


@torch.inference_mode()
def main(root):
    assert on_gfx90a()
    torch.manual_seed(2026)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for layer in (0, 1):
        prefix = f"layers.{layer}.hc_ffn_"
        path = root / index[prefix + "fn"]
        if not path.exists():
            path = path.with_suffix(".safetensors.part")
        params = list(read_params(path, prefix))
        for n in (1, 8, 1024):
            residual = torch.randn(n, 4, 5120, device="cuda", dtype=torch.bfloat16)
            carry = torch.rand(n, 4, device="cuda")
            args = (residual, *params, 1e-20, 1e-6, 1e-6, 2.0, 20, carry)
            op = ref.mhc_pre_delayed_torch
            ref._USE_DSV41_GATES = False
            baseline = op(*args)
            ref._USE_DSV41_GATES = True
            optimized = op(*args)
            error = max((a - b).abs().max().item() for a, b in zip(baseline, optimized))
            for a, b in zip(baseline, optimized):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
            if "--tilelang" in sys.argv:
                from vllm.model_executor.kernels.mhc.tilelang import (
                    mhc_pre_delayed_tilelang,
                )

                tile = mhc_pre_delayed_tilelang(*args)
                delta = [(a - b).abs().max().item() for a, b in zip(baseline, tile)]
                us = time_us(lambda: mhc_pre_delayed_tilelang(*args))
                print(layer, n, "tilelang_us", us, "tilelang_abs", delta, flush=True)
            timings = []
            for flag in (False, True):
                ref._USE_DSV41_GATES = flag
                timings.append(time_us(lambda: op(*args)))
            print(
                layer,
                n,
                "max_abs",
                error,
                "torch_us, fused_us",
                timings,
                "speedup",
                timings[0] / timings[1],
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
