# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=8 bench_parallel.py MODEL_DIR.

Measure placement skew on synthetic activations and the overlap ceiling of
independent RCCL and shared-expert work. Does not change expert placement.
"""

import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open


def placement(root):
    prefix = "layers.6.ffn.gate."
    files = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with safe_open(root / files[prefix + "weight"], framework="pt", device="cpu") as f:
        weight = f.get_tensor(prefix + "weight").float().cuda()
        bias = f.get_tensor(prefix + "bias").float().cuda()
    assert weight.shape == (384, 5120) and bias.shape == (384,)
    hidden = torch.randn(4096, 5120, device="cuda")
    scores = torch.nn.functional.softplus(hidden @ weight.T).sqrt() + bias
    ids = scores.topk(6).indices
    train, test = [
        part.flatten().bincount(minlength=384).tolist() for part in ids.chunk(2)
    ]
    loads = [0] * 8
    sizes = [0] * 8
    order = sorted(range(384), key=lambda i: -train[i])
    greedy = [0] * 384
    for i in order:
        rank = min((r for r in range(8) if sizes[r] < 48), key=lambda r: loads[r])
        greedy[i] = rank
        sizes[rank] += 1
        loads[rank] += train[i]
    for name, mapping in [
        ("linear", [i // 48 for i in range(384)]),
        ("round_robin", [i % 8 for i in range(384)]),
        ("greedy", greedy),
    ]:
        loads = [0] * 8
        for i, rank in enumerate(mapping):
            loads[rank] += test[i]
        assert sum(loads) == 2048 * 6
        print(name, loads, "max/mean", max(loads) / statistics.mean(loads), flush=True)


def overlap(m):
    rank = dist.get_rank()
    main = torch.cuda.current_stream()
    other = torch.cuda.Stream()
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(5120, 576, device="cuda", dtype=x.dtype)
    y = torch.empty(m, 576, device="cuda", dtype=x.dtype)
    buf = torch.empty_like(x)
    ref = x @ w

    def step(parallel):
        buf.fill_(rank + 1)
        stream = other if parallel else main
        if parallel:
            other.wait_stream(main)
        with torch.cuda.stream(stream):
            dist.all_reduce(buf)
        torch.mm(x, w, out=y)
        if parallel:
            main.wait_stream(other)

    medians = []
    for parallel in (False, True):
        for _ in range(3):
            step(parallel)
        torch.cuda.synchronize()
        assert torch.equal(ref, y) and (buf == 36).all()
        timings = []
        for _ in range(5):
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(12):
                step(parallel)
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end) * 1000 / 12)
        worst = torch.tensor(timings, device="cuda")
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        medians.append(worst.median().item())
    if rank == 0:
        print(
            "rows",
            m,
            "serial/overlap us",
            medians,
            "ratio",
            medians[0] / medians[1],
            flush=True,
        )


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(1017)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        assert dist.get_world_size() == 8
        if dist.get_rank() == 0:
            placement(Path(sys.argv[1]))
        dist.barrier()
        for count in (1, 6, 1024):
            overlap(count)
    finally:
        dist.destroy_process_group()
