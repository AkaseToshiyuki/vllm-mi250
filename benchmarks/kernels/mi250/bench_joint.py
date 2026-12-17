# SPDX-License-Identifier: Apache-2.0
"""Verify and time concurrent gate/up HIP wave groups on a single gfx90a.

The two-stream baseline is first, the serial reference second and fused
variants 0, 3, 5 and 8 follow. Times are medians in microseconds. The
128-column fixture pairs a real draft router with representative main
shared projections to check shape and scheduling in isolation.
"""

import argparse
import ctypes as C
import importlib.util
import json
import statistics as st
from pathlib import Path

import torch
from safetensors import safe_open

P, I = C.c_void_p, C.c_uint


def checked(status):
    if status:
        raise RuntimeError(f"HIP dispatch failed ({status})")


def part(layer, s, r):
    name = (
        f"layers.{layer}."
        + ("ffn.shared_experts." if s in ("w1", "w2", "w3") else "attn.")
        + s
        + "."
    )

    def tensor(v):
        key = name + v
        with safe_open(D / idx[key], framework="pt", device="cpu") as f:
            x = f.get_tensor(key)
            if s in ("w1", "w3", "wq_b"):
                x = x.chunk(8, 0)[r]
            elif s in ("wo_b", "w2"):
                x = x.chunk(8, 1)[r]
            return x.contiguous().cuda()

    v = tensor("weight")
    sc = tensor("scale").view(torch.uint8)
    assert int(sc.max()) < 255 and v.dtype == torch.float8_e4m3fn
    assert v.shape == (sc.size(0) * 32, sc.size(1) * 32)
    t = (
        (
            v.float().view(sc.size(0), 32, sc.size(1), 32)
            * torch.exp2(sc.float() - 127.0)[:, None, :, None]
        )
        .reshape(v.shape)
        .bfloat16()
    )
    assert t.isfinite().all()
    return t


def matrix(n, k, layer_no, r):
    names = {
        (5120, 288): ["w2"],
        (576, 5120): ["w1", "w3"],
        (1792, 5120): ["wq_a", "wkv"],
        (4096, 1280): ["wq_b"],
        (5120, 1024): ["wo_b"],
    }
    t = torch.cat([part(layer_no, s, r) for s in names[n, k]], 0).contiguous()
    assert t.shape == (n, k)
    return t


def rotbench(funcs, times=7):
    gs = []
    for f in funcs:
        f()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            f()
        gs.append(graph)
    samples = [[] for _ in gs]
    for j in range(times):
        for i in range(len(gs)):
            v = (i + j) % len(gs)
            g = gs[v]
            g.replay()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(6):
                g.replay()
            b.record()
            b.synchronize()
            samples[v].append(round(a.elapsed_time(b) * 1000 / 6, 3))
    return [st.median(x) for x in samples]


def tens(name):
    with safe_open(D / idx[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name).bfloat16().cuda()


def bench(n, depth):
    layers = [2, 8, 14, 20, 26, 32]
    gates = []
    weights = []
    downs = []
    for j, z in enumerate(layers):
        name = f"layers.{z}."
        if n == 128:
            g = tens(f"mtp.{j % 2}.ffn.gate.weight")
        else:
            g = tens(name + "ffn.gate.weight")
        gates.append(g.reshape(n // 16, 16, 640, 8).transpose(1, 2).contiguous())
        weights.append(linear.pack(matrix(576, 5120, z, j)))
        downs.append(linear.pack(matrix(5120, 288, z, j)))
    for m in (8, 7, 4, 12, 16):
        cfg = linear._rules[576, 5120][m]
        post = linear._rules[5120, 288][m]
        stp = stream.cuda_stream
        x = torch.empty((6, m, 5120), device="cuda", dtype=torch.bfloat16)
        y = x.new_empty((6, m, 576))
        z = x.new_empty((6, m, n), dtype=torch.float32)
        s = x.new_empty((6, m, 288))
        out = torch.empty_like(x)
        calls = list(zip(x, weights, gates, y, z, downs, s, out))

        def shared(a, w, b, d, i, o, q, proj=True, cfg=cfg, post=post):
            if proj:
                linear._call(a, w, b.data_ptr(), q, cfg)
            torch.ops._C.silu_and_mul_with_clamp(i, b, 10.0, 1.0, 0.0)
            linear._call(i, d, o.data_ptr(), q, post)

        def go(way, calls=calls, m=m, stp=stp, shared=shared):
            for a, w, g, b, c, d, i, o in calls:
                if way == 0:
                    aux.wait_stream(stream)
                    with torch.cuda.stream(aux):
                        shared(a, w, b, d, i, o, aux)
                    checked(router(a.data_ptr(), g.data_ptr(), c.data_ptr(), m, n, stp))
                    stream.wait_stream(aux)
                elif way == 1:
                    checked(router(a.data_ptr(), g.data_ptr(), c.data_ptr(), m, n, stp))
                    shared(a, w, b, d, i, o, stream)
                else:
                    checked(
                        dual(
                            stp,
                            a.data_ptr(),
                            w.data_ptr(),
                            g.data_ptr(),
                            b.data_ptr(),
                            c.data_ptr(),
                            m,
                            n,
                            576,
                            way - 2,
                        )
                    )
                    shared(a, w, b, d, i, o, stream, False)

        tests = [lambda j=j: go(j) for j in (0, 1, 2, 5, 7, 10)]
        err = torch.zeros(len(tests) - 1, device="cuda", dtype=torch.int64)
        for j in range(depth):
            x.normal_().mul_(2 ** (j - 4))
            if j == 0:
                x[:, ::2].zero_()
            go(0)
            u = out.clone()
            t = z.clone()
            for j, fn in enumerate(tests[1:]):
                fn()
                err[j] += (out.view(torch.int16) != u.view(torch.int16)).sum() + (
                    z.view(torch.int32) != t.view(torch.int32)
                ).sum()
        if bool(err.any()):
            raise ArithmeticError(f"Bitwise mismatch: {err.tolist()}")
        durations = [round(t / 6, 3) for t in rotbench(tests, 11)]
        print(
            json.dumps(
                {
                    "n": n,
                    "m": m,
                    "count": 6 * m * (5120 + n) * depth,
                    "errors": err.tolist(),
                    "times": durations,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument(
        "--model", type=Path, default=Path.home() / "DeepSeek-V4.1-Flash-1214"
    )
    ap.add_argument("--library", type=Path, required=True)
    args = ap.parse_args()
    base = args.runtime.resolve()
    D = args.model.resolve()
    if D.name != "DeepSeek-V4.1-Flash-1214" or not __debug__:
        raise RuntimeError("Use the 1214 checkpoint and normal Python mode")
    idx = json.loads((D / "model.safetensors.index.json").read_text())["weight_map"]
    torch.set_num_threads(1)
    if not torch.version.hip or not torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx90a"):
        raise RuntimeError("Expected a gfx90a ROCm device")
    if torch.cuda.mem_get_info()[0] < 3 * 2**30:
        raise RuntimeError("Insufficient free device memory")
    torch.cuda.set_per_process_memory_fraction(0.027, 0)
    torch.manual_seed(8644)
    torch.ops.load_library(str(base / "vllm/_C_stable_libtorch.abi3.so"))
    module_path = base / "vllm/models/deepseek_v41/amd/ops/linear48.py"
    module_spec = importlib.util.spec_from_file_location("linear48", module_path)
    assert module_spec and module_spec.loader
    linear = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(linear)
    dual = C.CDLL(str(args.library.resolve())).dual
    dual.argtypes = [P] * 6 + [I] * 4
    dual.restype = C.c_int
    router = C.CDLL(str(base / "examples/mi250/mi250_gate.so")).mi250_gate_v2
    router.argtypes = [P, P, P, I, I, P]
    router.restype = C.c_int
    stream = torch.cuda.Stream()
    aux = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for n in [384, 128]:
            bench(n, 9)
            torch.cuda.empty_cache()
