#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the local checkpoint and installed MI250 build, then serve in foreground."""

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import struct
import sys
from pathlib import Path

MODEL = "GLM-5.3-Flash"
ARCH = "Glm5NextForConditionalGeneration"
TP = 8
PROFILE = [
    "--enable-expert-parallel",
    "--moe-backend",
    "triton",
    "--attention-backend",
    "ROCM_AITER_MLA_SPARSE",
    "--max-model-len",
    "337920",
    "--gpu-memory-utilization",
    "0.98",
    "--max-num-batched-tokens",
    "2048",
    "--max-num-seqs",
    "8",
    "--enable-chunked-prefill",
    "--kernel-config.enable_jit_warmup=False",
    "--reasoning-parser",
    "glm47",
    "--tool-call-parser",
    "glm47",
    "--limit-mm-per-prompt",
    '{"image":16,"video":1}',
    "--media-io-kwargs",
    '{"video":{"num_frames":64}}',
    "--enable-prompt-tokens-details",
    "--enable-per-request-metrics",
    "--enable-force-include-usage",
    "--per-request-spec-decode-metrics",
    "detailed",
    "--kv-cache-metrics",
    "--cudagraph-metrics",
    "--enable-mfu-metrics",
    "--enable-server-load-tracking",
    "--speculative-config",
    '{"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": '
    "true}",
    "--compilation-config",
    '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", '
    '"decode_cudagraph_capture_request_sizes": [1, 2, 4, 8]}',
]
PATCHES = {
    "distributed/device_communicators/custom_all_reduce.py": "b345e9c314e67bb4d94bfd5434274559a92c6f2fa0b69a78ee31e2a5d09e3cb0",
    "model_executor/kernels/linear/scaled_mm/triton.py": "e72439b288b0cb05fdc14001a67e753008f28e185083ccaeb259827e126546f6",
    "model_executor/kernels/mhc/torch.py": "c582ee98a2ad7e7a865c046013304f6ace4c0c72d7971a7f26a01ce2de328677",
    "model_executor/layers/fused_moe/fused_moe.py": "af7734f59380cbc8f1819c92132e3f8fd142c22ee0c80dfdf369837c213d8cd2",
    "model_executor/layers/fused_moe/router/gate_linear.py": "0162c1444c910ee44f74b2abc411e17f85181419fcfd6e9dfad6ca56ad69805c",
    "model_executor/layers/fused_moe/router/grouped_topk_router.py": "391c15d880e723b991b63d8b4514234694fffd0a42cd3f456bf7f472a7a78f9f",
    "model_executor/layers/mhc.py": "ce8ff008b9ac5c76c603831b9cbde2657445d3af873003991f7de362cdf93a32",
    "models/glm5next/amd/ops/glm_fused_sparse_merge.py": "f9b3aefd4eefd0ffe0904b5eb4285d0ca226c8a7838a775c4e953d945fe99579",
    "models/glm5next/amd/ops/glm_index_prefill_cdna2.py": "dd38d26fff28d7ed4a1c87d708c52ce74179e7f6464611e5fb331f5ae5ee20b1",
    "models/glm5next/amd/ops/glm_mhc_bulk.py": "0da3f3d23ab9c5a3274c65599f99d2d086d20c2bf50d1a0ddf4b11506b1dafd5",
    "models/glm5next/amd/ops/glm_mhc_fused.py": "92fd8de0acf73bd17eac25fd347b402ef85ebbd24dd958424c9788dab70554ff",
    "models/glm5next/amd/ops/glm_route_cdna2.py": "0cc7c911695eadccba755d789c33dbf349f74a6d764682cbb9d864b7f373b327",
    "models/glm5next/amd/ops/glm_router_proj.py": "b3fae4660d2ec0410ec0de01e316f4eb8f76004151dc8d0974cadb600ed823ef",
    "models/glm5next/amd/ops/glm_sinkhorn_cdna2.py": "a8f555884f1cd1069f8a435e78ec34af2a04bf4b8285f1eef9326edd365713df",
    "models/glm5next/amd/ops/glm_sparse_cdna2.py": "ccf222716451c6114d8bb39b1dde0c19be4b28493cb9f8c440e08a8817fe0ef6",
    "models/glm5next/amd/sparse_indexer.py": "04e45292b232d6c331867bc803db7630589857e2c89e814ce915a820443d5bd3",
    "platforms/rocm.py": "1ab170f550e6d214985143c7a8f2f396351bf82204311a928ca1f92a266f4724",
    "v1/attention/backends/mla/rocm_aiter_mla_sparse.py": "b52ae1ca72c4662a8d33f5f3f029833c0639ebb48a41350ce88ccef194b4a3ac",
    "v1/attention/ops/rocm_aiter_mla_sparse.py": "342b78d4d94df51f950a3a1b384d150a85684332034108adb9f3c84f8f7e52f3",
}


def check_files(root):
    config = json.loads((root / "config.json").read_text())
    if ARCH not in config.get("architectures", []):
        sys.exit(f"Expected {ARCH} in {root}/config.json")
    mapping = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    names = set(mapping.values())
    missing = [f for f in names if not (root / f).is_file()]
    if missing or not names:
        sys.exit(f"Incomplete checkpoint: {len(missing)}/{len(names)} shards missing")
    for name in names:
        path = root / name
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 100_000_000:
                sys.exit(f"Oversize header in {name}")
            header = json.loads(f.read(n))
        end = max(
            t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"
        )
        if end + 8 + n != path.stat().st_size:
            sys.exit(f"Shard size mismatch: {name}")
    print(f"{len(names)} shards present, header sizes verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / MODEL)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check", action="store_true", help="Validate without serving")
    a = parser.parse_args()
    root = a.model.expanduser().resolve()
    check_files(root)
    if not 1 <= a.port <= 65535:
        parser.error("invalid port")
    if not a.check and not os.getenv("VLLM_API_KEY", "").strip():
        parser.error("export VLLM_API_KEY first")
    spec = importlib.util.find_spec("vllm")
    if not spec or not spec.origin:
        sys.exit("Install this branch in the active ROCm environment first")
    package = Path(spec.origin).parent
    for path, expected in PATCHES.items():
        file = package / path
        if (
            not file.is_file()
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected
        ):
            sys.exit(f"Incorrect vLLM patch: {file}. Install the matching branch.")
    os.environ.update(
        VLLM_ROCM_USE_AITER="0",
        VLLM_USE_RUST_FRONTEND="0",
        VLLM_HOST_IP="127.0.0.1",
        HF_HUB_OFFLINE="1",
        TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
    )
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import torch

    count = torch.cuda.device_count()
    if count != TP or not torch.version.hip:
        sys.exit(
            f"Need exactly {TP} visible ROCm GCDs, found {count}. Set ROCR_VISIBLE_DEVICES."
        )
    for rank in range(TP):
        if not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx90a"):
            sys.exit(f"GCD {rank} is not gfx90a")
    args = [
        "serve",
        str(root),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--served-model-name",
        MODEL,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(TP),
        "--distributed-executor-backend",
        "mp",
        "--enable-auto-tool-choice",
        *PROFILE,
    ]
    if a.check:
        from vllm.entrypoints.cli.serve import ServeSubcommand
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        cli = FlexibleArgumentParser()
        cmd = ServeSubcommand()
        cmd.subparser_init(cli.add_subparsers())
        parsed = cli.parse_args(args)
        parsed.model = str(root)
        cmd.validate(parsed)
        print(
            f"PASS: {MODEL}, TP{TP}, {len(PATCHES)} patch files, CLI syntax. No model loaded."
        )
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", a.port))
    os.execv(sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *args])


if __name__ == "__main__":
    main()
