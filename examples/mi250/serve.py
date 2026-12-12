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

MODEL = "DeepSeek-V4.1-Flash-1017"
ARCH = "DeepseekV41ForCausalLM"
TP = 8
PROFILE = [
    "--max-model-len",
    "4096",
    "--max-num-seqs",
    "1",
    "--max-num-batched-tokens",
    "1024",
    "--enable-expert-parallel",
    "--engram-config",
    '{"cpu_offload":true}',
    "--enforce-eager",
    "--kv-cache-memory-bytes",
    "1073741824",
    "--language-model-only",
    "--reasoning-parser",
    "deepseek_v41",
    "--tool-call-parser",
    "deepseek_v41",
    "--kernel-config.enable_jit_warmup=False",
]
PATCHES = {
    "_aiter_ops.py": "1b845957cd062b7c85aeeccc4e0e2a3e70d9fb82cb2fd012ddca821d2b9cbaf3",
    "model_executor/kernels/mhc/torch.py": "6926b51b9d8c57404dc4f5dc975f729272cfb7164403b536cc49892d6a39dc9d",
    "model_executor/layers/mhc.py": "a50023de45590fdda588871d4603100289489d7184ea64ea870254ee335255da",
    "model_executor/layers/sparse_attn_indexer.py": "cb65d14f8f1f9ed009d29b8e452bcf9238afceacb4440873db16449da98eafdf",
    "models/deepseek_v41/amd/ops/index_prefill_cdna2.py": "fab933174fe34de6348e6ea90d0ad62b78f8a7bd12d7ebbe21d5b9e3f455ba07",
    "models/deepseek_v41/amd/ops/mhc_gfx90a.py": "df0055f532b9fd5ef0e5f5cce068a765ed2345a041099b6bfe8f7597c4949d9b",
    "v1/attention/ops/rocm_aiter_mla_sparse.py": "da9a717d7fd49c0fc1d46dbee4774ad1533af5c65d1a051452c1fce36098f144",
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
    os.environ["MI250_DSV41_MHC"] = "1"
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
