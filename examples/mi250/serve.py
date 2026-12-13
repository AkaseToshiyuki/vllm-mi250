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
PATCHES = {
    "_aiter_ops.py": "1b845957cd062b7c85aeeccc4e0e2a3e70d9fb82cb2fd012ddca821d2b9cbaf3",
    "model_executor/kernels/mhc/torch.py": (
        "d4af7350773a46bd7e88eea7ee8d90f1b819c7e37dbd6656df98efc7f93ac4a8"
    ),
    "model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py": (
        "86b965d969e5fcbb8dbe34c67f3785827ab1c265c5e12fc792c56cf866e12810"
    ),
    "model_executor/layers/mhc.py": (
        "a50023de45590fdda588871d4603100289489d7184ea64ea870254ee335255da"
    ),
    "model_executor/layers/sparse_attn_indexer.py": (
        "cb65d14f8f1f9ed009d29b8e452bcf9238afceacb4440873db16449da98eafdf"
    ),
    "models/deepseek_v41/amd/ops/index_prefill_cdna2.py": (
        "fab933174fe34de6348e6ea90d0ad62b78f8a7bd12d7ebbe21d5b9e3f455ba07"
    ),
    "models/deepseek_v41/amd/ops/mhc_gfx90a.py": (
        "ed0e51e385bf53d54ac6707af8a4995b30572f31ca34e5ddca3a9acf5bb32acb"
    ),
    "models/deepseek_v41/amd/ops/mxfp4_gfx90a.py": (
        "495b660fddadec3ff29b1cb402cb301103a8535eabca41babdee2098f9c12fbf"
    ),
    "models/deepseek_v41/amd/ops/swa_decode_meta.py": (
        "52199f1ab5010fded4f18889aa146aa7d78d4511c2ad2a330cc22597f181b8f0"
    ),
    "models/deepseek_v41/amd/rocm.py": (
        "4d1aede3c891248490a374b64d881c864dd14d1bd599fca37111d65feb43f969"
    ),
    "v1/attention/ops/rocm_aiter_mla_sparse.py": (
        "41a30a756861fe47100757ca2e107843ac34b547aca41a998ffee2f5f383151f"
    ),
}


def profile(long_context, dspark):
    args = [
        "--max-model-len",
        "563200" if long_context else "4096",
        "--max-num-batched-tokens",
        "1024",
        "--enable-expert-parallel",
        "--engram-config",
        '{"cpu_offload":true}',
        "--language-model-only",
        "--reasoning-parser",
        "deepseek_v41",
        "--tool-call-parser",
        "deepseek_v41",
        "--kernel-config.enable_jit_warmup=False",
    ]
    if long_context:
        args.extend(["--max-num-seqs", "12", "--gpu-memory-utilization", "0.93"])
    else:
        args.extend(
            [
                "--max-num-seqs",
                "2" if dspark else "1",
                "--kv-cache-memory-bytes",
                "1073741824",
            ]
        )
    if dspark:
        sizes = [1, 2, 3, 4, 6, 8, 10, 12] if long_context else [1, 2]
        compilation = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": sizes,
        }
        speculative = {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "enable_adaptive_verification": True,
        }
        args.extend(
            [
                "--compilation-config",
                json.dumps(compilation),
                "--speculative-config",
                json.dumps(speculative),
            ]
        )
    else:
        args.append("--enforce-eager")
    return args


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
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="Plan for 563200 tokens per sequence, 12 slots and a 93%% GPU budget",
    )
    parser.add_argument(
        "--dspark",
        action="store_true",
        help="Enable adaptive DSpark verification and decode graphs",
    )
    parser.add_argument(
        "--experimental-w4a16",
        action="store_true",
        help="Try the gfx90a routed GEMV on small decode batches",
    )
    parser.add_argument(
        "--candidate-index",
        action="store_true",
        help="Score selected 8-token blocks on long-context FP8 decode consumers",
    )
    parser.add_argument(
        "--grouped-experts",
        action="store_true",
        help="Group local EP8 routes in batches of 64 to 1024 rows",
    )
    parser.add_argument(
        "--draft-update",
        action="store_true",
        help="Refresh sliding-window metadata in DSpark decode graphs",
    )
    a = parser.parse_args()
    if a.draft_update and not a.dspark:
        parser.error("--draft-update requires --dspark")
    if a.candidate_index and not a.long_context:
        parser.error("--candidate-index requires --long-context")
    root = a.model.expanduser().resolve()
    if not a.check:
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
    os.environ["MI250_DSV41_W4A16"] = "1" if a.experimental_w4a16 else "0"
    os.environ["MI250_DSV41_CANDIDATES"] = "1" if a.candidate_index else "0"
    os.environ["MI250_DSV41_GROUPED"] = "1" if a.grouped_experts else "0"
    os.environ["MI250_DSV41_DRAFT_UPDATE"] = "1" if a.draft_update else "0"
    if a.dspark:
        os.environ["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"] = "1024"
    import torch

    count = torch.cuda.device_count()
    if count != TP or not torch.version.hip:
        sys.exit(
            f"Need exactly {TP} visible ROCm GCDs, found {count}. "
            "Set ROCR_VISIBLE_DEVICES."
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
        *profile(a.long_context, a.dspark),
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
            f"Validated TP{TP}, {len(PATCHES)} patch files and CLI syntax", flush=True
        )
        check_files(root)
        print(f"PASS: {MODEL} preflight")
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", a.port))
    os.execv(sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *args])


if __name__ == "__main__":
    main()
