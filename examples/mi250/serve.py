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

MODEL = "Qwen3.8-Flash-Next-FP8"
ARCH = "Qwen4ExpForConditionalGeneration"
TP = 4
PROFILE = [
    "--limit-mm-per-prompt",
    '{"image":64,"video":2}',
    "--media-io-kwargs",
    '{"video":{"num_frames":128,"fps":2}}',
    "--enable-expert-parallel",
    "--moe-backend",
    "triton",
    "--max-model-len",
    "262144",
    "--override-generation-config",
    '{"max_new_tokens":209715}',
    "--gpu-memory-utilization",
    "0.93",
    "--max-num-batched-tokens",
    "2048",
    "--max-num-seqs",
    "32",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--attention-config.indexer_kv_dtype",
    "fp8",
    "--enable-prefix-caching",
    "--enable-chunked-prefill",
    "--reasoning-parser",
    "qwen3",
    "--tool-call-parser",
    "qwen3_coder",
    "--speculative-config",
    '{"method": "mtp", "num_speculative_tokens": 2}',
    "--compilation-config",
    '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", '
    '"decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16]}',
]
PATCHES = {
    "distributed/device_communicators/custom_all_reduce.py": "f1d3950da31cb9ceb560fff8980002d7d4799a40c492434523a774488ee8afbc",
    "model_executor/layers/fused_moe/fused_moe.py": "33c7487d3e650e0efc989534097c80fb7f6c2323f5215b4dbcfd54030fbc1363",
    "models/qwen4_exp/amd/hyperconnection.py": "e34729ce2b09a43a8b3a738a667266c50d8cac1b03ff20c19bd85a742f9b3909",
    "models/qwen4_exp/amd/ops/hc_gfx90a.py": "9bdc093b191932931a6d748492a3596d9dcdd7a2fdde910504902004cd3894a2",
    "models/qwen4_exp/amd/ops/qsa.py": "46587ad5b179082985ff6538cacf4a2065ec3e173510f533eb85b347882e01e7",
    "models/qwen4_exp/amd/qsa.py": "c2a32ee478d2adf8fdcf3849638b524c42646180c18f20ec9d75c4f249921f17",
    "models/qwen4_exp/amd/qsa_indexer.py": "9f9c61d2881340881be764307c632020acc1a2ebea090cad51e0d406b4f719db",
    "models/qwen4_exp/common/qsa.py": "a663acc38561131859dd9870a537a9750a65434734fbc2d867798bbca6d632e6",
    "platforms/rocm.py": "9d5cad1f97d094ae996cf9106f9410ed80cf024e32f94945af23060ce1447519",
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
    os.environ["QWEN4_EXP_QSA_TRITON"] = "1"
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
