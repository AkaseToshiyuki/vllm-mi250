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

MODEL = "DeepSeek-V4.1-Flash-1214"
ARCH = "DeepseekV41ForCausalLM"
TP = 8
os.environ.setdefault("RAYON_NUM_THREADS", "12")
PATCHES = {
    "models/deepseek_v41/amd/ops/gather70.py": "99078b246c9fd64b70e3e589eff6f250bb7d4af1ff754422416676d4e14aee11",
    "models/deepseek_v41/amd/ops/sparse78.py": "e268c5a2ffbf3d2fd0623230feea82f51659d5a77df28262f501a95a72ed05cc",
    "models/deepseek_v41/common/ops/cache_utils.py": "2ed10ec8a8fa0141ee5e40cae0058a2aafcbaaf84e32481b5225e18552861a85",
    "models/deepseek_v41/amd/ops/mhc64.py": "7ec069355b8ba77efa98f8586bef004ed225b8f1a819ceea2dea0f20cbcbcffb",
    "models/deepseek_v41/amd/ops/norm64.hip": "402448d8b37ec3b5cf7a8f5e68d4611134d60d9e8960323a0392ab438683a004",
    "models/deepseek_v41/amd/ops/libnorm64.so": "d84c1da595ef3fccc8656912e70cee9d6e26f0cec1716f2acf8526585231975c",
    "tokenizers/encode65.py": "019c177c4f9daf60a53f37d3ec4b2bbc8f0d9ea0a492a1f635fda75e771a8d06",
    "tokenizers/mi250_ds1214_encoding.py": "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
    "tokenizers/mi250_ds1214_bridge.py": "2e59a8138033ad7cb7cb38544682f63bd62c143d8db01967d7e84d157cd693fd",
    "tokenizers/deepseek_v41.py": "f7e43e4f63dcd733edfb667b389b04ffa61404378908b4bdd6f595ec32c706f6",
    "models/deepseek_v41/amd/ops/liblarge56.so": "1b55b3b92f97c4569bba808dc0d7f9d42cd1a662cce73f5e3705f6c22be6eca2",
    "models/deepseek_v41/amd/ops/large56.hip": "010ddd87b791189bc24838592321e755c76578506b0b0c3beb3049ee07ac8c87",
    "models/deepseek_v41/amd/ops/liblinear48.so": "d49d2161854e87114ef0f8c157ba64970654aa51b4c695385735f09e2c359c1d",
    "models/deepseek_v41/amd/ops/linear48.hip": "9c81b9304306a5e291455865c1db7db349ebabe7ce47d30e7973cf9605b9a147",
    "models/deepseek_v41/amd/ops/linear48.py": "70f40edda3c08f440fd4e8a5f7ee5348eef8c00dab9ab99a0b528c2258dc0efd",
    "model_executor/kernels/linear/mxfp8/emulation.py": "4bcbd12e568b7dbaf1b24c7f4393899c2fa8494232ab023ab5a5570b99a217cd",
    "renderers/deepseek_v4.py": "7f3a6b52bc5e8fca9f5c63fc186b90ce5d40128a7e68b790ddd73fa83f6252e6",
    "renderers/mi250_v41_media.py": "a7f15470340e28d21e71fac961b0547240c9b9d9b6cee72ced3dffa5c4534d7f",
    "distributed/device_communicators/cuda_communicator.py": "901a8e01fd8cedfb841a42f64f0f2dd410d29ed5cb6fd56b927826359202b4a5",
    "models/deepseek_v41/amd/ops/xring.py": "d10e7558c130057a83444f0c07ee67fb68e66c24507966d1749ee84eb2995055",
    "models/deepseek_v41/amd/ops/xring.hip": "4931d5c861e75be2563a60f6175cda374e46210288d7f3cac0376923525b70d7",
    "models/deepseek_v41/amd/ops/libxring.so": "414f7a025aacc97688bd393e0af4d9864b7602c0a126faba05e7f69d681959d1",
    "models/deepseek_v41/amd/ops/expert26.py": "fc210cd556867b91104ddf59f7c5a9506f710f9e88e32d43c170e5572cb1e439",
    "models/deepseek_v41/amd/ops/libexpert26.so": "d6ba72fd029bf2b1f1064d2f23f2ab596ec2ed22098f87be9ea47412b6f728c1",
    "models/deepseek_v41/amd/ops/expert26.hip": "c9e262a4f1d4630e2e6bc831eda7caa99402451931dc4c98f390762edd410989",
    "model_executor/layers/utils.py": (
        "2f773c9ecc479faf7db30f3afaab0f86b44655a51c62c54f1606c1ea5489dcb9"
    ),
    "models/deepseek_v41/amd/model.py": (
        "a25d3888fe09afa2abcff506b7f814ca0bed1dbad85807e7a8890af0a807ca93"
    ),
    "model_executor/layers/fused_moe/router/gate_linear.py": (
        "7a189370e90eb04f92ccbab32a7a704e54f36106c92d33f3b835c92961ff4b12"
    ),
    "model_executor/layers/fused_moe/router/mi250_gate.hip": (
        "28e74d2695a4e9d579571b5aae93c2878d3d9f408e39894a626cffbda3d2eafc"
    ),
    "_aiter_ops.py": "1b845957cd062b7c85aeeccc4e0e2a3e70d9fb82cb2fd012ddca821d2b9cbaf3",
    "model_executor/kernels/mhc/torch.py": (
        "9eb41705063f52d5b278b30900913bb5eb8f57978781b7fce2109c56ce44d648"
    ),
    "model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py": (
        "63d65a69aa1151068437cf3ab589f4e6dbda443dc9545b8e04b5b997fef4c052"
    ),
    "model_executor/layers/mhc.py": (
        "a50023de45590fdda588871d4603100289489d7184ea64ea870254ee335255da"
    ),
    "model_executor/layers/sparse_attn_indexer.py": (
        "cb65d14f8f1f9ed009d29b8e452bcf9238afceacb4440873db16449da98eafdf"
    ),
    "models/deepseek_v41/amd/ops/index_prefill_cdna2.py": (
        "168fd4a04914330e1fb5200be9f812aa6dc62f94ecd880f79253f94891a51b06"
    ),
    "models/deepseek_v41/amd/ops/mhc_gfx90a.py": (
        "9531d282921a2b8ad61de80e17c3f93a196d64bdf13cda8719d55d4e17954a92"
    ),
    "models/deepseek_v41/amd/ops/mxfp4_gfx90a.py": (
        "395b901a26ac2dbe6afb1e10346d48997bcd1d74a53bda313781df515b862633"
    ),
    "models/deepseek_v41/amd/ops/swa_decode_meta.py": (
        "52199f1ab5010fded4f18889aa146aa7d78d4511c2ad2a330cc22597f181b8f0"
    ),
    "models/deepseek_v41/amd/rocm.py": (
        "3ebe1607ec8b6d8a641a603d04b7025600bdd8f02f5ffecc7f49f09fd90638ff"
    ),
    "v1/attention/ops/rocm_aiter_mla_sparse.py": (
        "1fb1837f4ef6c6ea180c9ddbd547a9b9eb7bb37311d7edb122f9ac6171aca097"
    ),
}


def profile(long_context, dspark, max_images=64):
    args = [
        "--renderer-num-workers", "8",
        "--max-model-len",
        "481280" if long_context else "4096",
        "--max-num-batched-tokens",
        "2048" if long_context else "1024",
        "--enable-expert-parallel",
        "--engram-config",
        '{"cpu_offload":true}',
        "--limit-mm-per-prompt",
        json.dumps({"image": max_images}),
        "--mm-processor-cache-gb", "1",
        "--reasoning-parser",
        "deepseek_v41",
        "--tool-call-parser",
        "deepseek_v41",
        "--kernel-config.enable_jit_warmup=False",
    ]
    if long_context:
        args.extend(["--max-num-seqs", "12", "--gpu-memory-utilization", "0.905"])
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
    parser.add_argument("--max-images", type=int, default=64, choices=range(1, 65))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check", action="store_true", help="Validate without serving")
    parser.add_argument(
        "--long-context",
        action="store_true",
        help="Plan for 481280 tokens per sequence, 12 slots and a 90.5%% GPU budget",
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
    if root.name not in ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1214"):
        parser.error("Unrecognized release directory")
    os.environ["MI250_V41_RELEASE"] = root.name.rsplit("-", 1)[-1]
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
    if hashlib.sha256((Path(__file__).resolve().parent/"mi250_gate.so").read_bytes()).hexdigest() != "bbb6a80569276f0fc107c7af26cf8feb98239c82b2193d4903192f6e5d40c8ca":
        sys.exit("Incorrect gfx90a gate library.")
    os.environ["MI250_DSV41_EXPERT26"] = "1"
    os.environ.update(
        VLLM_ROCM_USE_AITER="0",
        VLLM_USE_RUST_FRONTEND="0",
        MI250_DSV41_MM="1",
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
        root.name,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(TP),
        "--distributed-executor-backend",
        "mp",
        "--enable-auto-tool-choice",
        "--enable-prompt-tokens-details",
        "--enable-per-request-metrics",
        "--per-request-spec-decode-metrics", "detailed",
        *profile(a.long_context, a.dspark, a.max_images),
    ]
    if a.long_context:
        host_config = {
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_connector_module_path": "mi250_host_prefix",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"lazy_offload": True, "kv_offload_backend": "cpu"},
        }
        args += ["--enable-prefix-caching", "--kv-transfer-config", json.dumps(host_config)]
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
        print(f"PASS: {root.name} preflight")
        return
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", a.port))
    os.execv(sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *args])


if __name__ == "__main__":
    main()
