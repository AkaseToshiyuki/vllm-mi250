# SPDX-License-Identifier: Apache-2.0
"""Build the MI250 overlay in a new directory from a vLLM 0.34 ROCm wheel."""

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
OPS = "models/deepseek_v41/amd/ops/"
GATE = "model_executor/layers/fused_moe/router/mi250_gate.hip"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_checked(src: Path, dst: Path, expected: str) -> None:
    if not src.is_file() or sha(src) != expected:
        raise ValueError(f"Unexpected source digest or missing file: {src}")
    if src.suffix == ".py":
        compile(src.read_bytes(), str(src), "exec")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def compile_hip(src: Path, out: Path) -> str:
    hipcc = os.environ.get("HIPCC", "/opt/rocm/bin/hipcc")
    flags = []
    if src.name == "norm64.hip":
        flags = ["-ffp-contract=off", "-fno-fast-math"]
    subprocess.run(
        [
            hipcc,
            *flags,
            "-O3",
            "-std=c++17",
            "-fPIC",
            "--shared",
            "--offload-arch=gfx90a",
            str(src),
            "-o",
            str(out),
        ],
        check=True,
    )
    return sha(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    if out.exists():
        parser.error("Select a new output directory")
    spec = importlib.util.find_spec("vllm")
    version = importlib.metadata.version("vllm")
    if not spec or not spec.origin or version.split("+")[0] != "0.34.0":
        parser.error("Use the vLLM 0.34.0 ROCm environment")
    wheel = Path(spec.origin).resolve().parent
    if wheel == ROOT / "vllm" or not (wheel / "_rocm_C.abi3.so").exists():
        parser.error("Run this script with the ROCm wheel on sys.path")
    script = (SOURCE / "serve.py").read_text()
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(script).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("PATCHES", "MODEL")
    }
    model = constants["MODEL"]
    checkpoint = args.model or Path.home() / model
    if checkpoint.resolve().name != model:
        parser.error(f"Expected checkpoint {model}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        build = Path(tmp) / "run"
        pkg = build / "vllm"
        launch = build / "examples/mi250"
        launch.mkdir(parents=True)
        shutil.copytree(wheel, pkg, ignore=shutil.ignore_patterns("__pycache__"))
        patches = constants["PATCHES"]
        for rel, digest in patches.items():
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise ValueError(rel)
            if rel.endswith(".so"):
                continue
            src = ROOT / "vllm" / rel
            if rel == "tokenizers/mi250_ds1214_encoding.py":
                src = checkpoint / "encoding/encoding.py"
            copy_checked(src, pkg / rel, digest)
        for rel, old in patches.items():
            if not rel.endswith(".so"):
                continue
            if not rel.startswith(OPS + "lib"):
                raise ValueError(rel)
            src = OPS + Path(rel).stem.removeprefix("lib") + ".hip"
            if src not in patches:
                raise ValueError(src)
            script = script.replace(old, compile_hip(pkg / src, pkg / rel))
        if GATE not in patches:
            raise ValueError("Missing gate source check")
        gate = compile_hip(pkg / GATE, launch / "mi250_gate.so")
        script, n = re.subn(
            r'(mi250_gate\.so".*? != ")[0-9a-f]{64}"',
            lambda m: m[1] + gate + '"',
            script,
        )
        if n != 1:
            raise ValueError("Missing gate library check")
        compile(script, "serve.py", "exec")
        (launch / "serve.py").write_text(script)
        shutil.copyfile(ROOT / "mi250_host_prefix.py", build / "mi250_host_prefix.py")
        shutil.copy2(SOURCE / "run.sh", build / "run.sh")
        (build / "run.sh").chmod(0o700)
        build.rename(out)
    print(f"Ready: {out / 'run.sh'} --check")


if __name__ == "__main__":
    main()
