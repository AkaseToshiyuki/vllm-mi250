# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU-only check of pre-tokenizer boundaries. No service or cache."""

import argparse
import importlib.util
import json
import os
import re
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

# Each of these boundaries is already isolated in one of the first two Split stages.
edge = re.compile(
    r"(?:[0-9](?=[\x00-\x2f\x3a-\x7f一-龥])|[一-龥](?=[\x00-\x7f，。！？、；：“”（）]))"
)


def segments(text, grain=8192):
    pos = 0
    while len(text) - pos >= 2 * grain:
        v = edge.search(text, pos + grain - 1, min(len(text), pos + 2 * grain))
        if not v:
            break
        yield text[pos : v.end()]
        pos = v.end()
    if pos < len(text):
        yield text[pos:]


def validate(backend):
    data = json.loads(backend.to_str())
    p = data["pre_tokenizer"]["pretokenizers"]
    assert data["normalizer"] in [None, {"type": "Sequence", "normalizers": []}]
    assert (
        len(p) == 4
        and p[0]["pattern"]["Regex"] == r"\p{N}{1,3}"
        and p[1]["pattern"]["Regex"] == "[一-龥぀-ゟ゠-ヿ]+"
    )
    assert all(
        z["type"] == "Split" and z["behavior"] == "Isolated" and not z["invert"]
        for z in p[:3]
    )
    assert p[3]["type"] == "ByteLevel" and not p[3]["add_prefix_space"]
    assert data["model"]["type"] == "BPE" and not data["model"].get("dropout")
    assert not data["added_tokens"] and not data["padding"] and not data["truncation"]


def encode(prompt, plain, special):
    parts = []
    cursor = 0
    pieces = []
    for a, b in prompt.special_spans:
        if a > cursor:
            units = list(segments(prompt[cursor:a]))
            pieces.append((len(parts), len(parts) + len(units), None))
            parts.extend(units)
        pieces.append((0, 0, special[prompt[a:b]]))
        cursor = b
    if cursor < len(prompt):
        units = list(segments(prompt[cursor:]))
        pieces.append((len(parts), len(parts) + len(units), None))
        parts.extend(units)
    encoded = plain.encode_batch_fast(parts, add_special_tokens=False)
    ids = []
    for a, b, v in pieces:
        if v is None:
            for k in range(a, b):
                ids.extend(encoded[k].ids)
        else:
            ids.append(v)
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = "12"
    from tokenizers import Tokenizer

    path = args.runtime / "vllm/tokenizers/mi250_ds1214_encoding.py"
    spec = importlib.util.spec_from_file_location("release_encoder", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    backend = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tok = SimpleNamespace(backend_tokenizer=backend)
    plain, sp = native._literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    validate(plain)
    texts = {
        "mixed": (" １２９  ٣١٢٣ 🤔  中文标点。é 末尾123:" + native.eos_token + "\r\n")
        * 4000,
        "chinese": (
            "长上下文包含了中文标点和操作说明。带有换行的前缀，不应该破坏控制标记。\n"
        )
        * 4800,
        "python": (
            "def process_item_12345(x):\r\n    return x * 131 + 0x73  # check 987.631\n"
        )
        * 6800,
        "no_cut": "Alphabetic text without numeric boundaries. " * 4000,
    }
    plain.encode_batch_fast(["warmup"], add_special_tokens=False)
    for name, text in texts.items():
        prompt = native.encode_messages(
            [dict(role="user", content=text)],
            thinking_mode="chat",
            reasoning_effort="high",
        )

        def baseline(prompt=prompt):
            return native.tokenize_prompt(prompt, tok)

        def candidate(prompt=prompt):
            return encode(prompt, plain, sp)

        timings = [[], []]
        outputs = [None, None]
        for j in range(3):
            for i in (j % 2, 1 - j % 2):
                start = time.perf_counter()
                outputs[i] = (baseline, candidate)[i]()
                timings[i].append((time.perf_counter() - start) * 1000)
            if outputs[0] != outputs[1]:
                raise RuntimeError(f"Token ID mismatch: {name}")
        print(
            json.dumps(
                dict(
                    sample=name,
                    ids=len(outputs[0]),
                    median_ms=[statistics.median(s) for s in timings],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
