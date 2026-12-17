# SPDX-License-Identifier: Apache-2.0
"""Fast plain-text encoding only between existing 1214 control boundaries."""

import json
import re
from functools import lru_cache

_edge = re.compile(
    r"(?:[0-9](?=[\x00-\x2f\x3a-\x7f一-龥])|[一-龥](?=[\x00-\x7f，。！？、；：“”（）]))"
)


@lru_cache(maxsize=2)
def _compatible(plain):
    data = json.loads(plain.to_str())
    pre = data.get("pre_tokenizer") or {}
    p = pre.get("pretokenizers", [])
    return (
        hasattr(plain, "encode_batch_fast")
        and data.get("normalizer") in (None, {"type": "Sequence", "normalizers": []})
        and pre.get("type") == "Sequence"
        and len(p) == 4
        and all(
            v.get("type") == "Split"
            and v.get("behavior") == "Isolated"
            and v.get("invert") is False
            for v in p[:3]
        )
        and p[0].get("pattern") == {"Regex": r"\p{N}{1,3}"}
        and p[1].get("pattern") == {"Regex": "[一-龥぀-ゟ゠-ヿ]+"}
        and p[3].get("type") == "ByteLevel"
        and p[3].get("add_prefix_space") is False
        and data["model"]["type"] == "BPE"
        and not data["model"].get("dropout")
        and not data.get("added_tokens")
        and not data.get("padding")
        and not data.get("truncation")
    )


def _segments(text):
    # Numeric and CJK runs are isolated before BPE. Never split inside a run.
    pos = 0
    while len(text) - pos >= 16384:
        found = _edge.search(text, pos + 8191, pos + 16384)
        if not found:
            break
        yield text[pos : found.end()]
        pos = found.end()
    if pos < len(text):
        yield text[pos:]


@lru_cache(maxsize=1)
def _notice():
    print("MI250 1214 segmented CPU encoding active", flush=True)


def encode_long(prompt, tokenizer, native):
    if len(prompt) < 32768 or not isinstance(prompt, native._Prompt):
        return native.tokenize_prompt(prompt, tokenizer)
    backend = tokenizer.backend_tokenizer
    plain, special = native._literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    if not _compatible(plain):
        return native.tokenize_prompt(prompt, tokenizer)
    # At most one shared bounded Rayon pool per API process. No request state
    # or user text is retained. Only ordinary spans enter the batch encoder.
    pieces = []
    markers = []
    cursor = 0
    for a, b in prompt.special_spans:
        if a > cursor:
            pieces.extend(_segments(prompt[cursor:a]))
        key = prompt[a:b]
        if key not in special:
            return native.tokenize_prompt(prompt, tokenizer)
        markers.append((len(pieces), special[key]))
        cursor = b
    if cursor < len(prompt):
        pieces.extend(_segments(prompt[cursor:]))
    if not pieces or len(pieces) > 4096:
        return native.tokenize_prompt(prompt, tokenizer)
    _notice()
    encoded = plain.encode_batch_fast(pieces, add_special_tokens=False)
    ids = []
    i = 0
    for pos, token in markers:
        while i < pos:
            ids.extend(encoded[i].ids)
            i += 1
        ids.append(token)
    for rest in encoded[i:]:
        ids.extend(rest.ids)
    return ids
