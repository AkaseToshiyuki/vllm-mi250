# SPDX-License-Identifier: Apache-2.0
"""Measure prose and fenced-code throughput separately for a local 1214 service.

Use --replay with synthetic JSONL to review an earlier run without GPU work.
Raw requests, authentication and response text are never printed.
"""

import argparse
import json
import os
import secrets
import statistics
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from tokenizers import Tokenizer

MODEL = "DeepSeek-V4.1-Flash-1214"
FENCE = chr(96) * 3


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def archive(lines):
    return "".join(
        f"Line {i:05d}: key {(i * 1871 + 4329) % 1000000:06d} maps to field "
        f"{i % 97} in the archive.\n"
        for i in range(lines)
    )


def tasks(smoke):
    section = archive(8 if smoke else 5685)
    prefix = (
        "The following is an archive. Read the verification code from its middle.\n"
        + section
        + "\nVerification code TIN-5339.\n"
        + section
        + "\nStart your answer with the verification code and then "
    )
    text = (
        "Implement a bounded queue in Python with type hints. Explain the design "
        "and write complete unit tests. Include edge cases, complexity and a worked example."
    )
    if smoke:
        yield "smoke", prefix + text, 48
        return
    yield "long_code", prefix + text, 320
    yield "full_queue", prefix + text, 1152
    yield (
        "queue_py",
        prefix
        + text
        + (
            " After the verification code, start immediately with a Python code block."
            " Put the design explanation after the code."
        ),
        384,
    )
    yield (
        "design",
        prefix
        + (
            "Explain the tradeoffs for a thread-safe bounded queue implementation, "
            "using only prose and no code snippets."
        ),
        384,
    )


def measure(prompt, limit, salt, port):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "seed": 317,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "cache_salt": salt,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
    }
    req = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["VLLM_API_KEY"],
        },
    )
    events, ids = [], []
    usage = None
    client = build_opener(ProxyHandler({}), LocalOnly())
    start = time.perf_counter()
    with client.open(req, timeout=180) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            part = json.loads(line[6:])
            if part.get("error"):
                raise ValueError("Server reported a stream error")
            usage = part.get("usage") or usage
            if part.get("choices"):
                chunk = part["choices"][0].get("token_ids") or []
                if chunk:
                    events.append((time.perf_counter() - start, len(chunk)))
                    ids.extend(chunk)
    if not usage or usage["completion_tokens"] != len(ids) or len(ids) != limit:
        raise ValueError("Missing streamed token IDs or incomplete generation")
    return {"ev": events, "output_ids": ids, "p": usage["prompt_tokens"]}


def analyze(tok, r):
    """Count only intervals whose two events stay in the same segment."""
    ids = r["output_ids"]
    events = r["ev"]
    if len(events) < 2 or sum(n for _, n in events) != len(ids):
        raise ValueError("Cannot measure this event trace")
    text = tok.decode(ids)
    first = text.find(FENCE)
    closing = text.find(FENCE, first + 3) if first >= 0 else -1

    def end_of_marker(pos):
        if pos < 0:
            return len(ids)
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(tok.decode(ids[:mid])) >= pos + 3:
                hi = mid
            else:
                lo = mid + 1
        return lo

    left, right = end_of_marker(first), end_of_marker(closing)
    out = {
        "input": r["p"],
        "generated": len(ids),
        "marker": "TIN-5339" in text,
        "fence_end": left if first >= 0 else None,
        "decode_tps": round(
            (len(ids) - events[0][1]) / (events[-1][0] - events[0][0]), 2
        ),
    }
    seen = 0
    records = []
    for stamp, count in events:
        kind = "other"
        if seen + count <= left:
            kind = "intro"
        elif seen >= left and seen + count <= right:
            kind = "code"
        records.append((kind, stamp, count))
        seen += count
    for kind in ("intro", "code"):
        sample = [
            (n, t - u)
            for (k, t, n), (h, u, _) in zip(records[1:], records)
            if k == h == kind
        ]
        if len(sample) < 10:
            continue
        size = sum(n for n, _ in sample)
        duration = sum(dt for _, dt in sample)
        out[kind] = {
            "events": len(sample),
            "tokens": size,
            "tps": round(size / duration, 2),
            "tokens_per_event": round(size / len(sample), 3),
            "gap_ms": round(1000 * statistics.median(dt for _, dt in sample), 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path.home() / MODEL)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--replay", type=Path)
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if args.replay:
        with args.replay.open() as f:
            for line in f:
                row = json.loads(line)
                if len(row["requests"]) == 1:
                    print(
                        json.dumps(
                            {
                                "task": row["summary"]["label"],
                                **analyze(tok, row["requests"][0]),
                            }
                        )
                    )
        return
    salt = secrets.token_hex(16)
    for name, prompt, n in tasks(args.smoke):
        row = measure(prompt, n, salt, args.port)
        print(json.dumps({"task": name, **analyze(tok, row)}), flush=True)


if __name__ == "__main__":
    main()
