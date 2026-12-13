# SPDX-License-Identifier: Apache-2.0
"""Exercise DSV4.1 host lookup, window gathers, and adaptive draft allocation."""

from types import SimpleNamespace

import torch

from vllm.models.deepseek_v41.common.engram import (
    ParallelEngramEmbedding,
    get_accelerator_view_from_cpu_tensor,
)
from vllm.models.deepseek_v41.nvidia.model_state import _gather_replay_batch_kernel
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    assign_draft_token_budget,
)


def check_lookup():
    values = torch.randn(97, 256).to(torch.float8_e4m3fn).pin_memory()
    scales = torch.randint(123, 132, (97, 8), dtype=torch.uint8).pin_memory()
    views = tuple(get_accelerator_view_from_cpu_tensor(t) for t in (values, scales))
    layer = SimpleNamespace(
        _storage=lambda: views,
        part_n_hash_cols=3,
        head_start=21,
        _uses_small_host_pages=False,
        _num_sms=104,
        peer_rows=0,
        vocab_start_idx=100,
        vocab_end_idx=197,
        n_hash_cols=24,
        dim=256,
        block_size=32,
    )
    indices = torch.randint(96, 202, (17, 24))
    indices[:2, 21:] = torch.tensor([[99, 100, 196], [197, 123, 123]])
    local = indices[:, 21:] - 100
    valid = (local >= 0) & (local < 97)
    rows = local.clamp(0, 96)
    packed = torch.cat((values.view(torch.uint8), scales), dim=1)[rows]
    expected = values.float()[rows] * (
        2.0 ** (scales[rows].int() - 127)
    ).repeat_interleave(32, dim=-1)
    for target in (packed, expected.bfloat16()):
        target[~valid] = 0
        for background in (False, True):
            out = torch.empty_like(target, device="cuda")
            ParallelEngramEmbedding.lookup(layer, indices.cuda(), out, background)
            torch.testing.assert_close(out.cpu(), target, atol=0, rtol=0)
    print("Engram pinned host lookup PASS, packed and BF16, foreground and background")


def check_gather():
    lengths = [1, 127, 128, 129, 639]
    starts = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    kept = torch.tensor(
        [0, 1, 127, 128, 128, 128], device="cuda", dtype=torch.int32
    ).cumsum(0, dtype=torch.int32)
    end = torch.tensor([43, 227, 228, 229, 563200], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, 100, 100, 100, 0], device="cuda", dtype=torch.int32)
    pos = torch.arange(sum(lengths), device="cuda", dtype=torch.int64)
    slots = torch.stack((pos * 3, pos * 3 + 1, pos * 3 + 2))
    rows = torch.empty(512, device="cuda", dtype=torch.int64)
    subset = torch.empty_like(rows)
    boundaries = torch.empty_like(starts)
    kv = torch.empty_like(end)
    out = slots.new_empty((3, 512))
    _gather_replay_batch_kernel[(5,)](
        starts,
        starts - kept,
        end,
        offsets,
        pos,
        slots,
        slots.stride(0),
        rows,
        boundaries,
        subset,
        out,
        out.stride(0),
        kv,
        128,
        NUM_GROUPS=3,
        BLOCK=128,
    )
    expected = torch.cat(
        [pos[b - min(128, n) : b] for b, n in zip(starts.tolist()[1:], lengths)]
    )
    assert torch.equal(rows, expected) and torch.equal(subset, expected)
    assert torch.equal(out, slots[:, expected]) and torch.equal(boundaries, kept)
    assert kv.tolist() == [0, 100, 100, 101, 563072]
    print("SWA gather PASS, mixed lengths, 1024 -> 512 rows, KV starts", kv.tolist())


def check_drafts():
    probs = torch.tensor([[0.95] * 5, [0.65] * 5, [0.15] * 5], device="cuda")
    idx = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int32)
    scratch = torch.empty(15, device="cuda", dtype=torch.int32)
    for budget in (0, 3, 7, 10):
        cap = torch.tensor([5, 4, 2], device="cuda", dtype=torch.int32)
        surv = probs[idx].cumprod(1)
        surv[torch.arange(5, device="cuda")[None, :] >= cap[:, None]] = -1
        best = surv.flatten().topk(budget).indices // 5
        expected = torch.bincount(best, minlength=3)
        assign_draft_token_budget(probs, idx, cap, budget, scratch)
        assert torch.equal(cap, expected)
        print("DSpark budget", budget, "allocation", cap.tolist(), "PASS")


if __name__ == "__main__":
    torch.manual_seed(1017)
    check_lookup()
    check_gather()
    check_drafts()
