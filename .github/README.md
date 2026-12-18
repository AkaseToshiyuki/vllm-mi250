# vLLM for AMD Instinct MI250

This fork maintains **gfx90a** kernels and launchers for five model checkpoints. Each model branch builds on [vLLM v0.34.0](https://github.com/AkaseToshiyuki/vllm-mi250/tree/mi250/upstream-v0.34.0). Select the branch that matches your weights before building.

[上游 vLLM 说明](https://github.com/AkaseToshiyuki/vllm-mi250/blob/main/README.md) · [MI250 优化手册](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/deepseek-v4.1-flash-1214/benchmarks/kernels/mi250/MI250-PLAYBOOK.zh-CN.md) · [R1–R82 逐轮实测](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/deepseek-v4.1-flash-1214/benchmarks/kernels/mi250/MI250-ROUNDS.zh-CN.md)

## Model branches

| Checkpoint and setup guide | Branch | GPU layout | Draft tokens |
| --- | --- | --- | --- |
| [DeepSeek V4.1 Flash 1214](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/deepseek-v4.1-flash-1214/MI250.md) | `mi250/deepseek-v4.1-flash-1214` | TP8 | DSpark 5 |
| [DeepSeek V4.1 Flash 1017](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/deepseek-v4.1-flash-1017/MI250.md) | `mi250/deepseek-v4.1-flash-1017` | TP8 | DSpark 7 |
| [GLM 5.3 Flash](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/glm-5.3-flash/MI250.md) | `mi250/glm-5.3-flash` | TP8 | MTP 3 |
| [Qwen3.8 Flash Next FP8](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/qwen-3.8-flash-next/MI250.md) | `mi250/qwen-3.8-flash-next` | TP4 | MTP 2 |
| [Qwen3.8 27B FP8](https://github.com/AkaseToshiyuki/vllm-mi250/blob/mi250/qwen-3.8-27b/MI250.md) | `mi250/qwen-3.8-27b` | TP2 | MTP 3 |

TP counts GPU compute dies (GCDs). One MI250 module has two GCDs. The table lists the defaults in the published launchers.

### Start with DeepSeek 1214

```bash
git clone --branch mi250/deepseek-v4.1-flash-1214 --single-branch \
  https://github.com/AkaseToshiyuki/vllm-mi250.git
cd vllm-mi250
cat MI250.md
```

Follow the guide to prepare a separate runtime and run its preflight check. The 1017 and 1214 checkpoints use different prompt encoders. Keep each checkpoint with its matching launcher.

**1214 deployment scope.** The published profile uses 481,280 tokens per sequence, a 2,048-token prefill budget, 12 sequence slots and 64 image slots. The separate four-way KV sharding deployment uses 22 sequence slots and 256 image slots. That deployment requires additional patches beyond the published branch. For routing, use the running scheduler's admission limit. The KV cache concurrency estimate measures capacity at maximum context length.

## Archived tags

The [v0.35.0 baseline](https://github.com/AkaseToshiyuki/vllm-mi250/tree/mi250/upstream-v0.35.0) and the four compatibility candidates below are preserved as tags. The candidates passed source-level checks only. Build them against matching v0.35.0 ROCm components.

- [DeepSeek 1017](https://github.com/AkaseToshiyuki/vllm-mi250/tree/candidate/v0.35.0/deepseek-v4.1-flash-1017)
- [GLM 5.3 Flash](https://github.com/AkaseToshiyuki/vllm-mi250/tree/candidate/v0.35.0/glm-5.3-flash)
- [Qwen3.8 Flash Next FP8](https://github.com/AkaseToshiyuki/vllm-mi250/tree/candidate/v0.35.0/qwen-3.8-flash-next)
- [Qwen3.8 27B FP8](https://github.com/AkaseToshiyuki/vllm-mi250/tree/candidate/v0.35.0/qwen-3.8-27b)

Existing clones can refresh the remote branch list and download the archived tags with `git fetch origin --prune --tags`. To inspect an archived build, use `git switch --detach refs/tags/candidate/v0.35.0/glm-5.3-flash` with the desired tag name.
