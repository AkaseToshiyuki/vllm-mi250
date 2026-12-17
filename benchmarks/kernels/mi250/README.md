# Flash 1214 on gfx90a: code and shared-expert measurements

The HIP experiment in this directory is isolated from model dispatch.
The default launcher uses the calibrated projection and router kernels.
All numbers below come from one MI250 host, one process group of eight
GCDs, TP8, EP8, the 1214 weights, and adaptive DSpark with up to 7 drafts.
Use the [runtime build](../../../MI250.md) for this branch.

## Separate output content from compute time

With the service running, set `VLLM_API_KEY` in the caller's environment.
Use `--smoke` for one short request. The full run makes four synthetic
requests at roughly 204,700 prompt tokens. It uses a fresh cache salt,
temperature zero, seed 317, no thinking and fixed output lengths. It only
connects to the loopback interface.

```bash
python benchmarks/kernels/mi250/bench_code.py --smoke
python benchmarks/kernels/mi250/bench_code.py
```

A streaming chunk may contain several tokens. Overall decode throughput
excludes the first chunk. Segment rates use only consecutive chunks wholly
inside the introduction or the first fenced code block. A segment needs
ten observed intervals. These rates do not measure individual GPU kernels.
For offline replay, each JSONL line should contain a `summary.label` and a
`requests` array. A single stream must have a prompt length `p`, a flat list
of generated `output_ids` and `ev` pairs of monotonic seconds and token counts.

On a 1,152-token bounded queue response, the baseline measured 88.3 tokens/s
for the introduction and 159.3 for the code block. The first 320 tokens of a
different sample contained mostly prose. Four runs of the same short test
ranged from 90.2 to 116.4 tokens/s, with 34.74–47.49% submitted drafts
accepted. The median inter-chunk gap ranged from 38.41 to 38.51 ms.

## Check the independent HIP experiment

The two projections consume the same input and assign separate wavefronts
to FP32 router scores and BF16 gate/up output. Preserve the original
accumulation order for both paths. Run the following on one idle GCD,
using the private runtime created by the branch build script.

```bash
src=benchmarks/kernels/mi250
libdir=$(mktemp -d)
/opt/rocm/bin/hipcc -O3 -std=c++17 -fPIC --shared --offload-arch=gfx90a \
    "$src/joint61.hip" -o "$libdir/libjoint61.so"
HIP_VISIBLE_DEVICES=0 python "$src/bench_joint.py" \
    --runtime "$out" --model "$model" --library "$libdir/libjoint61.so"
```

Each JSON row reports the two-stream reference, serial reference and
four candidate timings. The serving experiment used candidate 3, the
fourth timing entry. Across ten shapes the median time reduction versus
the two-stream reference was 11.22%. The selected path matched all
27,288,576 compared router and shared-output elements bit for bit.

In the first serving run throughput improved on 10 of 19 cases. In a
second run it improved on 9 of 16. Fourteen workloads were common to
both pairs. For each of those workloads, averaging its two baseline runs
and its two experimental runs gave 7 throughput wins out of 14. Five won
both times. The median throughput change was +0.21%, and the median change
in stream event gap was −0.64%. The experiment did not meet the requirement
for a throughput win on a majority of repeated workloads. It remains a
benchmark only. Fixed checks matched 147 general and 81 Chinese positions
with equal observed log probabilities. One free-text answer varied.

## R63 – exact mHC normalization and input tokenization

These standalone checks use the 1214 runtime and weights. Neither benchmark
alters the serving configuration. Run on an idle gfx90a with the vLLM ROCm
environment active. The CPU benchmark sets its thread count in its own process.

```bash
src=benchmarks/kernels/mi250
libdir=$(mktemp -d)
/opt/rocm/bin/hipcc -O3 -ffp-contract=off -fno-fast-math --offload-arch=gfx90a \
    -shared -fPIC "$src/norm63.hip" -o "$libdir/norm63.so"
HIP_VISIBLE_DEVICES=0 python "$src/bench_mhc.py" --model "$model" \
    --runtime "$out" --library "$libdir/norm63.so"
python "$src/bench_tokenize.py" --model "$model" --runtime "$out"
```

The mHC check rotates both projection matrices for each of 40 backbone
layers using synthetic BF16 residuals. It keeps the FP32 matrix product,
mean reduction and Sinkhorn implementation. A Triton kernel writes the
expanded input and squared input together. A HIP kernel computes a reciprocal
root in double precision after adding epsilon in FP32, rounds it to FP32
and scales the 24 projected columns. Native gfx90a rsqrtf failed the bitwise
comparison on the reference stack. Revalidate with the local compiler and
PyTorch version before using a new build.

The packaged check on one GCD matched 5,448,960 FP32 mix values and as many
gate values bit for bit. The median reduction in local time over nine row
counts was 11.48%. For 64 rows the time for the full rotation was 5.300 ms
versus 4.533 ms. These figures cover normalization, projection and gates only.

The CPU check splits ordinary text at boundaries already isolated by the
first two pre-tokenizer stages and preserves the special spans. It compares
the release encoder against fast batch encoding with 12 CPU threads. The
test set includes numeric, Chinese, mixed-script and unsplittable text.
Production integration would need a bounded worker pool, fork safety,
an explicit fallback for unsupported tokenizer configurations and media
and tool regression coverage. No end-to-end gain is claimed for either path.
