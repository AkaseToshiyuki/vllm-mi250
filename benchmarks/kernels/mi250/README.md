# Flash 1214 on gfx90a: code and shared-expert measurements

The HIP experiment in this directory is isolated from model dispatch.
The default launcher uses the calibrated projection and router kernels.
The original serving measurements through R63 used one MI250 host, one
group of eight GCDs, TP8, EP8, the 1214 weights, and up to seven drafts.
The R64–R69 comparison below uses five throughout.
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
R63 measured these paths separately. See the integrated comparison below.

## R64–R69 serving comparison

Both builds used the same 1214 checkpoint, TP8/EP8, five DSpark draft tokens,
adaptive verification, identical capture sizes and identical cache policy.
The deployed changes combine mHC expansion and squaring, fuse RMS rescaling
and batch long input encoding. Both runs used real weights and synthetic
requests on one isolated MI250 node. Each entry averages two runs per build
with temperature zero, fixed output length, seed 317 and thinking disabled.
Long requests share a 204,672-token prefix within each suite. The staggered
test spreads 12 short requests by 175 ms. All other arrivals are synchronous.

Decode TPS excludes the first event of each request and divides remaining
tokens by the time from earliest first event to latest finish. TTFT is the
mean of the per-run medians. The short runs show sampling and timing noise.

| Workload | Baseline TPS | Candidate TPS | Baseline TTFT ms | Candidate TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| one | 104.3 | 106.7 | 177 | 179 |
| short_zh | 74.1 | 79.1 | 178 | 176 |
| four | 265.5 | 266.6 | 438 | 367 |
| multi | 628.2 | 645.5 | 401 | 405 |
| cold | 142.1 | 145.2 | 31933 | 30926 |
| hot | 150.4 | 147.2 | 798 | 396 |
| long_zh | 71.3 | 74.4 | 813 | 409 |
| long_eng | 67.2 | 73.3 | 816 | 413 |
| long_zh2 | 71.8 | 69.7 | 792 | 399 |
| long_code | 115.7 | 118.6 | 809 | 396 |
| long_mix4 | 194.6 | 193.4 | 2762 | 1091 |
| code12 | 431.4 | 489.9 | 7958 | 2081 |
| zh12 | 322.5 | 341.2 | 7983 | 1676 |
| gradual12 | 506.7 | 506.6 | 282 | 290 |

Across 80 real mHC matrices and 15 batch sizes, all 15,632,640 measured
projection and gate outputs matched the reference bits. The integrated
service matched 147 fixed general and 81 Chinese top choices and recorded
log probabilities. Six of eight free-form Chinese completions were identical.
Tool dispatch, images, video, input limits, cold/hot retrieval and two
12-request isolation runs passed. The longest tested inputs were around
205k tokens. No full-capacity or extended soak result is implied.

The extra MXFP4 load stages, split reductions, delayed linear unpack and
alternate indexing and gather kernels remain outside the serving path.
Splitting the producer and peer reduction into two chunks cost more than it
hid. The original top-k selector also changed order on identical input and
selected different equal-scoring IDs under all-way ties. Score equality alone
does not establish identical downstream behavior.

## 1214 evaluation of paged gather and interleaved expert projections

R70 compared the same TP8/EP8 service at five DSpark draft tokens against
54319be. The experiment kept the original checkpoint, BF16 rounding points
and the order of MFMA accumulation. It interleaved corresponding 16-column
gate and up tiles with their scales at load time, looked up the original
FP32 gate expression by BF16 bits, and wrote the product directly into the
down-projection layout. Both 16-row and 32-row tiles used the fused path.

On 46 cases with local routes, 44 expert graphs ran faster, with a median
2.92% reduction in elapsed time. Two cases with only two local routes
regressed by 4.65% and 11.58%. All 460,922,880 checked BF16 values matched
across 51 cases, including empty routes. Gathering eight rows per program
reduced time by 22–30% on the 584-byte, 64-row-page single-request samples
with 16,384 to 184,317 rows. A separate check of the final dispatch matched
the original gather on 32 cases with 32- and 64-row pages.

We ran 14 synthetic workloads twice per build with thinking disabled and
repeated five long workloads twice in reverse build order. Each build
generated 87,024 tokens across 193 timed requests. The long concurrent
workloads shared 204,672 prefix tokens. Aggregate decode excludes the first
chunk per request and spans the whole batch through the last completion.
End-to-end throughput includes time to first output.

| Workload | Baseline decode (tok/s) | Candidate decode (tok/s) | End-to-end change |
| --- | ---: | ---: | ---: |
| Short code | 102.80 | 109.15 | +5.77% |
| Short, 12 concurrent | 629.60 | 647.25 | +2.64% |
| Long Chinese | 73.72 | 74.03 | +0.45% |
| Long code | 120.12 | 121.97 | +1.48% |
| Long code, 12 concurrent | 498.27 | 503.43 | +1.23% |
| Long Chinese, 12 concurrent | 374.88 | 377.60 | +0.12% |

All 228 fixed positions matched in their top choices and recorded log
probabilities. Seven of eight free-form Chinese strings matched. Both long
retrieval checks recovered the marker, with one punctuation difference and
different log probabilities. Median prefill for 204,720 uncached tokens
fell from 30.810 to 30.592 seconds. First-run prefill speedups at shorter
lengths mostly disappeared when the baseline was warm.

Mean end-to-end throughput increased in 13 of 14 workloads, with a median
gain of 1.21%. Only six workloads improved on more than half of their
paired runs. The average of the per-run median times to first output for
12 concurrent long Chinese requests rose from 1.37 to 1.93 seconds, with
substantial variation across runs. The serving path remains at R69.

## Final 1214 MI250 measurements (R78–R82, 2026-12-17)

One node with eight gfx90a devices ran the baseline (R69) and final build
in separate intervals. Both used TP8 with expert parallelism, 12 scheduler
slots, 481,280 tokens per sequence, and DSpark fixed at five. No weights
were changed. Each build produced 88,432 tokens in 203 timed requests,
including the supplemental prefill checks. The 14 workloads below ran
three times each with thinking off, temperature zero and fixed output
budgets. Long follow-ups shared at least 204,672 cached tokens.

| Workload | Baseline decode (tok/s) | Final decode (tok/s) | End-to-end gain |
| --- | ---: | ---: | ---: |
| Short code | 104.0 | 119.3 | 14.16% |
| Short Chinese | 74.1 | 82.4 | 10.72% |
| Short, four streams | 279.0 | 299.6 | 7.11% |
| Short, 12 streams | 648.5 | 706.4 | 8.85% |
| Cold retrieval | 144.2 | 158.7 | 4.22% |
| Cached retrieval | 149.6 | 163.8 | 9.36% |
| Long Chinese A | 74.0 | 82.6 | 11.25% |
| Long English | 69.0 | 81.8 | 17.85% |
| Long Chinese B | 75.1 | 80.9 | 7.26% |
| Long code | 113.2 | 139.1 | 21.34% |
| Long mixed, four streams | 202.4 | 212.1 | 5.25% |
| Long code, 12 streams | 504.6 | 550.7 | 8.67% |
| Long Chinese, 12 streams | 376.6 | 396.3 | 4.81% |
| Staggered, 12 streams | 506.5 | 567.1 | 11.88% |

Decode excludes the first event of each stream and measures the batch
from its first output through its last. End-to-end throughput includes
the initial wait. All 14 median throughputs improved and 41 of 42 paired
runs improved. The median end-to-end gain was 9.10%. Median prefill for
204,720 uncached tokens fell from 30.813 to 29.742 seconds. Concurrent
long Chinese median first output rose from 1.443 to 1.810 seconds.
Long code draft acceptance moved from 62.67% to 71.93%. Changes in
generated continuations also affect throughput.

- Eight-rank BF16 reduction retained its calibrated accumulation order.
  A two-slot local mailbox replaced the acknowledgement collective on
  eligible paths. It reduced median time by 43.61% over 38 sizes. There
  were zero mismatches in 601 additional interleaved, delayed-rank calls.
  A stalled peer can trigger a device trap after 48 billion clock ticks.
  Device failure and extended soak were not tested.
- Splitting W2 into column slices and overlapping reduction with subsequent
  compute lost to the intact path in all 28 operator workloads. The median
  penalty was 15.92%. The shipped tiny expert kernel uses one wave per
  workgroup. The combined expert and synchronization path reduced median
  time by 22.77% over 69 cases, 3.06% beyond the synchronization change.
- Stable page compaction selects dense gather, direct paged attention or
  staging of selected rows in the existing workspace. All 113,262,592
  BF16 elements matched across 24 cases. Median time fell by 27.53%.
  Run `python bench_sparse.py --smoke` with one visible gfx90a device
  and the prepared package for a three-path check. Omit the flag for all
  24 shapes. Use a standalone process on an idle device.
- Eight renderer workers share only identical plain segments in flight.
  No completed prompts are retained by this change.

All 228 fixed positions matched in top choices and recorded log
probabilities. Eight short Chinese texts matched verbatim. Long retrieval
returned the correct identifier with punctuation and log probability
differences. The final build also retrieved the marker at 479,743 tokens
and after extending to 479,977 tokens. These tests do not establish
determinism for arbitrary prompts or simultaneous full-context capacity.
