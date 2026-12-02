[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T10 · Spend verification on likely prefixes

A longer draft gives the target model more opportunities to accept tokens and costs more to verify. DeepInfer chooses a decode budget using estimated useful output per unit of time, then spends the draft portion of that budget on the most promising prefixes.

## The mechanism

The draft confidence head estimates whether a proposal at a particular position survives, given that its earlier draft tokens survived. Multiply those conditional estimates along the prefix to estimate survival to any position. For example, the second draft contributes only when both the first and second proposals are accepted. Each additional verification slot buys one prefix-survival probability's worth of expected accepted tokens.

The scheduler reserves one base query row per active sequence. Here `Q` is the total number of query rows and `Q − active sequences` is the number of extra draft rows. To choose `Q`, the CPU ranks earlier prefix estimates and evaluates candidate graph buckets against a startup forward-time curve, corrected with recent forward and sampler timings. With overlap, it can choose this budget using step `N−2` estimates and let the device allocate it using fresher `N−1` confidence collected with the draft. The separate time horizons keep the budget from using later proposals in the same block to select an earlier position. [DSpark confidence and scheduler design](https://arxiv.org/html/2607.05147v1#S3.SS2)

## Follow the source

The graph shows data flow for a decode step whose requests overlap in ZOS mode, with variable-length verification enabled. The CPU allocates per-request lengths directly when running without that device correction.

```mermaid
flowchart TD
    A["CPU prefix estimates from N-2"] --> C["MTPVarlen.schedule"]
    B["Decode graph cost curve"] --> C
    C --> D["total_q"]
    E["Device confidence from N-1"] --> F["compute_seqlens_q_by_confidence_rates"]
    D --> F
    F --> G["seqlens_q and cu_seqlens_q"]
    G --> H["Decode forward and sampling"]
```

| Diagram step | Runtime behavior | Official source |
| --- | --- | --- |
| `process_MTPInfo` and `profile_decode_perf` | The scheduler shifts the confidence history and computes prefix products. The runner loads or profiles startup device-graph costs. An empty curve sends all available draft rows for verification. | [`csrc/engine/scheduler.hpp:1293–1347`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L1293-L1347)<br>[`deepinfer/worker/model_runner.py:606–648`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L606-L648)<br>[`csrc/engine/mtp_varlen.hpp:137–174`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L137-L174) |
| `MTPVarlen.schedule` | Uses sequence counters to choose `N−2` estimates for the budget. It scores each feasible bucket by expected output divided by estimated cost. The scheduler can coordinate the choice across DP ranks so a slow rank's cost enters the group decision. | [`csrc/engine/mtp_varlen.hpp:172–279`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L279)<br>[`csrc/engine/mtp_varlen.hpp:280–333`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L280-L333) |
| `Worker._correct_seqlens_qk` | In the supported overlap path the worker remaps requests and passes the previous device confidence and the CPU budget to the allocation kernel. | [`deepinfer/worker/worker.py:199–264`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L199-L264) |
| `compute_seqlens_q_by_confidence_rates` | The CUDA kernel computes prefix products and ranks draft positions. Equal values are ordered by earlier flattened index. It writes per-request lengths, inclusive cumulative lengths, and a host-visible copy of the per-request lengths. | [`deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py:15–110`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110) |

## Trace it by hand

Take two active requests `A` and `B`, with up to two draft rows each. The older conditional confidences are `A = (0.90, 0.50)` and `B = (0.80, 0.50)`. Their prefix scores are `(0.90, 0.45)` and `(0.80, 0.40)`. The first two rows of every bucket are reserved for the two requests. Assume the following total costs in arbitrary time units.

| Graph capacity `Q` | Expected committed tokens | Cost | Expected tokens per unit time |
| ---: | ---: | ---: | ---: |
| 2 | 2.00 | 1.00 | 2.00 |
| 4 | `2 + 0.90 + 0.80 = 3.70` | 1.30 | 2.85 |
| 6 | `3.70 + 0.45 + 0.40 = 4.55` | 1.95 | 2.33 |

Choose **`Q = 4`**, giving two extra rows. Now use fresher conditional confidences `A = (0.70, 0.50)` and `B = (0.90, 0.90)`. The ranked prefix scores are `B1 = 0.90`, `B2 = 0.81`, `A1 = 0.70`, and `A2 = 0.35`. Both extra rows go to `B`. The resulting `seqlens_q` is **`[1, 3]`**, and the inclusive `cu_seqlens_q` is **`[1, 4]`**. The budget is unchanged even though the recipients changed.

## Costs and trade-offs

Choosing a larger bucket can increase expected output per step while decreasing output per unit of time. Calibration errors, stale confidence, bucket rounding, and an uneven workload across ranks can change the best choice. The confidence scores estimate accepted drafts; realized acceptance still comes from the verifier in T09. The official fixed-length decode benchmark reports throughput using `1 + nextn` tokens per request per step under full-acceptance accounting. That metric reports a capacity under its counting assumption. [Official counting formula](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L83-L87)

## Read the upstream check

`test_compute_seqlens_q_by_confidence_rates` varies the number of sequences, draft length, total budget, padding, and whether requests map back to a previous confidence row. It checks that device lengths, cumulative lengths, and the pinned host copy match a reference implementation. The final cumulative length must equal `total_q + num_padding`. The assertion on the host copy checks that lengths are available at the event boundary where the CPU needs them. [Allocation differential check](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L119-L174)

[← T09 · Draft and verify tokens](../t09-speculative-decoding/README.md) · [T11 · Fused KV writes and cache layout →](../t11-kernel-layout/README.md)
