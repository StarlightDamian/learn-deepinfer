[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T09 · Draft and verify tokens

Speculative decoding lets one target-model pass confirm several consecutive tokens. A drafter proposes a block, and the target sampling rule decides how much of its prefix to commit.

## The mechanism

Autoregressive generation waits for one token before choosing the next. Speculative decoding gives the target model several candidate tokens in advance so one pass can compute the needed target distributions along that proposed path. Verification proceeds in order. A rejection breaks the proposed context, so the committed output is the accepted prefix plus a replacement at the first rejection. If all proposed tokens pass, the target adds one fresh token after the draft.

DeepSeek‑V4.1‑Flash uses DSpark. Inside DeepInfer the drafter is named `DFlash` and related buffers retain the `MTP` name. The drafter prepares a block of hidden states in parallel. When its Markov head is enabled, sampling the next draft position can depend on the preceding sampled ID. The drafts and their log probabilities are stored for the next verification round. A confidence head, when used, predicts acceptance for the scheduler in T10. The target sampler makes the actual accept-or-reject decision. [DSpark paper](https://arxiv.org/html/2607.05147v1#S3)

## Follow the source

In successive decode iterations, the target verifies work already stored in the pool. The committed target token then anchors the next draft.

```mermaid
flowchart TD
    A["MTPInfoPool from step N-1"] --> B["TargetSampling.sample"]
    C["Target logits at step N"] --> B
    B --> D["process_sampling"]
    D --> E["get_accept_result"]
    E --> F["finalize_sampling"]
    F --> G["DFlash.decode_forward"]
    G --> H["MTPInfoPool for step N+1"]
```

| Diagram step | Runtime behavior | Official source |
| --- | --- | --- |
| `Sampler.forward` | Runs target sampling before drafting. On decode it passes the verified context into `DFlash.decode_forward` and returns the new draft state to the worker. | [`deepinfer/model_executor/layers/sampler.py:25–83`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler.py#L25-L83) |
| `TargetSampling.sample` → `process_sampling` | Reads the previous draft IDs and log probabilities, applies the target's sampling settings, and obtains a candidate token and a raw acceptance decision per verification row. | [`deepinfer/model_executor/layers/target_sampling.py:469–512`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L469-L512)<br>[`deepinfer/model_executor/layers/sampler_utils.py:122–196`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler_utils.py#L122-L196) |
| `get_accept_result` → `finalize_sampling` | Keeps only the contiguous accepted prefix and one final row per request. It can also honor forced token overrides supplied by the caller. | [`deepinfer/model_executor/layers/target_sampling.py:524–551`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L524-L551)<br>[`deepinfer/model_executor/layers/tilelang_ops/sampler.py:138–171`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L138-L171)<br>[`deepinfer/model_executor/layers/target_sampling.py:595–605`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L595-L605) |
| `DFlash.decode_forward` | Replays a graph or calls `run_drafts`. The draft sampler can apply the Markov and confidence heads, then writes the sampled IDs and log probabilities into `MTPInfoPool`. | [`deepinfer/model_executor/models/mtp/dflash.py:354–404`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L354-L404)<br>[`deepinfer/model_executor/models/mtp/dflash.py:238–277`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L238-L277)<br>[`deepinfer/model_executor/models/mtp/dflash.py:287–352`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L287-L352) |

## Trace it by hand

Use the textbook rejection rule at one position. For token `x` drawn from the draft distribution `q`, accept it with probability `min(1, p(x)/q(x))`, where `p` is the target distribution. On rejection, draw from the normalized positive residual `max(p − q, 0)`. For any token, accepted proposal mass is `min(p, q)` and the residual supplies the missing target mass. [Speculative decoding paper](https://arxiv.org/abs/2211.17192v2)

| Distribution | A | B | C |
| --- | ---: | ---: | ---: |
| Target `p` | `0.20` | `0.50` | `0.30` |
| Draft `q` | `0.50` | `0.25` | `0.25` |
| Positive residual | `0` | `0.25` | `0.05` |

For a proposed `A`, acceptance probability is `0.20/0.50 = 0.40`. A random draw of `0.70` rejects `A`. The residual then selects `B` with probability `5/6` and `C` with `1/6`.

Now propose `[D1, A, D3]`. Suppose `D1` is accepted, the `A` row rejects and draws `B`, and the raw decision at `D3` happens to accept. The committed output is **`[D1, B]`**. One of the three verified drafts survives the prefix cutoff. `D3` was verified on a context containing `A`, which differs from the committed context.

## Costs and trade-offs

In exact arithmetic, the textbook rule preserves the configured target distribution when the verifier uses the matching proposal distribution and applies the prefix rule. With a point-mass target the rule reduces to matching the selected target token. With a stochastic target, distributional equivalence allows different token traces for particular random draws. The implementation executes a fixed-point rejection calculation and supports vocabulary remapping for forced top-k and caller-provided token overrides. Report the sampling settings when comparing any results. [Fixed-point rejection reference](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L212-L257)

The drafter, extra target rows, and draft cache add work. Longer accepted prefixes can amortize one target pass over more committed tokens. The payoff depends on how early proposals fail and on the target's compute and memory bottlenecks. Count committed tokens separately from verification rows.

## Read the upstream check

`test_get_accept_result` builds batches with variable request lengths, non-identity draft-pool indices, and optional forced tokens and confidence. It checks that candidate IDs, accepted-prefix masks, and final-row masks agree with the PyTorch reference. The padded rows use token ID `-1` and stay clear in both masks. This exercises the transition from individual decisions to emitted prefixes. [Prefix differential check](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L544-L613)

[← T08 · Overlap consecutive inference steps](../t08-async-scheduling/README.md) · [T10 · Spend verification on likely prefixes →](../t10-verification-budget/README.md)
