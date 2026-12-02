[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T12 · Deterministic inference

A request can reproduce its output when the model computes the same sampling scores and the sampler uses the same random stream. DeepInfer controls those inputs through separate parts of the engine.

## The mechanism

A batch is a group of requests that share an execution step. Repacking the group can change the kernels or the order in which floating-point partial sums are added. Rounded sums depend on their order. A tiny score difference can change which candidate survives top-p filtering or which side of a sampling threshold it lands on. DeepInfer exposes the batch-invariant model path through `DEEPINFER_BATCH_INVARIANT=1`. For example, V4.1 attention checks that flag when deciding whether a dense packed-KV path in a dedicated PROMPT engine can use a particular fusion. [Batch invariance configuration](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L23-L29) · [Attention fusion selection](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L88-L99)

The sampler uses a seed for each **sequence** and a sample position for each **draw**. A request can move to a different batch row while preserving its seed and position. The pinned README specifies fixed `SamplingParams.seq_seed`, `DEEPINFER_BATCH_INVARIANT=1`, and `DEEPINFER_ENABLE_MTP_VARLEN=0` for deterministic sampling. Hold the input token IDs and other sampling parameters fixed when applying that contract. [Deterministic sampling configuration](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L26-L28)

## Follow the source

```mermaid
flowchart TD
    S["SamplingParams.seq_seed"] --> P["prepare_sampler_inputs"]
    P --> T["TargetSampling.sample"]
    H["Target model logits"] --> T
    T --> F["process_sampling and fused_sample"]
    F --> O["Candidates and log probabilities"]
    O --> R["Selected token and reported scores"]
    G["golden_output when supplied"] -.-> R
```

| Diagram step | What DeepInfer does | Official source |
| --- | --- | --- |
| `SamplingParams.seq_seed` | Store a caller-supplied seed in its unsigned 64-bit representation. An omitted seed is chosen randomly when the parameters are constructed. | [`deepinfer/sampling_params.py:45–92`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/sampling_params.py#L45-L92) |
| `prepare_sampler_inputs` | Copy the sequence's seed and filtering parameters into sampler input, then calculate positions from sequence lengths. | [`csrc/engine/prepare_sample.cpp:36–43`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L36-L43)<br>[`csrc/engine/prepare_sample.cpp:155–168`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L155-L168)<br>[`csrc/engine/prepare_sample.cpp:199–214`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L199-L214) |
| `TargetSampling.sample` → `process_sampling` → `fused_sample` | Process model logits with temperature and vocabulary filters, then pass per-row seeds and positions to the backend kernel. The ordinary CUDA draw uses the seed and a stream coordinate of `3 × sample_position`. | [`deepinfer/model_executor/layers/target_sampling.py:469–512`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L469-L512)<br>[`deepinfer/model_executor/layers/tilelang_ops/fused_sample.py:75–125`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/fused_sample.py#L75-L125)<br>[`deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py:252–261`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L252-L261)<br>[`deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py:472–485`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L472-L485) |
| Selected token and reported scores | Look up the selected token's log probability and the top candidates. When golden tokens are provided, ordinary sampling can replace the candidate with the forced token. The speculative branch passes the golden tokens into verification. | [`deepinfer/model_executor/layers/target_sampling.py:524–584`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L524-L584) |

## Trace it by hand

First isolate the ordinary CUDA target draw. Suppose request `A` has `seq_seed = 7`, `seqlen_k = 4` and `seqlen_q = 1` in a decode step. With the default RNG namespace and no extra position offset, the input position is `4 - 1 + 1 = 4` and the draw uses seed `7` at stream coordinate `3 × 4 = 12`. Running `A` alone or moving it to the second row beside `B` gives the same coordinate. With the same processed scores, both draws select the same token. At the next position `5`, the coordinate becomes `15`.

Now isolate forced replay. A batched run returns token `5` at some position with reported log probability `log(1/4)`. Feed token `5` into the single-request replay as the golden token at that position. If the single-request path reports `log(1/8)`, the token ID matches and the equality check still fails because `log(1/4) ≠ log(1/8)`. The expected failure identifies different scores along the same observed token path. [Forced replay assertion](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_batch_invariant.py#L99-L105)

## Costs and trade-offs

Batch invariance makes a regression repeatable when neighboring requests change. Kernel selection becomes more constrained, as the V4.1 attention condition shows. The documented deterministic sampling setup also fixes the variable-length verification setting, which changes the scheduling choices from [T10](../t10-verification-budget/README.md). Treat device backend, checkpoint, kernel build and sampling policy as part of the reproducibility setup. The upstream offline regression records score baselines by platform, workload and DP rank. [Configurable attention fusion](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L88-L99) · [Offline regression baselines](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L15-L26)

## Read the upstream check

**Model-level forced replay.** `test_batch_invariant` supplies 64 generated prompts per DP rank, with temperature `1.0`, top-p `0.7` and up to `50` new tokens. It first generates a batch, then runs each prompt alone with the corresponding batch output supplied as `golden_token_ids`. It requires exact equality of token IDs, token log probabilities, top token IDs and top log probabilities. The test's `random.seed(dp_rank)` is used to create its prompt inputs. The model assertion checks scores under a shared output history. [Compared fields](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_batch_invariant.py#L32-L46) · [Inputs and forced replay](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_batch_invariant.py#L52-L105)

**Sampler-level seeded draws.** `test_random_sampling` passes probability rows, seeds and positions directly to the sampler. It checks that a repeat matches, that a row permutation produces the same permutation of sampled IDs, and that split or single-row calls match the corresponding batched outputs. These cases exercise the sampler with fixed probabilities and compare independently selected tokens. [Seeded sampling assertions](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L312-L347)

[← T11 · Fused KV writes and cache layout](../t11-kernel-layout/README.md) · [T13 · Hardware backends and the service boundary →](../t13-hardware-boundary/README.md)
