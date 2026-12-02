English · [简体中文](README.zh.md) · [Course](../README.md)

# T04 · Attention

Attention scores the query against the keys it can see, then uses the scores to mix values. DeepInfer's V4.1 path organizes those keys into a local sliding window and, for layers with global attention, a separate history that can be compressed and sparsely selected.

## The mechanism

A query is what the current position is looking for. A key describes a candidate position, and the corresponding value is the information that position can contribute. Compute query–key dot products, scale each by `1 / sqrt(d)`, and take a softmax over the visible candidates. The output is a weighted sum of their values. The causal rule makes future positions invisible.

DeepSeek-V2 introduced Multi-head Latent Attention (MLA), storing a low-rank latent representation of keys and values plus a positional key component. In the pinned V4.1 runtime, the attention path combines sliding-window attention (SWA), selected global history where configured, and paged low-bit storage. `FlashMLA` is a kernel library used by this path. The stored representation and selection rules come from V4.1's model and cache configuration. [DeepSeek-V2 report](https://arxiv.org/abs/2405.04434v5) · [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969v1)

## Follow the source

```mermaid
flowchart TD
    A["V4Attention.forward"] --> B["InputMetadataV4.compute_attn_info"]
    B --> C["_compute_kv_ca_index"]
    C -->|"local index"| D["MQA.forward"]
    C -->|"shared indices"| E["CrossLayerRuntime"]
    D --> F{"input_metadata.is_prompt"}
    E --> F
    C -->|"other layouts"| F
    F -->|"prefill"| G["V4Attention._prefill_attention"]
    F -->|"decode"| H["V4Attention._decode_attention"]
    G --> I["prefill_attn_varlen_sparse"]
    H --> J["decode_mla_mqa_sparse"]
```

On the sparse local-index path, `MQA` chooses global positions using index scores. Other layers can reuse selection from a source layer. Prefill then works from gathered KV and an index list. Decode can read its selected positions straight from device caches.

| Step | Symbol and behavior | Pinned source |
| --- | --- | --- |
| Prepare attention | `V4Attention.forward` expands request metadata for the current window and cache layout before building projections. `_compute_kv_ca_index` produces or retrieves the selected global positions. | [`deepinfer/model_executor/models/v4_modules/attn.py:813–840`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L813-L840)<br>[`deepinfer/model_executor/models/v4_modules/attn.py:558–622`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L558-L622) |
| Select positions | `MQA._topk_prefill` scores candidates in chunks and chooses valid indices. `MQA._topk_decode` prepares paged index metadata to score eligible cache entries. | [`deepinfer/model_executor/models/v4_modules/index_attn.py:324–373`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/index_attn.py#L324-L373)<br>[`deepinfer/model_executor/models/v4_modules/index_attn.py:453–511`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/index_attn.py#L453-L511) |
| Attend during prefill | `_prefill_attention` assembles SWA and global indices when both are present and calls `prefill_attn_varlen_sparse` with gathered rows. | [`deepinfer/model_executor/models/v4_modules/attn.py:647–685`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L647-L685) |
| Attend during decode | `_decode_attention` passes the relevant blocks and index lists for the SWA and global caches to `decode_mla_mqa_sparse`. | [`deepinfer/model_executor/models/v4_modules/attn.py:687–729`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L687-L729) |

## Trace it by hand

Use one scalar head with `d = 1` and query `q = 1` at each illustrated position. Give positions `0, 1, 2` keys `[0, ln(2), ln(4)]` and values `[2, 4, 8]`. Exponentiating the scores gives unnormalized weights `[1, 2, 4]`.

| Query and visible positions | Weighted sum | Expected output |
| --- | --- | --- |
| Position 1, causal positions `[0, 1]` | `(1 × 2 + 2 × 4) / (1 + 2)` | `10 / 3` |
| Position 2, full causal positions `[0, 1, 2]` | `(1 × 2 + 2 × 4 + 4 × 8) / (1 + 2 + 4)` | `6` |
| Position 2, global pick `[0]` and local window `[2]` | `(1 × 2 + 4 × 8) / (1 + 4)` | `34 / 5` |

You can get the second row after prefill by caching rows `0` and `1`, then appending row `2` during decode. The third row illustrates selective attention with a fixed choice of indices. V4.1 computes that choice with an indexer and packs vectors in device storage.

## Costs and trade-offs

Over a history of `T` positions, dense attention does `T` score evaluations per query. Selecting `K` entries reduces the main attention step to `K` score evaluations. It pays for selection, metadata, and irregular reads. Here the answer shifts from `6` to `34 / 5` when position `1` is left out. Long contexts and useful selection make the extra work worthwhile when they reduce costly KV traffic enough.

## Read the upstream check

Compare the two backend input contracts. In `prefill_attn_varlen_sparse`, follow the gathered `kv_a_with_mqa` and `index_topk`. In `decode_mla_mqa_sparse`, follow the paged `uint8` cache and `indices_in_kvcache`, plus an optional second cache and its index list. Verify in the call sites above that both receive `self.softmax_scale`. This static check identifies the shared attention operation and the change in KV layout. [Attention backend](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L25-L113)

[← T03 · Cache pages](../t03-cache-pages/README.md) · [T05 · Cross-layer cache →](../t05-cross-layer-cache/README.md)
