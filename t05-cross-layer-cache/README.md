English · [简体中文](README.zh.md) · [Course](../README.md)

# T05 · Cross-layer cache

V4.1 can let multiple layers share global KV pages while keeping local sliding-window state specific to each layer. Its compact prefill path also lets decoder queries work on a suffix while selected source layers still build global KV from full-length hidden states.

## The mechanism

Cross-layer sharing assigns each layer a source for main KV and, separately, a source for index keys. Layers can also reuse selection results. A source owns the cache rows. A reader aliases the source's storage. Sliding-window attention (SWA) keeps its own per-layer state for recent positions.

The causal encoder–decoder design creates a boundary between the full prompt path and the decoder path. In compact prefill, the decoder receives a metadata view of the retained suffix for its queries. At the boundary, DeepInfer preserves the full hidden states and metadata required by source layers that update main or index KV. The official V4.1 setting uses a 140-token retained suffix in compact mode, sized to cover the SWA window and the maximum backtracking length. [Model design](https://arxiv.org/abs/2609.19969v1) · [Runtime setting](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L23-L26)

## Follow the source

```mermaid
flowchart TD
    A["SharedLayerTopology"] --> B["KVCacheManager.process"]
    B --> C["ca_cache, ica_cache"]
    D["DeepseekModel.forward"] --> E["CrossLayerRuntime"]
    D --> F["get_consumer_view"]
    F --> G["compact_yoco_boundary"]
    G --> H["V4Attention.forward"]
    E --> H
    H --> I["_store_yoco_full_kv"]
    I --> C
    C --> J["_prefill_attention"]
    H --> J
```

The topology decides storage ownership. The model creates `CrossLayerRuntime` for the current forward pass and carries both the compact query view and the data needed for the full-history cache path.

| Step | Symbol and behavior | Pinned source |
| --- | --- | --- |
| Assign source layers | `SharedLayerTopology` resolves maps for main KV, index keys, selected indices, and candidate blocks. | [`deepinfer/model_executor/models/v4_modules/cross_layer.py:12–106`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L106) |
| Alias device cache views | `KVCacheManager.process` resolves index-key and main KV ownership separately. A reader points to the source's storage. | [`deepinfer/worker/cache_engine.py:321–366`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L321-L366)<br>[`deepinfer/worker/cache_engine.py:369–421`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L369-L421) |
| Split the metadata at the decoder boundary | `DeepseekModel.forward` switches to `get_consumer_view` for compact prefill and saves the full metadata. The decoder layer uses `compact_yoco_boundary` to prepare the compact side while preserving full hidden states. | [`deepinfer/model_executor/models/deepseek.py:196–246`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/deepseek.py#L196-L246)<br>[`deepinfer/model_executor/models/decoder_layer.py:128–162`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/decoder_layer.py#L128-L162) |
| Write the history for compact queries | `V4Attention._store_yoco_full_kv` uses full hidden rows and metadata for the main or index KV that this layer owns. The compact query path computes its attention selections from this state. | [`deepinfer/model_executor/models/v4_modules/attn.py:731–782`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782)<br>[`deepinfer/model_executor/models/v4_modules/attn.py:813–840`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L813-L840) |

## Trace it by hand

Give a teaching model four layers and a prompt of eight tokens, numbered `0` through `7`. Let the main-KV source map be `[0, 0, 2, 2]`. For easy counting, each source stores one global row per input token.

| Work or storage | Without sharing or compaction | With this map and suffix |
| --- | --- | --- |
| Global KV rows | `4 × 8 = 32` | `2 × 8 = 16`, owned by layers `0` and `2` |
| Attention query rows | `4 × 8 = 32` | `8 + 8 + 3 + 3 = 22` |

For the second row, put the decoder boundary at layer `2`. Use a sliding window of two, a backtracking budget of one, and a three-token retained suffix `[5, 6, 7]`. Layers `2` and `3` issue three queries each. Layer `2` still supplies global KV for all eight input positions in this trace. The query count describes attention rows, while the storage count describes global rows. V4.1 adds compression and separate SWA state.

## Costs and trade-offs

Sharing makes the number of source layers, cache dtypes, and compression ratios matter more than the raw layer count for global KV size. It ties readers to the source layer's layout and lifetime. Compact prefill reduces decoder query work and makes bounded local-state replay possible. More retained history costs more work. A shorter suffix can lose older information propagated by a stack of local windows, so the configured bound carries a model-quality trade-off.

## Read the upstream check

Read `test_yoco_boundary_compact` for a six-token example with two context-parallel ranks and mocked collectives. When keeping `[4, 5]`, one rank contributes the suffix. The test asserts that the valid compact rows are `50.0` on rank `0` and `60.0` on rank `1` for the corresponding cases. The official YoCo verification also compares mask and compact modes with the same truncation settings. Its L1 check compares metadata such as visible key ranges and write slots. Its L2 check compares log probabilities and top-k along a fixed token trajectory. That comparison answers whether two ways of applying the same suffix bound agree. Accuracy against full-context replay is a separate comparison. [Boundary test](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/unit/test_yoco_boundary.py#L26-L88) · [YoCo verification](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/yoco/README.md#L3-L30)

[← T04 · Attention](../t04-attention/README.md) · [T06 · Route tokens to experts →](../t06-moe/README.md)
