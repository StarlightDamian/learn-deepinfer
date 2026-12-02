[English](README.md) · [简体中文](README.zh.md) · [Course](../README.md)

# T11 · Fused KV writes and cache layout

One kernel can quantize a fresh KV vector and write it straight into the page where attention will find it. The idea from [T03](../t03-cache-pages/README.md) still decides **where** the vector lands. The format decides **what** bytes go there.

## The mechanism

Take a row of BF16 values. A small group of values shares a *scale*, a number that lets the reader recover the approximate original magnitudes from narrow stored values. The bit width and the group size both affect the byte count. DeepInfer has three relevant formats.

| Format | Values per vector | One scale per | Stored values | Scales | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `V41_FORMAT`, FP8 main or sliding-window attention (SWA) | 512 | 32 values | 512 B | 16 B | 528 B |
| `V41_FP4_FORMAT`, FP4 main KV | 512 | 16 values | 256 B | 32 B | 288 B |
| `FP4_INDEX_KV_FORMAT`, FP4 indexer K | 128 | 32 values | 64 B | 4 B | 68 B |

Main and SWA cache records keep each token's values next to its scales. The indexer cache uses one value region and one scale region per page. A logical slot can therefore identify the same token in both layouts while the byte addresses follow different strides. [Format definitions](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L55-L120) · [Page layout](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L252-L275)

## Follow the source

This path follows the SWA prefill call. The shared writer also supports FP4 formats. The main KV projection has a separate fused entry, `PackedWkv.forward_store_kv_cache`. [Main KV entry](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L543-L556)

```mermaid
flowchart TD
    S["Prefill SWA in V4 attention"] --> W["store_kv_cache"]
    W --> L["resolve_kv_cache_layout"]
    L --> K["store_kv_cache_tl"]
    K --> P["Paged cache values and scales"]
```

| Diagram step | What DeepInfer does | Official source |
| --- | --- | --- |
| Prefill SWA in V4 attention | Wait for the in-flight SWA cache read when needed. Pass the BF16 rows, SWA cache, write slots, and optional context-parallel row mapping to the store. | [`deepinfer/model_executor/models/v4_modules/attn.py:940–955`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L940-L955) |
| `store_kv_cache` → `resolve_kv_cache_layout` | Read the cache format and arrange the BF16 input as rows. The `slot_mapping` contract skips `-1` and may skip older rows outside a request's SWA tail. | [`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:33–76`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L33-L76) |
| `store_kv_cache_tl` | Dispatch the platform kernel and pass the format, block size, and layout parameters. The CUDA implementation computes a per-group scale, casts the values, and writes both arrays in one kernel. | [`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:77–120`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L77-L120)<br>[`deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py:115–185`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L115-L185) |
| Paged cache values and scales | Write a valid slot at page `slot // block_size` and in-page offset `slot % block_size`. The matching value and scale views refer to the same backing cache. | [`deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py:127–136`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L127-L136)<br>[`deepinfer/model_executor/layers/tilelang_ops/cache_common.py:252–275`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L252-L275) |

## Trace it by hand

Take a teaching page size of `4` slots and three BF16 rows `A, B, C`. Give them `slot_mapping = [6, -1, 1]`. Row `A` writes values and scales to page `1`, offset `2`. Row `B` writes nothing. Row `C` writes to page `0`, offset `1`. Page `0`, offset `0` retains its previous data.

Now count the **logical global main KV and indexer K**, using the public V4.1-Flash-1017 configuration with FP4 main KV. The model assigns both stored KV and stored indexer K to source layers `2, 8, 14, 20`. The first three sources store one vector per two original tokens. Layer `20` stores one per original token. The config also lists eight index **module** sources. The loader builds their map separately and defaults the stored index **K** sources to the main KV sources when `index_k_source_layer_ids` is absent. [Checkpoint configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json) · [Source map loader](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/hugging_face/config.py#L64-L81) · [Shared cache allocation](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L369-L410)

| Source layers | Stored pairs for 8 original tokens |
| --- | ---: |
| `2, 8, 14` with ratio `2` | `3 × (8 / 2) = 12` |
| `20` with ratio `1` | `8` |
| Total | `20` |

Each pair is `288 + 68 = 356 B`. The expected count is `20 × 356 = 7,120 B`, or **`890 B` per original token**. This is a logical average before page rounding and alignment. An HBM budget also needs SWA and compression state, model and draft weights and state, resident Engram tables, and communication and graph workspace. [Separate state and SWA allocation](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L321-L366)

## Costs and trade-offs

FP4 main KV uses 240 fewer bytes per stored vector than the 528 B FP8 format. If attention reads those vectors from HBM, smaller records reduce the bytes the memory system has to deliver. Quantization adds rounding error and scale handling, while fusing the cast with the write removes the need for a separate encoded output buffer on this CUDA path. Wall-clock gains depend on cache traffic, memory bandwidth, and the cost of the chosen kernels. [Per-group reference cast](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L278-L301) · [Fused CUDA path](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L115-L185)

## Read the upstream check

`store_kv_cache_ref` first encodes the BF16 rows in PyTorch, then scatters the values and scales into typed cache views. In `test_store_cache`, start with two equally initialized backing buffers, including 512 B of guard bytes on each side. Feed identical logical rows through the reference and optimized writer. The cases exercise paged inputs, padding slots, and SWA tails, including context-parallel row order. After each update, the test compares both **entire** buffers byte for byte, including the guards and untouched slots. That assertion checks both written contents and every region that should stay intact. [Reference store](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L159-L187) · [Byte-for-byte comparison](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L317-L368)

[← T10 · Spend verification on likely prefixes](../t10-verification-budget/README.md) · [T12 · Deterministic inference →](../t12-determinism/README.md)
