English · [简体中文](README.zh.md) · [Course](../README.md)

# T03 · Cache pages

A block table lets a sequence read its KV history in token order while its data occupies scattered pages. The scheduler can grow or free the sequence by changing its ownership of a few blocks.

## The mechanism

Each attention query reuses keys and values derived from earlier tokens. Storing them avoids projecting those tokens again at every step. A page holds a fixed number of cache rows, and each request has a table that maps its logical block numbers to physical block IDs.

DeepInfer allocates device blocks for in-process inference. The runtime turns request metadata into write slots and load segments so attention can find the relevant rows. The global KV cache and the per-request sliding-window attention state have different layouts and lifetimes. The deployment Q&A describes the service-wide KV store and its transport as additional infrastructure. [Public runtime and service boundary](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L44)

## Follow the source

```mermaid
flowchart TD
    A["BlockManager"] --> B["Sequence.cache.block_table"]
    B --> C["slot_mapping"]
    B --> D["BlockLoadPlanBuilder.append_paged_range"]
    C --> E["store_kv_cache"]
    E --> F["kv_cache"]
    D --> H["load_segments"]
    H --> G["load_paged_kv_cache"]
    F --> G
```

The scheduler manages block IDs. Write metadata names one physical slot per input row. Load metadata names ranges to copy from physical blocks into a compact view.

| Step | Symbol and behavior | Pinned source |
| --- | --- | --- |
| Claim or release pages | `BlockManager.allocate_nolock` returns a block table. `free_blocks_nolock` accounts for references before returning pages to the allocator. `Scheduler._append_slot` grows a sequence at a block boundary. | [`csrc/engine/block_manager.hpp:29–92`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/block_manager.hpp#L29-L92)<br>[`csrc/engine/scheduler.hpp:863–878`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L863-L878) |
| Allocate device storage | `CacheEngine.allocate_gpu_cache` allocates the big KV buffer and handles per-sequence state separately. | [`deepinfer/worker/cache_engine.py:866–906`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L866-L906) |
| Translate positions | The V4 metadata builder converts a logical row into a flat slot. `BlockLoadPlanBuilder.append_paged_range` converts logical ranges into block IDs and in-block intervals. | [`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:55–96`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L55-L96)<br>[`csrc/engine/input_metadata/block_load_plan.cpp:23–35`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/block_load_plan.cpp#L23-L35) |
| Write a slot | `store_kv_cache` takes a physical `slot_mapping`. Its reference path encodes each row, scatters the payload and scales, and skips rows whose mapping is `-1`. | [`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:33–57`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L33-L57)<br>[`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:123–192`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L123-L192) |
| Load a range | `load_paged_kv_cache` reads source block IDs, offsets inside each block, and output offsets. | [`deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py:28–53`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py#L28-L53) |

## Trace it by hand

Take a two-row page size and a block table `[5, 2, 7]`. Use a single scalar as each row's teaching payload. At logical position `i`, select `block_table[i // 2]`, then take the offset `i % 2` inside that block.

| Logical position | Payload | Physical block | Offset | Flat slot |
| --- | --- | --- | --- | --- |
| 0 | 10 | 5 | 0 | 10 |
| 1 | 11 | 5 | 1 | 11 |
| 2 | 12 | 2 | 0 | 4 |
| 3 | 13 | 2 | 1 | 5 |
| 4 | 14 | 7 | 0 | 14 |

Reading in logical order yields `[10, 11, 12, 13, 14]`. For position `3` specifically, read block `2` at offset `1` and get `13`. Five live positions occupy six allocated slots, leaving one unused slot at the tail. Finishing this request returns all three pages if no other references pin them.

## Costs and trade-offs

Fixed-size pages avoid reserving one contiguous maximum-length buffer per request. A partly filled tail page uses some extra capacity, and each read or write needs a translation through addressing metadata. Smaller pages reduce tail waste while increasing page bookkeeping and gather or scatter work. Real cache size also depends on compression, storage format, scales, and per-layer reuse.

## Read the upstream check

Read `test_store_cache`. The case table supplies multiple real KV layouts and slots for contiguous or scattered pages, padding, and SWA tail cases. The test applies the runtime write and `store_kv_cache_ref` to matching backing buffers, including an all-`-1` pass for SWA scenarios. It asserts byte-for-byte equality of the backing buffers after each update, including unused slots, padded regions, and guard bytes. [Parameterized write test](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L302-L368)

[← T02 · Prefill and decode](../t02-prefill-decode/README.md) · [T04 · Attention →](../t04-attention/README.md)
