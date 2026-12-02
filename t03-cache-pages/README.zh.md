[English](README.md) · 简体中文 · [课程目录](../README.zh.md)

# T03 · 分页缓存

块表让一条序列按 token 顺序读取 KV 历史，即使数据散布在不同的物理页里。序列增长或结束时，调度器只需增减它持有的块。

## 核心机制

每个注意力查询都会复用之前 token 产生的键和值。把它们存下来，就能省去每步对旧 token 的重复投影。一个页可以存固定数量的缓存行，每个请求用一张块表，把逻辑块号映射到物理块 ID。

DeepInfer 为进程内推理分配设备块。运行时将请求元数据转换成写入槽位和读取区间，让注意力找到需要的行。全局 KV 缓存和每个请求的滑动窗口注意力状态有各自的布局和生命周期。部署 Q&A 另外描述了线上服务的 KV 存储系统和传输设施。 [公开引擎与服务边界](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L44)

## 沿源码走一遍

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

调度器管理块 ID。写入元数据为每行输入指定一个物理槽位。读取元数据指定从哪些物理块复制哪些区间，拼成紧凑视图。

| 步骤 | 符号与行为 | 固定版本源码 |
| --- | --- | --- |
| 分配或归还块 | `BlockManager.allocate_nolock` 返回块表。`free_blocks_nolock` 根据引用计数把页归还给分配器。`Scheduler._append_slot` 在序列跨过块边界时增配块。 | [`csrc/engine/block_manager.hpp:29–92`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/block_manager.hpp#L29-L92)<br>[`csrc/engine/scheduler.hpp:863–878`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L863-L878) |
| 分配设备存储 | `CacheEngine.allocate_gpu_cache` 申请大块 KV 缓冲，并单独处理每条序列的状态。 | [`deepinfer/worker/cache_engine.py:866–906`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L866-L906) |
| 转换位置 | V4 元数据构造器将逻辑行换算成展平的槽位。`BlockLoadPlanBuilder.append_paged_range` 将逻辑范围拆成物理块 ID 和块内区间。 | [`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:55–96`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L55-L96)<br>[`csrc/engine/input_metadata/block_load_plan.cpp:23–35`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/input_metadata/block_load_plan.cpp#L23-L35) |
| 写入槽位 | `store_kv_cache` 接收物理 `slot_mapping`。参考实现编码每一行，将数据和缩放因子散写到槽位，遇到映射值为 `-1` 的行就跳过写入。 | [`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:33–57`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L33-L57)<br>[`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:123–192`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L123-L192) |
| 读取区间 | `load_paged_kv_cache` 读取源块 ID、块内偏移和输出偏移。 | [`deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py:28–53`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py#L28-L53) |

## 手算一遍

设每页两行，块表为 `[5, 2, 7]`。示例用一个标量代替每行的 KV 数据。对逻辑位置 `i`，先查 `block_table[i // 2]`，再取这个块内偏移 `i % 2`。

| 逻辑位置 | 数据 | 物理块 | 块内偏移 | 展平槽位 |
| --- | --- | --- | --- | --- |
| 0 | 10 | 5 | 0 | 10 |
| 1 | 11 | 5 | 1 | 11 |
| 2 | 12 | 2 | 0 | 4 |
| 3 | 13 | 2 | 1 | 5 |
| 4 | 14 | 7 | 0 | 14 |

按逻辑顺序读回的结果是 `[10, 11, 12, 13, 14]`。位置 `3` 对应物理块 `2`、块内偏移 `1`，读到 `13`。五个有效位置占用六个已分配槽位，最后还有一个空槽。如果没有其他引用锁定这些页，请求结束后会归还全部三页。

## 收益与代价

固定大小的页让每个请求按需分配，省去按最大长度预留连续缓冲。尾页未填满时会占用额外容量，每次读写也都要经过地址映射。更小的页减少尾部浪费，同时增加页管理和收集或散写的工作。真实缓存占用还取决于压缩、存储格式、缩放因子和跨层共享。

## 对照官方验证

阅读 `test_store_cache`。用例表给出多个真实 KV 格式，并覆盖连续页、离散页、填充和 SWA 尾部等场景。测试对内容相同的底层缓冲分别执行运行时写入和 `store_kv_cache_ref`，SWA 场景还包含所有映射值都为 `-1` 的一轮。每轮更新后，测试断言整个底层缓冲逐字节相等，覆盖未使用槽位、填充区和保护字节。 [参数化写入测试](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L302-L368)

[← T02 · Prefill 与 Decode](../t02-prefill-decode/README.zh.md) · [T04 · 注意力 →](../t04-attention/README.zh.md)
