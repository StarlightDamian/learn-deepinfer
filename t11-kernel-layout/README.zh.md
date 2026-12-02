[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T11 · 融合 KV 写入与缓存布局

一个算子就能量化刚生成的 KV 向量，并直接写入注意力稍后读取的缓存页。[T03](../t03-cache-pages/README.zh.md) 的分页机制决定向量**写到哪里**，缓存格式决定**写入哪些字节**。

## 核心机制

取一行 BF16 数值。每一小组数值共用一个*缩放因子*，读取方可以用它把低位宽的存储值还原到原数值的近似量级。位宽和分组大小共同决定占用的字节数。DeepInfer 有三种相关格式。

| 格式 | 每个向量的数值数 | 每组共享一个因子 | 数值 | 因子 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `V41_FORMAT`，FP8 主 KV 或滑动窗口注意力（SWA） | 512 | 32 个数值 | 512 B | 16 B | 528 B |
| `V41_FP4_FORMAT`，FP4 主 KV | 512 | 16 个数值 | 256 B | 32 B | 288 B |
| `FP4_INDEX_KV_FORMAT`，FP4 索引器 K | 128 | 32 个数值 | 64 B | 4 B | 68 B |

主 KV 和 SWA 把每个 token 的数值与缩放因子相邻存放。索引器在每页内分开存放所有数值和所有缩放因子。因此同一个逻辑槽位在两种布局中都能定位到同一个 token，具体字节地址由各自的步长决定。 [格式定义](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L55-L120) · [分页布局](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L252-L275)

## 沿源码走一遍

下面跟踪 SWA prefill 调用。共用写入接口也支持 FP4 格式。主 KV 投影另有一个融合入口 `PackedWkv.forward_store_kv_cache`。 [主 KV 入口](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L543-L556)

```mermaid
flowchart TD
    S["Prefill SWA in V4 attention"] --> W["store_kv_cache"]
    W --> L["resolve_kv_cache_layout"]
    L --> K["store_kv_cache_tl"]
    K --> P["Paged cache values and scales"]
```

| 图中步骤 | DeepInfer 的实际行为 | 官方源码 |
| --- | --- | --- |
| Prefill SWA in V4 attention | 必要时等待尚在进行的 SWA 缓存读取，再把 BF16 数据行、SWA 缓存、写入槽位和可选的上下文并行行映射交给写入接口。 | [`deepinfer/model_executor/models/v4_modules/attn.py:940–955`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L940-L955) |
| `store_kv_cache` → `resolve_kv_cache_layout` | 读取缓存格式，将 BF16 输入排列成多行。`slot_mapping` 中的 `-1` 表示跳过，写入端也可以跳过请求的 SWA 尾部以外的旧行。 | [`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:33–76`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L33-L76) |
| `store_kv_cache_tl` | 按平台选择内核并传入格式、页大小和布局参数。CUDA 实现在同一个内核中计算每组缩放因子、转换数值并写入两类数据。 | [`deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:77–120`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L77-L120)<br>[`deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py:115–185`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L115-L185) |
| Paged cache values and scales | 有效槽位写入第 `slot // block_size` 页、页内偏移 `slot % block_size`。数值视图和缩放因子视图都指向同一块缓存。 | [`deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py:127–136`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L127-L136)<br>[`deepinfer/model_executor/layers/tilelang_ops/cache_common.py:252–275`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L252-L275) |

## 手算一遍

设教学例子中每页有 `4` 个槽位，三行 BF16 数据 `A、B、C` 的 `slot_mapping = [6, -1, 1]`。`A` 的数值和缩放因子写入第 `1` 页、偏移 `2`。`B` 跳过。`C` 写入第 `0` 页、偏移 `1`。第 `0` 页、偏移 `0` 保留原有数据。

现在按公开的 V4.1-Flash-1017 配置和 FP4 主 KV 格式，只计算**逻辑全局主 KV 与索引器 K**。主 KV 和索引器 K 真正存储数据的源层都是 `2、8、14、20`。前三个源层每两个原始 token 存一个向量，第 `20` 层每个原始 token 存一个。配置还列出了八个索引**模块**源层。加载器单独建立模块映射，缺少 `index_k_source_layer_ids` 时，实际存储索引 **K** 的源层沿用主 KV 源层。 [检查点配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json) · [源层映射加载器](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/hugging_face/config.py#L64-L81) · [共享缓存分配](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L369-L410)

| 源层 | 8 个原始 token 对应的存储对数 |
| --- | ---: |
| `2、8、14`，压缩比 `2` | `3 × (8 / 2) = 12` |
| `20`，压缩比 `1` | `8` |
| 合计 | `20` |

每对占 `288 + 68 = 356 B`。预期结果是 `20 × 356 = 7,120 B`，即**每个原始 token `890 B`**。这是考虑整页进位和对齐之前的逻辑均摊值。估算 HBM 还要加上 SWA 与压缩状态、主模型和草稿模型的权重与状态、驻留的 Engram 表，以及通信和计算图工作区。 [独立的状态与 SWA 分配](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L321-L366)

## 收益与代价

FP4 主 KV 每个存储向量比 528 B 的 FP8 格式少用 240 B。如果注意力要从 HBM 读取这些向量，较小的记录就能减少内存系统传送的字节。量化会带来舍入误差和缩放因子处理成本。CUDA 路径把转换和写入合在一起，省去单独的编码输出缓冲区。实际耗时取决于缓存访问量、内存带宽和算子开销。 [按组转换的参考实现](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cache_common.py#L278-L301) · [CUDA 融合路径](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py#L115-L185)

## 对照官方验证

`store_kv_cache_ref` 先用 PyTorch 编码 BF16 数据行，再把数值和缩放因子按槽位分别写入带类型的缓存视图。`test_store_cache` 准备两份初始内容相同的底层缓冲区，包括两端各 512 B 的保护区，再将相同的逻辑数据行分别交给参考实现和优化算子。用例覆盖分页输入、填充槽位和 SWA 尾部，也检查上下文并行的行顺序。每次更新后，测试都逐字节比较两份**完整**缓冲区，包括保护区和未写入的槽位。这既核对写入值，也核对本应保持原状的区域。 [参考写入](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L159-L187) · [逐字节比较](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L317-L368)

[← T10 · 把验证预算用在最可能通过的前缀](../t10-verification-budget/README.zh.md) · [T12 · 确定性推理 →](../t12-determinism/README.zh.md)
