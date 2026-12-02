[English](README.md) · 简体中文 · [课程目录](../README.zh.md)

# T05 · 跨层缓存

V4.1 允许多层共用全局 KV 页，同时让局部滑动窗口状态按层独立保存。紧凑 prefill 还允许解码器只对后缀发出查询，并让承担全局 KV 更新的源层继续使用全长隐藏状态。

## 核心机制

跨层共享为每层指定主 KV 源层，还独立指定索引键源层。有的层也会复用前面选出的位置。源层持有缓存行，读取层直接引用源层的存储。滑动窗口注意力（SWA）则按层保存最近位置的状态。

因果编码器–解码器设计在完整提示词路径和解码器路径之间划出一个边界。启用紧凑 prefill 时，解码器的查询使用保留后缀的元数据视图。DeepInfer 在边界保留完整的隐藏状态和元数据，供需要更新主 KV 或索引 KV 的源层使用。V4.1 官方的紧凑模式配置保留 140 个后缀 token，覆盖 SWA 窗口和最大回退长度。 [模型设计](https://arxiv.org/abs/2609.19969v1) · [运行时配置](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L23-L26)

## 沿源码走一遍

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

共享拓扑决定存储归属。模型为当次前向建立 `CrossLayerRuntime`，同时保留紧凑查询视图与全长缓存更新所需的数据。

| 步骤 | 符号与行为 | 固定版本源码 |
| --- | --- | --- |
| 分配源层 | `SharedLayerTopology` 分别解析主 KV、索引键、选中位置和候选块的映射。 | [`deepinfer/model_executor/models/v4_modules/cross_layer.py:12–106`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/cross_layer.py#L12-L106) |
| 共用设备缓存视图 | `KVCacheManager.process` 分别解析索引键和主 KV 的归属，读取层直接引用源层的存储。 | [`deepinfer/worker/cache_engine.py:321–366`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L321-L366)<br>[`deepinfer/worker/cache_engine.py:369–421`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L369-L421) |
| 在解码器边界拆分元数据 | `DeepseekModel.forward` 在紧凑 prefill 时改用 `get_consumer_view`，并保存完整元数据。解码器层通过 `compact_yoco_boundary` 准备紧凑输入，同时保留全长隐藏状态。 | [`deepinfer/model_executor/models/deepseek.py:196–246`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/deepseek.py#L196-L246)<br>[`deepinfer/model_executor/models/decoder_layer.py:128–162`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/decoder_layer.py#L128-L162) |
| 为紧凑查询写入历史 | `V4Attention._store_yoco_full_kv` 使用全长隐藏行和元数据，更新本层持有的主 KV 或索引 KV。紧凑查询路径再根据这些数据选取注意力位置。 | [`deepinfer/model_executor/models/v4_modules/attn.py:731–782`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L731-L782)<br>[`deepinfer/model_executor/models/v4_modules/attn.py:813–840`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L813-L840) |

## 手算一遍

给教学模型四层和八个提示词 token，位置编号从 `0` 到 `7`。主 KV 的源层映射设为 `[0, 0, 2, 2]`。为方便计数，各源层每个输入 token 存一行全局 KV。

| 计算量或存储量 | 各层独立存储并查询全长 | 采用示例映射和后缀 |
| --- | --- | --- |
| 全局 KV 行数 | `4 × 8 = 32` | `2 × 8 = 16`，第 `0` 和 `2` 层持有 |
| 注意力查询行数 | `4 × 8 = 32` | `8 + 8 + 3 + 3 = 22` |

算第二行时，把解码器边界设在第 `2` 层，滑动窗口设为二，回退预算设为一，保留三 token 后缀 `[5, 6, 7]`。第 `2` 和 `3` 层各发出三个查询。此例中，第 `2` 层仍为全部八个输入位置提供全局 KV。查询行数只计注意力查询，存储行数只计全局 KV。V4.1 还使用压缩和独立的 SWA 状态。

## 收益与代价

共享后，全局 KV 的大小主要取决于源层数量、缓存数据类型和压缩比例。读取层同时依赖源层的存储布局和生命周期。紧凑 prefill 减少解码器的查询工作量，也能对局部状态做有界重放。保留更多历史需要更多计算。缩短后缀可能丢失多层局部窗口逐步传递的较早信息，因此保留长度也影响模型质量。

## 对照官方验证

阅读 `test_yoco_boundary_compact`。用例有六个 token、两个上下文并行 rank，并用模拟的集合通信。保留 `[4, 5]` 时，由一个 rank 提供后缀。对应的两个用例分别断言 rank `0` 的有效行等于 `50.0`，rank `1` 的有效行等于 `60.0`。官方 YoCo 验证还比较相同截断设置下的 mask 和 compact 模式。L1 核对可见键范围和写入槽位等元数据。L2 沿固定的 token 轨迹比较对数概率及 top-k。该对照检验两种应用同一后缀限制的方式是否一致。与全上下文重放的精度差异需要独立对照。 [边界测试](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/unit/test_yoco_boundary.py#L26-L88) · [YoCo 验证](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/yoco/README.md#L3-L30)

[← T04 · 注意力](../t04-attention/README.zh.md) · [T06 · 把 token 路由到专家 →](../t06-moe/README.zh.md)
