[English](README.md) · 简体中文 · [课程目录](../README.zh.md)

# T04 · 注意力

注意力给查询可见的键打分，再按分数混合这些位置的值。在 DeepInfer 的 V4.1 路径中，局部位置来自滑动窗口。配置了全局注意力的层还会读取另一段可压缩、可稀疏选取的历史。

## 核心机制

查询表示当前位置在找什么。键描述某个候选位置，对应的值是它可以贡献的信息。先计算查询与键的点积，每个分数乘以 `1 / sqrt(d)`，再对可见候选做 softmax。输出是这些值的加权和。因果规则让查询只能看到当前位置和过去的位置。

DeepSeek-V2 引入多头潜在注意力（MLA），缓存键值的低秩潜向量，并保留位置相关的键分量。固定版本中的 V4.1 注意力结合滑动窗口注意力（SWA）、按层配置选取的全局历史，以及低比特分页存储。`FlashMLA` 是这条路径使用的内核库，实际存储形式和选择规则来自 V4.1 的模型与缓存配置。 [DeepSeek-V2 报告](https://arxiv.org/abs/2405.04434v5) · [DeepSeek-V4.1 报告](https://arxiv.org/abs/2609.19969v1)

## 沿源码走一遍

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

在运行本层稀疏索引的路径中，`MQA` 根据索引分数选择全局位置。其他层可以复用源层的选择结果。Prefill 使用收集后的 KV 和索引列表，decode 可以直接从设备缓存读取选定位置。

| 步骤 | 符号与行为 | 固定版本源码 |
| --- | --- | --- |
| 准备注意力 | `V4Attention.forward` 先根据当前窗口和缓存布局展开请求元数据，再建立投影。`_compute_kv_ca_index` 生成或读取选中的全局位置。 | [`deepinfer/model_executor/models/v4_modules/attn.py:813–840`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L813-L840)<br>[`deepinfer/model_executor/models/v4_modules/attn.py:558–622`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L558-L622) |
| 选择位置 | `MQA._topk_prefill` 分块为候选位置打分，选出有效索引。`MQA._topk_decode` 准备分页索引元数据，为可选的缓存位置打分。 | [`deepinfer/model_executor/models/v4_modules/index_attn.py:324–373`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/index_attn.py#L324-L373)<br>[`deepinfer/model_executor/models/v4_modules/index_attn.py:453–511`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/index_attn.py#L453-L511) |
| 执行 Prefill 注意力 | 两类索引同时存在时，`_prefill_attention` 会合并 SWA 和全局索引，将收集后的行传给 `prefill_attn_varlen_sparse`。 | [`deepinfer/model_executor/models/v4_modules/attn.py:647–685`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L647-L685) |
| 执行 Decode 注意力 | `_decode_attention` 将相关的 SWA 和全局缓存块及索引列表传给 `decode_mla_mqa_sparse`。 | [`deepinfer/model_executor/models/v4_modules/attn.py:687–729`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L687-L729) |

## 手算一遍

取一个标量注意力头，`d = 1`，示例中的各查询都是 `q = 1`。位置 `0, 1, 2` 的键为 `[0, ln(2), ln(4)]`，值为 `[2, 4, 8]`。分数取指数后，得到未归一化的权重 `[1, 2, 4]`。

| 查询与可见位置 | 加权和 | 预期输出 |
| --- | --- | --- |
| 位置 1，因果范围 `[0, 1]` | `(1 × 2 + 2 × 4) / (1 + 2)` | `10 / 3` |
| 位置 2，完整因果范围 `[0, 1, 2]` | `(1 × 2 + 2 × 4 + 4 × 8) / (1 + 2 + 4)` | `6` |
| 位置 2，全局选中 `[0]`，局部窗口 `[2]` | `(1 × 2 + 4 × 8) / (1 + 4)` | `34 / 5` |

可以在 prefill 中缓存第 `0`、`1` 行，再在 decode 中追加第 `2` 行，算出第二行结果。第三行用固定的索引选择展示选择性注意力。V4.1 通过索引器计算选择结果，并将向量打包存入设备。

## 收益与代价

若历史有 `T` 个位置，密集注意力每个查询要算 `T` 个分数。只选取 `K` 个位置时，核心注意力只需要算 `K` 个分数，但要额外做选择、维护元数据并执行不规则读取。这个例子略过位置 `1` 后，输出从 `6` 变成 `34 / 5`。上下文较长时，有效的选择能减少昂贵的 KV 流量，节省足够多才值得支付额外开销。

## 对照官方验证

比较两个后端的输入约定。在 `prefill_attn_varlen_sparse` 中，沿收集后的 `kv_a_with_mqa` 和 `index_topk` 往下读。在 `decode_mla_mqa_sparse` 中，沿分页的 `uint8` 缓存、`indices_in_kvcache`、可选的第二个缓存和它的索引列表往下读。再回看上面的调用点，确认两处都传入 `self.softmax_scale`。这个静态核查可以定位两条路径共用的注意力操作，以及 KV 布局的变化。 [注意力后端](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L25-L113)

[← T03 · 分页缓存](../t03-cache-pages/README.zh.md) · [T05 · 跨层缓存 →](../t05-cross-layer-cache/README.zh.md)
