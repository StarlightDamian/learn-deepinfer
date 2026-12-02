[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T09 · 草拟并验证 token

推测解码让目标模型的一次前向计算可以确认多个连续 token。草稿模型提出一组候选，目标采样规则决定其中多长的前缀可以提交。

## 核心机制

自回归生成要等前一个 token 选定，才能选择下一个。推测解码先把一组候选送给目标模型，让它在一次前向中算出沿这条候选路径所需的目标分布。验证按顺序进行。第一个拒绝会改变后续上下文，因此提交结果是已接受的前缀加上首个拒绝位置的替代 token。如果整段草稿都通过，目标模型会在草稿后再采样一个新 token。

DeepSeek‑V4.1‑Flash 使用 DSpark。DeepInfer 中的草稿模块名为 `DFlash`，相关缓冲区仍使用 `MTP` 命名。草稿模型并行准备一组隐藏状态。开启 Markov 头时，当前草稿位置的采样可以依赖上一个位置采出的编号。草稿及其对数概率写入缓冲区，供下一轮验证。启用置信度头后，它为 T10 的调度器估算接受概率，实际接受或拒绝仍由目标采样器决定。 [DSpark 论文](https://arxiv.org/html/2607.05147v1#S3)

## 沿源码走一遍

在连续的 decode 轮次中，目标模型先验证缓冲区里已有的草稿，然后以本轮提交的最后一个目标 token 为起点产生下一轮草稿。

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

| 图中步骤 | 运行时行为 | 官方源码 |
| --- | --- | --- |
| `Sampler.forward` | 先运行目标采样。在 decode 阶段将验证得到的上下文传给 `DFlash.decode_forward`，并把新草稿状态交回 worker。 | [`deepinfer/model_executor/layers/sampler.py:25–83`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler.py#L25-L83) |
| `TargetSampling.sample` → `process_sampling` | 读取上一轮草稿的 token 编号和对数概率，应用目标的采样配置，得到各验证行的候选 token 和原始接受判定。 | [`deepinfer/model_executor/layers/target_sampling.py:469–512`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L469-L512)<br>[`deepinfer/model_executor/layers/sampler_utils.py:122–196`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler_utils.py#L122-L196) |
| `get_accept_result` → `finalize_sampling` | 每个请求只保留连续接受的前缀和一个结束行。源码也支持调用方传入的强制 token 覆盖。 | [`deepinfer/model_executor/layers/target_sampling.py:524–551`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L524-L551)<br>[`deepinfer/model_executor/layers/tilelang_ops/sampler.py:138–171`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L138-L171)<br>[`deepinfer/model_executor/layers/target_sampling.py:595–605`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L595-L605) |
| `DFlash.decode_forward` | 重放已捕获的图，或直接调用 `run_drafts`。草稿采样器可以使用 Markov 头和置信度头，再把采出的编号与对数概率写入 `MTPInfoPool`。 | [`deepinfer/model_executor/models/mtp/dflash.py:354–404`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L354-L404)<br>[`deepinfer/model_executor/models/mtp/dflash.py:238–277`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L238-L277)<br>[`deepinfer/model_executor/models/mtp/dflash.py:287–352`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/mtp/dflash.py#L287-L352) |

## 手算一遍

先在一个位置上应用经典拒绝采样规则。从草稿分布 `q` 采出的 token `x`，以 `min(1, p(x)/q(x))` 的概率接受，其中 `p` 是目标分布。拒绝时，从正残差 `max(p − q, 0)` 归一化后的分布重采样。每个 token 的接受概率质量是 `min(p, q)`，残差补足目标分布其余的概率质量。 [推测解码论文](https://arxiv.org/abs/2211.17192v2)

| 分布 | A | B | C |
| --- | ---: | ---: | ---: |
| 目标 `p` | `0.20` | `0.50` | `0.30` |
| 草稿 `q` | `0.50` | `0.25` | `0.25` |
| 正残差 | `0` | `0.25` | `0.05` |

如果草稿提出 `A`，接受概率为 `0.20/0.50 = 0.40`。随机数 `0.70` 会使 `A` 被拒绝。随后按残差采样，选中 `B` 的概率是 `5/6`，选中 `C` 的概率是 `1/6`。

再取草稿 `[D1, A, D3]`。假设 `D1` 通过，`A` 被拒绝后抽到 `B`，而 `D3` 的原始判定碰巧是接受。提交结果为 **`[D1, B]`**。验证过的三项草稿只有一项进入接受前缀。`D3` 验证时用的是含 `A` 的上下文，实际提交后该位置已经变成 `B`。

## 收益与代价

在精确算术下，经典规则要求验证器使用与实际草稿匹配的提议分布，并按前缀规则截断，由此保持配置好的目标分布。如果目标分布集中在单个 token，规则退化为与该 token 匹配。随机采样中的分布等价允许特定随机抽样产生不同的 token 序列。实际实现用定点数执行拒绝计算，也支持强制 top-k 的词表重映射和调用方的强制 token。比较结果时应说明采样配置。 [定点拒绝采样参考实现](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L212-L257)

草稿模型、额外的目标验证行和草稿缓存都会增加工作。较长的接受前缀可以把一次目标前向计算摊到更多已提交的 token 上。收益取决于草稿多早失败，以及目标模型当前受计算还是访存限制。统计时分别记录提交的 token 数和验证行数。

## 对照官方验证

`test_get_accept_result` 构造请求长度不同、草稿缓冲区索引非一一对应的批次，并可加入强制 token 和置信度。测试检查候选编号、接受前缀掩码与结束行掩码是否和 PyTorch 参考一致。填充行的 token 编号为 `-1`，两种掩码都不会标记这些行。这个检查覆盖从单项判定到最终输出前缀的转换。 [前缀差分检查](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L544-L613)

[← T08 · 让相邻两轮推理重叠执行](../t08-async-scheduling/README.zh.md) · [T10 · 把验证预算用在最可能通过的前缀 →](../t10-verification-budget/README.zh.md)
