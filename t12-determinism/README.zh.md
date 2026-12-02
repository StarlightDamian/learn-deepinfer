[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T12 · 确定性推理

模型给出相同的采样分数，而且采样器使用相同的随机数流时，同一请求就能复现输出。DeepInfer 在引擎的不同环节控制这两个条件。

## 核心机制

同一个批次中的请求共用一次执行步。重新组批可能改变算子，或改变浮点部分和的相加顺序。相加顺序会影响舍入后的结果。很小的分数变化也可能改变 top-p 保留下来的候选，或让候选落到采样阈值的另一侧。DeepInfer 用 `DEEPINFER_BATCH_INVARIANT=1` 启用批次不变的模型路径。例如，V4.1 注意力在决定专用 PROMPT 引擎的稠密 packed-KV 路径能否使用特定融合算子时会检查这个开关。 [批次不变设置](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L23-L29) · [注意力融合路径选择](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L88-L99)

采样器给每个**序列**使用一个种子，给每次**抽样**使用一个采样位置。请求可以换到批次里的另一行，同时保留种子和位置。该版本 README 给出的确定性采样设置是固定 `SamplingParams.seq_seed`，设置 `DEEPINFER_BATCH_INVARIANT=1` 和 `DEEPINFER_ENABLE_MTP_VARLEN=0`。应用这个约定时，保持输入 token ID 及其他采样参数一致。 [确定性采样设置](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L26-L28)

## 沿源码走一遍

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

| 图中步骤 | DeepInfer 的实际行为 | 官方源码 |
| --- | --- | --- |
| `SamplingParams.seq_seed` | 将调用方给定的种子存成无符号 64 位值。省略种子时，构造参数对象会随机选一个。 | [`deepinfer/sampling_params.py:45–92`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/sampling_params.py#L45-L92) |
| `prepare_sampler_inputs` | 把序列的种子和过滤参数写入采样输入，并根据序列长度计算位置。 | [`csrc/engine/prepare_sample.cpp:36–43`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L36-L43)<br>[`csrc/engine/prepare_sample.cpp:155–168`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L155-L168)<br>[`csrc/engine/prepare_sample.cpp:199–214`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L199-L214) |
| `TargetSampling.sample` → `process_sampling` → `fused_sample` | 按温度与词表过滤条件处理模型 logits，再把每行的种子和位置交给后端算子。CUDA 普通抽样使用该种子和 `3 × sample_position` 作为随机数流坐标。 | [`deepinfer/model_executor/layers/target_sampling.py:469–512`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L469-L512)<br>[`deepinfer/model_executor/layers/tilelang_ops/fused_sample.py:75–125`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/fused_sample.py#L75-L125)<br>[`deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py:252–261`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L252-L261)<br>[`deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py:472–485`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L472-L485) |
| Selected token and reported scores | 查出选中 token 的对数概率和分数最高的候选。提供 golden token 时，普通采样可以用指定 token 覆盖候选，推测解码分支则把 golden token 传给验证环节。 | [`deepinfer/model_executor/layers/target_sampling.py:524–584`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L524-L584) |

## 手算一遍

先只看 CUDA 的普通目标模型抽样。请求 `A` 在一次 decode 中有 `seq_seed = 7`、`seqlen_k = 4` 和 `seqlen_q = 1`。采用默认随机数命名空间且没有额外位置偏移时，采样输入位置为 `4 - 1 + 1 = 4`，抽样使用种子 `7`，随机数流坐标为 `3 × 4 = 12`。无论单独运行 `A`，还是把它放到和 `B` 同批的第二行，坐标都相同。处理后的分数也相同时，两次抽样会选中同一个 token。到下一个位置 `5` 时，坐标变成 `15`。

再只看强制重放。批量运行在某个位置输出 token `5`，报告的对数概率为 `log(1/4)`。单条重放时，在该位置把 token `5` 作为 golden token 喂给引擎。如果单条路径报告 `log(1/8)`，token ID 一致，等值检查仍会失败，因为 `log(1/4) ≠ log(1/8)`。这个预期失败说明，同一条已知的 token 轨迹可以得到不同分数。 [强制重放断言](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_batch_invariant.py#L99-L105)

## 收益与代价

批次不变性让同批的其他请求发生变化时仍能复现回归结果。算子选择也受到更多约束，V4.1 注意力的融合条件就是一个例子。官方确定性采样要求固定可变验证长度的开关，因此会改变 [T10](../t10-verification-budget/README.zh.md) 中可用的调度选项。复现时把设备后端、模型权重、算子构建版本和采样策略都视为配置的一部分。上游离线回归按平台、负载和 DP rank 记录分数基线。 [可配置的注意力融合](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L88-L99) · [离线回归基线](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L15-L26)

## 对照官方验证

**模型层的强制重放。** `test_batch_invariant` 为每个 DP rank 生成 64 条提示，使用温度 `1.0`、top-p `0.7`，最多生成 `50` 个新 token。它先批量生成，再逐条单独运行，把对应的批量输出传给 `golden_token_ids`。测试逐项精确比较 token ID、token 对数概率、最高分候选的 token ID 和对数概率。测试中的 `random.seed(dp_rank)` 用于构造提示输入。模型断言检查同一输出历史下的分数。 [比较字段](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_batch_invariant.py#L32-L46) · [输入与强制重放](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/models/test_batch_invariant.py#L52-L105)

**采样器层的固定种子抽样。** `test_random_sampling` 把概率行、种子和位置直接交给采样器。它检查重复调用的输出相同，重排行顺序后输出按同一顺序重排，以及拆成两批或单行调用时得到对应的批量结果。这些用例固定输入概率，比较各次独立抽样所选的 token。 [固定种子采样断言](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py#L312-L347)

[← T11 · 融合 KV 写入与缓存布局](../t11-kernel-layout/README.zh.md) · [T13 · 硬件后端与服务边界 →](../t13-hardware-boundary/README.zh.md)
