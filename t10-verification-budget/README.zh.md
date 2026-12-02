[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T10 · 把验证预算用在最可能通过的前缀

草稿越长，目标模型可以接受的 token 越多，但验证成本也会增加。DeepInfer 用单位时间预期能提交的 token 数选择 decode 预算，再把用于草稿的份额分给最有希望通过的前缀。

## 核心机制

草稿的置信度头估算的是已通过前面草稿位置时，当前位置继续通过的概率。把前缀上的条件概率连乘，得到整个前缀通过的估计值。例如，草稿第二个 token 只有在前两个位置同时通过时才有贡献。每多验证一个位置，预期多接受的 token 数就是到该位置为止的前缀通过概率。

调度器先给每个活跃序列保留一行基础查询。`Q` 是查询总行数，`Q − 活跃序列数` 是草稿额外行数。为了选出 `Q`，CPU 对较早一轮的前缀估计排序，并用启动时的前向耗时曲线评估候选图容量。近期前向和采样耗时用于修正估计。重叠调度时，CPU 可以用第 `N−2` 轮的估计确定总预算，再让设备用更新的第 `N−1` 轮草稿置信度分配。选择不同的取数时点，有助于避免用同一组草稿中较晚的提议来决定较早的提议是否进入验证。 [DSpark 的置信度与调度设计](https://arxiv.org/html/2607.05147v1#S3.SS2)

## 沿源码走一遍

图中是开启可变长度验证和 ZOS、相邻 decode 批次有共同请求时的数据流。没有设备侧修正的路径会由 CPU 直接分配每个请求的长度。

```mermaid
flowchart TD
    A["CPU prefix estimates from N-2"] --> C["MTPVarlen.schedule"]
    B["Decode graph cost curve"] --> C
    C --> D["total_q"]
    E["Device confidence from N-1"] --> F["compute_seqlens_q_by_confidence_rates"]
    D --> F
    F --> G["seqlens_q and cu_seqlens_q"]
    G --> H["Decode forward and sampling"]
```

| 图中步骤 | 运行时行为 | 官方源码 |
| --- | --- | --- |
| `process_MTPInfo` 与 `profile_decode_perf` | 调度器滚动保存置信度并计算前缀连乘。runner 加载或测量启动时各设备图的耗时。曲线为空时，调度器验证全部可用的草稿行。 | [`csrc/engine/scheduler.hpp:1293–1347`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L1293-L1347)<br>[`deepinfer/worker/model_runner.py:606–648`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L606-L648)<br>[`csrc/engine/mtp_varlen.hpp:137–174`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L137-L174) |
| `MTPVarlen.schedule` | 用序列计数器选取第 `N−2` 轮的预算估计。各可行档位按预期输出除以估计成本打分。调度器可在 DP rank 间协调档位，把慢 rank 的耗时计入组内决策。 | [`csrc/engine/mtp_varlen.hpp:172–279`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L279)<br>[`csrc/engine/mtp_varlen.hpp:280–333`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L280-L333) |
| `Worker._correct_seqlens_qk` | 在支持的重叠路径中重新映射请求，将上一轮设备置信度和 CPU 确定的预算传给分配算子。 | [`deepinfer/worker/worker.py:199–264`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L199-L264) |
| `compute_seqlens_q_by_confidence_rates` | CUDA 算子计算前缀连乘并为草稿位置排序。同分按更早的展平索引优先。算子写入请求长度、包含当前项的累积长度，以及 CPU 可见的请求长度副本。 | [`deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py:15–110`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L15-L110) |

## 手算一遍

取两个活跃请求 `A` 和 `B`，各有至多两行草稿。较早一轮的条件置信度为 `A = (0.90, 0.50)` 和 `B = (0.80, 0.50)`，前缀通过概率分别是 `(0.90, 0.45)` 和 `(0.80, 0.40)`。各档位先为两个请求各保留一行。用任意时间单位给出以下总成本。

| 图容量 `Q` | 预期提交的 token 数 | 成本 | 单位时间预期 token 数 |
| ---: | ---: | ---: | ---: |
| 2 | 2.00 | 1.00 | 2.00 |
| 4 | `2 + 0.90 + 0.80 = 3.70` | 1.30 | 2.85 |
| 6 | `3.70 + 0.45 + 0.40 = 4.55` | 1.95 | 2.33 |

选择 **`Q = 4`**，得到两行额外预算。现在使用更新的条件置信度 `A = (0.70, 0.50)` 和 `B = (0.90, 0.90)`。按前缀得分排序为 `B1 = 0.90`、`B2 = 0.81`、`A1 = 0.70`、`A2 = 0.35`。两行额外预算都分给 `B`，得到 `seqlens_q` **`[1, 3]`**，包含当前项的 `cu_seqlens_q` 为 **`[1, 4]`**。总预算保持为四行，分配对象发生变化。

## 收益与代价

更大的图容量可能提高每步的预期输出，同时降低单位时间的输出。置信度校准偏差、数据滞后、档位取整和 rank 间不均衡都会影响最优选择。置信度用来估计草稿是否会通过，实际接受仍由 T09 的验证器决定。官方固定长度 decode 基准按完全接受计算吞吐，每轮每个请求计 `1 + nextn` 个 token。该指标对应其计数假设下的产能。 [官方计数公式](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L83-L87)

## 对照官方验证

`test_compute_seqlens_q_by_confidence_rates` 改变序列数、草稿长度、总预算、填充量以及请求能否映射回上一轮的置信度行。测试检查设备上的长度、累积长度以及 CPU 页锁定内存中的长度副本是否与参考实现一致。最后一个累积值应为 `total_q + num_padding`。CPU 副本的断言用于检查在 CPU 要读取结果的事件边界，长度是否已经可见。 [分配算子差分检查](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L119-L174)

[← T09 · 草拟并验证 token](../t09-speculative-decoding/README.zh.md) · [T11 · 融合 KV 写入与缓存布局 →](../t11-kernel-layout/README.zh.md)
