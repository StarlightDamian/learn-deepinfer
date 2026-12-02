[English](README.md) · 简体中文 · [课程目录](../README.zh.md)

# T02 · Prefill 与 Decode

Prefill 为已知的提示词建立状态，最后一块给出第一个生成 token。Decode 每步把生成的 token 喂回模型，接着生成。

## 核心机制

提示词到达时，所有 token ID 都已知。模型可以一起处理多个位置，因果注意力仍只让每个查询访问当前位置及前面的位置。分块 prefill 会把各块的结果接着写入同一请求的缓存。

Decode 从 prefill 结束时采样出的 token 开始。关闭推测解码时，每个 decode 步会为每条被调度的序列处理一个新位置。`seqlen_q` 表示这一步的查询行数。`seqlen_k` 表示键历史延伸到哪里，包含本步的新行和调度已计入的历史行。各注意力层可以只读这段历史的一个子集。

## 沿源码走一遍

```mermaid
flowchart TD
    A["Scheduler::schedule"] --> B{"EngineType.NORMAL"}
    B -->|"prefill"| C["Scheduler::_schedule_prefill"]
    B -->|"decode"| D["Scheduler::_schedule_decode"]
    C --> E["SequenceMetadata: seqlen_q, seqlen_k"]
    D --> E
    E --> F["ModelRunner.execute_main_model"]
    F --> G["ModelRunner.execute_sample"]
    G --> H["Scheduler.process_outputs"]
```

在 NORMAL 模式下，DP 组会为每一步统一选择阶段。Prefill 根据预算取一个提示词块，decode 选择正在运行的请求。两条路径用相同的元数据描述本步工作。

| 步骤 | 符号与行为 | 固定版本源码 |
| --- | --- | --- |
| 选择阶段 | `Scheduler::_schedule` 在允许尝试 prefill 的调度点进行 DP 组投票。组内没有成功排入的提示词任务时，本步转入 decode。 | [`csrc/engine/scheduler.hpp:320–385`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L320-L385) |
| 选取查询行 | `Scheduler::_schedule_prefill` 限制和对齐提示词块的大小。`Scheduler::_schedule_decode` 接纳运行中的序列并预留槽位。`Scheduler::schedule` 计算 `seqlen_q` 和 `seqlen_k`。 | [`csrc/engine/scheduler.hpp:396–403`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L396-L403)<br>[`csrc/engine/scheduler.hpp:503–567`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L503-L567)<br>[`csrc/engine/scheduler.hpp:603–615`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L603-L615)<br>[`csrc/engine/scheduler.hpp:666–707`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L666-L707)<br>[`csrc/engine/scheduler.hpp:741–759`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L741-L759) |
| 执行批次 | `ModelRunner.execute_main_model` 将准备好的输入交给模型。`execute_sample` 将输出交给采样器。 | [`deepinfer/worker/model_runner.py:318–379`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L318-L379) |
| 从提示词转入生成 | `prepare_sampler_inputs` 选出每个提示词块的最后一行用于采样。中间块的采样结果会被丢弃，最后一块提供第一个生成 token。 | [`csrc/engine/prepare_sample.cpp:36–43`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L36-L43)<br>[`csrc/engine/prepare_sample.cpp:170–205`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/prepare_sample.cpp#L170-L205)<br>[`csrc/engine/scheduler.hpp:1020–1046`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L1020-L1046)<br>[`csrc/engine/scheduler.hpp:1098–1114`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L1098-L1114) |

## 手算一遍

用一个请求，提示词为 `[4, 1, 7, 3]`，每块最多两个 token，缓存为空，关闭推测解码。将各步的采样结果依次固定为 `9`、`8`、`6`、EOS。表中每一行代表一个执行步。

| 执行步 | 本步处理的输入 | `(seqlen_q, seqlen_k)` | 生成结果 |
| --- | --- | --- | --- |
| Prefill 1 | `[4, 1]` | `(2, 2)` | 丢弃 `9`，继续 prefill |
| Prefill 2 | `[7, 3]` | `(2, 4)` | 输出 `8` |
| Decode 1 | `[8]` | `(1, 5)` | 输出 `6` |
| Decode 2 | `[6]` | `(1, 6)` | 遇到 EOS |

走到 EOS 前，生成的 token ID 为 `[8, 6]`。每处理一行画一道记号，合计六行。四个提示词输入共同决定第一次预测，此后每次预测加一行新输入。

## 收益与代价

从空缓存开始时，密集因果 prefill 在 `N` 个位置上有 `N(N + 1) / 2` 个查询–键对。分块把这些工作分散到多个执行步，给运行中的请求更多调度机会。块越小，执行步越多，长提示词的首 token 也可能更晚出现。Decode 每步加入的查询更少，注意力仍要为每个查询读取历史。请求长度、缓存驻留和组批方式决定主要开销落在哪里。

## 对照官方验证

阅读 `test_consecutive_chunks_and_first_decode`。用例输入一个 40-token 提示词，批次预算是 16 个 token，并预留两个草稿槽位。它断言三步 prefill 的长度依次为 `(16, 16)`、`(16, 32)`、`(8, 40)`，首步 decode 为 `(3, 43)`。两组用例分别启用和关闭 prefill 后处理重叠，并检查已缓存 40 个提示词 token、已生成一个 token，还有三行 token 在途。 [调度器测试](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/engine/test_prefill_zos.py#L15-L86)

[← T01 · 最小生成闭环](../t01-generation-loop/README.zh.md) · [T03 · 分页缓存 →](../t03-cache-pages/README.zh.md)
