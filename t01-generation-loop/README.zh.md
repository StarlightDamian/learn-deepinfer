[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T01 · 最小生成闭环

语言模型先给每个可能的下一个 token 打分。采样器从中选出一个，接下来的决策便会用到它。DeepInfer 把这种依赖写成一个引擎循环，负责接收请求、逐步执行模型并收集输出。

## 核心机制

**提示词**是输入文本或它对应的 token ID。**Logit** 是某个候选 token 的未归一化分数。**序列**记录 token 历史和请求的生成状态。处理完一个提示词后，模型便可为第一个输出 token 打分。普通解码的下一步需要把刚选出的 token 作为输入。

入口和引擎循环各有职责。`LLM.generate` 接收一批提示词和采样设置。`LLMEngine.step` 向调度器询问本轮能安排哪些工作，再把工作派给 worker。采样和结果收集把模型给出的分数变成调用方拿到的 token。

## 沿源码走一遍

```mermaid
flowchart TD
  Example["offline_inference.main"] --> Generate["LLM.generate"]
  Generate --> Add["LLM._add_request"]
  Add --> Queue["LLMEngine.add_request"]
  Queue --> Loop["LLM._run_engine"]
  Loop -->|work remains| Step["LLMEngine.step"]
  Step --> Schedule["Scheduler.schedule"]
  Schedule --> Worker["Worker.execute_model_step"]
  Worker --> Model["ModelRunner forward and sampling"]
  Model -->|available results| Loop
  Loop -->|no unfinished requests| Flush["flush_inflight_reqs"]
  Flush --> Output["Collect outputs by request ID"]
```

图中是一条请求的控制路径。Worker 可以返回较早一步的输出。调度器没有未完成请求时，入口再收取一次仍在途的结果。

| 图中步骤 | 运行时行为 | 官方源码 |
| --- | --- | --- |
| 示例 | `offline_inference.main` 创建 `LLM`、准备示例并调用 `generate`。 | [`examples/offline_inference.py:32–100`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L32-L100) |
| 生成入口与入队 | `LLM.generate` 为每个提示词调用 `_add_request`。后者分配 ID，在需要时对文本分词，再把请求交给 `LLMEngine.add_request`。 | [`deepinfer/entrypoints/llm.py:90–168`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/entrypoints/llm.py#L90-L168) |
| 循环与收尾 | `LLM._run_engine` 选择 `step` 或 `flush_inflight_reqs`，复制输出池里的结果，按请求 ID 归组并按请求顺序返回。 | [`deepinfer/entrypoints/llm.py:170–197`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/entrypoints/llm.py#L170-L197)<br>[`deepinfer/engine/llm_engine.py:996–1001`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L996-L1001) |
| 引擎步与调度 | `LLMEngine.step` 调用 `scheduler.schedule`，再把序列元数据和调度结果交给 `_execute_model_async_step`。 | [`deepinfer/engine/llm_engine.py:889–932`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L889-L932)<br>[`deepinfer/engine/llm_engine.py:966–994`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L966-L994) |
| Worker 与模型 | `Worker.execute_model_step` 协调模型前向、已完成结果和采样。`ModelRunner.execute_main_model` 准备设备输入并调用模型，`execute_sample` 执行采样。 | [`deepinfer/worker/worker.py:90–168`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L90-L168)<br>[`deepinfer/worker/model_runner.py:318–378`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L318-L378) |

## 手算一遍

提示词的 token ID 为 `[0, 1]`，词表 ID 为 `[0, 1, 2, 3]`，其中 `3` 表示 EOS。假设提示词一次读完，并用贪心采样选 logit 最大的 token。下面的分数是教学用的输入。

| 步骤 | 按 token ID 顺序排列的 logits | 预期决策 |
| --- | --- | --- |
| Prefill | `[-1, 1, 4, 0]` | 选中 `2`，序列变为 `[0, 1, 2]`。 |
| Decode | `[2, 1, -3, 5]` | 选中 `3`，序列变为 `[0, 1, 2, 3]`，到达 EOS。 |

两次决策依次得到 `2` 和 EOS。解码的下一位置使用 Prefill 后选中的 `2`。运行时的输出收集逻辑可以把两次结果归入同一个请求 ID。

## 收益与代价

模型执行和请求状态分开后，调度器能改变每轮的批次，调用方仍然使用 `generate`。引擎也因此要管理序列状态、排队的工作以及输出池的生命周期。入口把要保留的输出逐个复制出来。

第一个生成 token 要等提示词处理完成。之后每次决策都依赖已经形成的序列。批处理能提高设备利用率，请求数量、序列长度和每轮工作量都会影响延迟。阅读性能结果时，先分别看首 token 延迟和后续每个 token 的生成用时。

## 对照官方验证

打开离线示例中的 `print_output` 和后面的 `llm.generate` 调用。示例传入准备好的提示词和各自的采样设置，断言每个提示词都有一个结果，再检查至少生成一个 token 且每个生成 token 的对数概率为有限数。长上下文分支还会断言输入和输出达到预期长度。这些断言给出了沿调用链该找的输入和结果。 [示例的输出断言](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/offline_inference.py#L60-L100)

[课程](../README.zh.md) · [T02 · Prefill 与 Decode →](../t02-prefill-decode/README.zh.md)
