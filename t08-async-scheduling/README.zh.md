[English](README.md) · [简体中文](README.zh.md) · [课程](../README.zh.md)

# T08 · 让相邻两轮推理重叠执行

DeepInfer 可以在 CPU 还在处理上一轮结果时，启动下一轮的前向计算。它保留已下发步骤的元数据和采样结果，并在设备上直接传递下一轮所需的张量。

## 核心机制

同步步骤先在 CPU 上调度一批请求，再由设备执行模型和采样，等待结果就绪后由 CPU 处理。在 CPU 提交输出和准备下一批时，设备可能闲置。

启用零开销调度（ZOS）后，CPU 先启动第 `N` 轮的前向计算，再处理第 `N−1` 轮的采样结果。后处理会等待较早一轮的完成事件。相邻 decode 批次有共同请求时，上一轮的采样 token 和草稿 token 可留在设备上，供新一轮前向计算直接使用。CPU 与设备仍需遵守两轮之间的数据依赖。

## 沿源码走一遍

时序图展示 CPU 的提交顺序，前向与采样由设备执行。

```mermaid
sequenceDiagram
    participant C as CPU
    participant D as Device stream
    C->>C: scheduler.schedule(N)
    C->>D: launch execute_main_model(N)
    C->>C: _post_process_step(N-1)
    Note over C,D: Wait for sample_end_evt(N-1) while forward(N) can run
    C->>D: launch execute_sample(N)
    C->>C: pre_sampler_sync and retain WorkerStepState(N)
```

| 图中步骤 | 运行时行为 | 官方源码 |
| --- | --- | --- |
| `LLMEngine.step` → `Worker.execute_model_step` | 引擎调度请求并交给 worker。worker 先启动本轮前向计算，再处理上一轮结果。 | [`deepinfer/engine/llm_engine.py:889–928`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L889-L928)<br>[`deepinfer/worker/worker.py:90–146`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L90-L146) |
| `_correct_seqlens_qk` | 对相邻 decode 批次中的相同请求重建映射，并将上一轮设备上的采样编号、草稿编号和接受数量传入本轮。 | [`deepinfer/worker/worker.py:199–264`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L199-L264) |
| `_post_process_step` 与 `execute_sample` | 等待上一轮采样完成后读取结果，再提交本轮采样。开启 ZOS 时，worker 保留 `WorkerStepState` 到下一轮。同步路径在本轮等待并处理结果。 | [`deepinfer/worker/worker.py:267–293`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L267-L293)<br>[`deepinfer/worker/worker.py:148–197`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L148-L197) |
| `DeferredRelease.release` 与 `LLM._run_engine` | 引擎在后续 `pre_sampler_sync` 边界归还结果对象。离线调用者在存储复用前克隆返回的输出，队列清空后再处理最后一轮在途输出。 | [`deepinfer/engine/llm_engine.py:68–117`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L68-L117)<br>[`deepinfer/engine/llm_engine.py:853–861`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/engine/llm_engine.py#L853-L861)<br>[`deepinfer/entrypoints/llm.py:170–188`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/entrypoints/llm.py#L170-L188) |

## 手算一遍

设第 `1` 轮在时刻 `0` 结束采样。CPU 后处理用 `3` 个时间单位，调度第 `2` 轮用 `2` 个单位，设备执行新的前向计算用 `5` 个单位。两种路径的 CPU 都从时刻 `0` 开始工作，便于只比较重叠执行。计时范围到第 `2` 轮前向结束。

| 路径 | CPU 时间段 | 第 2 轮设备前向时间段 | 第 2 轮前向结束时刻 |
| --- | --- | --- | ---: |
| 同步 | `0–3` 处理第 1 轮，`3–5` 调度第 2 轮 | `5–10` | `10` |
| 重叠 | `0–2` 调度第 2 轮，`2–5` 处理第 1 轮 | `2–7` | `7` |

手算把 `3` 个单位的 CPU 工作藏在第 `2` 轮前向中。第 `1` 轮结果仍先于第 `2` 轮交付。如果调度器没有第 `3` 轮可做，离线循环会主动取回第 `2` 轮的输出。表中的时间是给定的教学条件。

## 收益与代价

当调度或后处理会让设备等待时，重叠执行可以缩短空档。收益取决于 CPU 工作和新一轮前向各需多长时间。系统可能同时保留多一轮状态，因此调度器要计入在途写入、为重叠步骤预留空间，并在收尾或取消请求时处理这些状态。CPU 确认 prefill 结果之前，在途的输入块就已计入调度长度和缓存预留。 [官方调度说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L326-L336)

## 对照官方验证

`test_consecutive_chunks_and_first_decode` 对一个 `40` token 的输入比较立即与延后处理两种 prefill 路径。预期 prefill 的 `(q,k)` 依次为 `(16,16)`、`(16,32)`、`(8,40)`，首次 decode 为 `(3,43)`，确认的缓存长度为 `40`。`test_last_prefill_output_is_collected_before_drain` 输入 `8` 个 token，最多生成 `1` 个，预期生成的 token 先被记入序列，下一次调度收尾再报告请求完成。 [调度重叠与收尾检查](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/engine/test_prefill_zos.py#L54-L118)

[← T07 · 在 rank 之间分配注意力与专家](../t07-parallelism/README.zh.md) · [T09 · 草拟并验证 token →](../t09-speculative-decoding/README.zh.md)
